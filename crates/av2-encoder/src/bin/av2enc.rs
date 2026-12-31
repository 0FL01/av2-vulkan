//! Encodes a Y4M file with 4:2:0 chroma:
//! `av2enc <input.y4m> <output.obu> <base_q_idx> [frames] [key frame interval] [group]`.
//! Without an interval, or with 0, only the first frame is a key frame. A group is how many
//! pictures are coded together, 1 if it is missing. Several files with commas between them, and as
//! many outputs, are encoded at the same time. `AV2_ENC_GPU=1` plans blocks on the GPU, and
//! `AV2_ENC_TRACE=1` prints how long each stage takes.
use av2_dsp::plane::Plane;
use av2_encoder::{Encoder, Picture, Settings};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::sync::Arc;
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();

type Error = Box<dyn std::error::Error>;

/// The size and the bit depth of the pictures in a Y4M file.
fn read_header(input: &mut impl BufRead) -> Result<(usize, usize, u8), Error> {
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    if parts.next() != Some("YUV4MPEG2") {
        return Err("not a Y4M file".into());
    }
    let (mut width, mut height, mut bit_depth) = (0, 0, 8);
    for part in parts {
        match part.split_at(1) {
            ("W", value) => width = value.parse()?,
            ("H", value) => height = value.parse()?,
            ("C", "420" | "420jpeg" | "420mpeg2" | "420paldv") => {}
            ("C", "420p10") => bit_depth = 10,
            ("C", _) => return Err("only 4:2:0 with 8 or 10 bits is supported".into()),
            _ => {}
        }
    }
    if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
        return Err("the picture size is not supported".into());
    }
    Ok((width, height, bit_depth))
}

fn read_picture(
    input: &mut impl BufRead,
    (width, height, bit_depth): (usize, usize, u8),
) -> Result<Option<Picture>, Error> {
    let mut line = String::new();
    input.take(1000).read_line(&mut line)?;
    if line.is_empty() {
        return Ok(None);
    }
    let bytes = if bit_depth > 8 { 2 } else { 1 };
    let mut planes =
        [0, 1, 1].map(|ss| Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss)));
    for plane in &mut planes {
        let mut row = vec![0; plane.width * bytes];
        for y in 0..plane.height {
            input.read_exact(&mut row)?;
            for (sample, bytes) in plane.block_mut(0, y).iter_mut().zip(row.chunks(bytes)) {
                *sample = bytes.iter().rev().fold(0, |value, &byte| value << 8 | u16::from(byte));
            }
        }
    }
    Ok(Some(Picture { width, height, planes }))
}

/// Encodes one file. Returns the number of pictures and bytes.
fn encode(
    input: &str,
    output: &str,
    settings: Settings,
    limit: usize,
    device: Option<&Arc<av2_gpu::Context>>,
) -> Result<(usize, usize), Error> {
    let mut input = BufReader::with_capacity(1 << 20, File::open(input)?);
    let mut output = BufWriter::new(File::create(output)?);
    let format @ (width, height, bit_depth) = read_header(&mut input)?;
    let mut encoder = Encoder::new((width, height), bit_depth, settings)?;
    if let Some(device) = device {
        encoder.use_device(device)?;
    }
    let (mut count, mut bytes) = (0, 0);
    loop {
        let picture = if count < limit { read_picture(&mut input, format)? } else { None };
        let encoded = match &picture {
            Some(picture) => encoder.push(picture)?,
            None => encoder.finish()?,
        };
        for encoded in encoded {
            output.write_all(&encoded.data)?;
            bytes += encoded.data.len();
        }
        if picture.is_none() {
            break;
        }
        count += 1;
    }
    output.flush()?;
    Ok((count, bytes))
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [inputs, outputs, q_index, rest @ ..] = &args[..] else {
        return Err(
            "usage: av2enc <input.y4m> <output.obu> <base_q_idx> [frames] [key interval] [group]"
                .into(),
        );
    };
    let limit = rest.first().map_or(Ok(usize::MAX), |frames| frames.parse())?;
    let key_interval = rest.get(1).map_or(Ok(0), |interval| interval.parse())?;
    let group = rest.get(2).map_or(Ok(1), |group| group.parse())?;
    let settings = Settings { q_index: q_index.parse()?, key_interval, group };
    let has_device = std::env::var_os("AV2_ENC_GPU").is_some_and(|v| v != "0");
    let device = if has_device { Some(av2_gpu::Context::new()?) } else { None };
    let inputs: Vec<&str> = inputs.split(',').collect();
    let outputs: Vec<&str> = outputs.split(',').collect();
    if inputs.len() != outputs.len() {
        return Err("there must be as many outputs as inputs".into());
    }
    let start = Instant::now();
    // Files share the device, which one alone does not keep busy.
    let results: Vec<Result<(usize, usize), String>> = std::thread::scope(|scope| {
        let threads: Vec<_> = inputs
            .iter()
            .zip(&outputs)
            .map(|(input, output)| {
                let device = device.as_ref();
                scope.spawn(move || {
                    encode(input, output, settings, limit, device)
                        .map_err(|error| format!("{input}: {error}"))
                })
            })
            .collect();
        let join = |thread: std::thread::ScopedJoinHandle<_>| {
            thread.join().unwrap_or_else(|_| Err("a thread panicked".into()))
        };
        threads.into_iter().map(join).collect()
    });
    let time = start.elapsed();
    av2_encoder::stages::report();
    let (mut count, mut bytes) = (0, 0);
    for result in results {
        let (pictures, len) = result?;
        (count, bytes) = (count + pictures, bytes + len);
    }
    let seconds = time.as_secs_f64();
    println!("{count} pictures, {bytes} bytes, {seconds:.2} s, {:.2} fps", count as f64 / seconds);
    Ok(())
}
