//! Encodes a Y4M file with 4:2:0 chroma:
//! `av2enc <input.y4m> <output.obu> <base_q_idx> [frames] [key frame interval] [group]`.
//! Without an interval, or with 0, only the first frame is a key frame. With one, new scenes also
//! begin with a key frame if there are groups. A group is how many
//! pictures are coded together, 1 if it is missing. Several files with commas between them are
//! encoded at the same time, `AV2_ENC_JOBS` at once (5 if it is missing). They have as many outputs,
//! or one, which gets their streams one after another: this is for the parts of a long video.
//! `AV2_ENC_GPU=1` plans blocks on the GPU, and `AV2_ENC_TRACE=1` prints how long each stage takes.
use av2_encoder::y4m::{read_header, read_picture};
use av2_encoder::{Encoder, Settings};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[global_allocator]
static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();

type Error = Box<dyn std::error::Error>;

/// Encodes one file. Returns the number of pictures.
fn encode(
    input: &str,
    mut output: impl Write,
    settings: Settings,
    limit: usize,
    device: Option<&Arc<av2_gpu::Context>>,
) -> Result<usize, Error> {
    let mut input = BufReader::with_capacity(1 << 20, File::open(input)?);
    let format @ (width, height, bit_depth) = read_header(&mut input)?;
    let mut encoder = Encoder::new((width, height), bit_depth, settings)?;
    if let Some(device) = device {
        encoder.use_device(device)?;
    }
    let mut count = 0;
    loop {
        let picture = if count < limit { read_picture(&mut input, format)? } else { None };
        let encoded = match &picture {
            Some(picture) => encoder.push(picture)?,
            None => encoder.finish()?,
        };
        for encoded in encoded {
            output.write_all(&encoded.data)?;
        }
        if picture.is_none() {
            break;
        }
        count += 1;
    }
    output.flush()?;
    Ok(count)
}

/// Counts what goes to a file.
struct Counted<'a>(BufWriter<File>, &'a AtomicUsize);

impl Write for Counted<'_> {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let written = self.0.write(data)?;
        self.1.fetch_add(written, Ordering::Relaxed);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.flush()
    }
}

/// How many files are encoded at the same time, unless `AV2_ENC_JOBS` says so. More do not make a
/// Radeon 780M faster, and each needs about 1 GB.
const JOBS: usize = 5;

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
    if outputs.len() != 1 && inputs.len() != outputs.len() {
        return Err("there must be one output, or as many as inputs".into());
    }
    let jobs = match std::env::var("AV2_ENC_JOBS") {
        Ok(jobs) => jobs.parse::<usize>()?.max(1),
        Err(_) => JOBS,
    };
    let start = Instant::now();
    let (bytes, next, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
    let open = |path: &str| Ok::<_, Error>(Counted(BufWriter::new(File::create(path)?), &bytes));
    // One output gets the streams of all inputs one after another. Each starts with a key frame, so
    // that this is a stream too. Those that are done early wait here.
    let has_one = outputs.len() < inputs.len();
    let joined =
        if has_one { Some(Mutex::new((open(outputs[0])?, BTreeMap::new(), 0))) } else { None };
    let one = |index: usize| -> Result<usize, Error> {
        let (input, device) = (inputs[index], device.as_ref());
        let Some(joined) = &joined else {
            return encode(input, open(outputs[index])?, settings, limit, device);
        };
        let mut stream = Vec::new();
        let count = encode(input, &mut stream, settings, limit, device)?;
        let (output, waiting, written) = &mut *joined.lock().unwrap_or_else(|e| e.into_inner());
        waiting.insert(index, stream);
        while let Some(stream) = waiting.remove(written) {
            output.write_all(&stream)?;
            *written += 1;
        }
        output.flush()?;
        Ok(count)
    };
    // Files share the device, which one alone does not keep busy.
    let work = || -> Result<usize, String> {
        let mut count = 0;
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= inputs.len() || failed.load(Ordering::Relaxed) {
                return Ok(count);
            }
            count += one(index).map_err(|error| {
                failed.store(true, Ordering::Relaxed);
                format!("{}: {error}", inputs[index])
            })?;
        }
    };
    let results: Vec<Result<usize, String>> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..jobs.min(inputs.len())).map(|_| scope.spawn(work)).collect();
        let join = |thread: std::thread::ScopedJoinHandle<_>| {
            thread.join().unwrap_or_else(|_| Err("a thread panicked".into()))
        };
        threads.into_iter().map(join).collect()
    });
    let time = start.elapsed();
    av2_encoder::stages::report();
    let count = results.into_iter().sum::<Result<usize, String>>()?;
    let bytes = bytes.into_inner();
    let seconds = time.as_secs_f64();
    println!("{count} pictures, {bytes} bytes, {seconds:.2} s, {:.2} fps", count as f64 / seconds);
    Ok(())
}
