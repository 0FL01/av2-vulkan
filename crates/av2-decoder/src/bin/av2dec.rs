//! Decodes a length delimited AV2 stream to raw planar video.
//! 8-bit samples use one byte, others two bytes in little endian order.
//!
//! With AV2_DUMP_PLANES=<base> the samples after each stage are appended to
//! `<base>.<stage>`, always with two bytes.
use av2_bitstream::{ObuIter, extract_obu_bytes};
use av2_decoder::{Decoder, Frame, Stage, write_raw};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    sync::Arc,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output] = &args[..] else {
        return Err("usage: av2dec <input.obu|input.ivf> <output.yuv>".into());
    };
    let dump = std::env::var("AV2_DUMP_PLANES").ok();
    let raw_input = std::fs::read(input)?;
    let (_, data) = extract_obu_bytes(&raw_input)?;
    let mut output = BufWriter::new(File::create(output)?);
    let mut decoder = Decoder::default();
    let mut dumps: Vec<(&'static str, Vec<u8>)> = Vec::new();
    let mut dump_files: HashMap<&'static str, BufWriter<File>> = HashMap::new();
    let mut raw_buf = Vec::new();
    let mut flush_dumps = |dumps: &mut Vec<(&'static str, Vec<u8>)>| -> std::io::Result<()> {
        let Some(base) = dump.as_deref() else { return Ok(()) };
        for (ext, bytes) in dumps.drain(..) {
            let writer = match dump_files.get_mut(ext) {
                Some(writer) => writer,
                None => {
                    let file = File::create(format!("{base}.{ext}"))?;
                    dump_files.entry(ext).or_insert_with(|| BufWriter::new(file))
                }
            };
            writer.write_all(&bytes)?;
        }
        Ok(())
    };
    for obu in ObuIter::new(&data) {
        let frames = decoder.decode_with(&obu?, &mut |frame, stage, planes| {
            if dump.is_some() {
                let size = (frame.header.width, frame.header.height);
                let mut bytes = Vec::new();
                write_raw(planes, size, frame.sequence.chroma_format, true, &mut bytes);
                dumps.push((extension(stage), bytes));
            }
        })?;
        flush_dumps(&mut dumps)?;
        write_frames(&mut output, &frames, &mut raw_buf)?;
    }
    let frames = decoder.finish_with(&mut |frame, stage, planes| {
        if dump.is_some() {
            let size = (frame.header.width, frame.header.height);
            let mut bytes = Vec::new();
            write_raw(planes, size, frame.sequence.chroma_format, true, &mut bytes);
            dumps.push((extension(stage), bytes));
        }
    })?;
    flush_dumps(&mut dumps)?;
    write_frames(&mut output, &frames, &mut raw_buf)?;
    output.flush()?;
    for writer in dump_files.values_mut() {
        writer.flush()?;
    }
    Ok(())
}

fn extension(stage: Stage) -> &'static str {
    match stage {
        Stage::Reconstruction => "recon",
        Stage::Deblocking => "deblock",
        Stage::Cdef => "cdef",
        Stage::Ccso => "ccso",
        Stage::Restoration => "restored",
    }
}

fn write_frames(
    output: &mut impl Write,
    frames: &[Arc<Frame>],
    bytes: &mut Vec<u8>,
) -> std::io::Result<()> {
    for frame in frames {
        bytes.clear();
        frame.write_raw(frame.bit_depth > 8, bytes);
        output.write_all(bytes)?;
    }
    Ok(())
}
