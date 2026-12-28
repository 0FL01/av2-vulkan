//! Converts an IVF container (`.ivf`, as used for AV2 sample streams) to a
//! length-delimited OBU stream: `ivf2obu <in.ivf> <out.obu>`.
//!
//! IVF is a 32-byte header followed by frames of a 4-byte little-endian size, an 8-byte
//! timestamp and the payload. For AV2 the payload is the frame's OBUs, each already
//! prefixed with its size, which is exactly the OBU stream format.
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(input), Some(output)) = (args.first(), args.get(1)) else {
        return Err("usage: ivf2obu <in.ivf> <out.obu>".into());
    };
    let data = std::fs::read(input)?;
    if data.len() < 32 || &data[0..4] != b"DKIF" {
        return Err("not an IVF file".into());
    }
    let mut out = std::fs::File::create(output)?;
    let mut pos = 32;
    let mut frames = 0usize;
    while pos + 12 <= data.len() {
        let size = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 12;
        if pos + size > data.len() {
            return Err("truncated IVF frame".into());
        }
        out.write_all(&data[pos..pos + size])?;
        pos += size;
        frames += 1;
    }
    eprintln!("wrote {output}: {frames} frames");
    Ok(())
}
