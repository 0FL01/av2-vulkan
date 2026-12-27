//! Writes a stream of key frames from a raw YUV 4:2:0 file (or flat gray without one):
//! `av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]`.
//! So far every block is predicted with DC and has no residual, so the picture is flat.
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]";
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or(usage)?;
    let width: u32 = args.next().ok_or(usage)?.parse()?;
    let height: u32 = args.next().ok_or(usage)?.parse()?;
    let out = args.next().ok_or(usage)?;
    let frames: usize = match args.next() {
        Some(s) => s.parse()?,
        None => usize::MAX,
    };
    let qp: i32 = match args.next() {
        Some(s) => s.parse()?,
        None => 100,
    };

    // The frames are read to count them, but not coded yet.
    let mut raw = Vec::new();
    if input != "-" {
        raw = std::fs::read(&input)?;
    }
    let frame_bytes = (width * height * 3 / 2) as usize;
    let available = if raw.is_empty() { usize::MAX } else { raw.len() / frame_bytes };
    let count = frames.min(available);

    let seq = av2_bitstream::SequenceHeader::simple(
        (width, height),
        8,
        av2_bitstream::ChromaFormat::Yuv420,
    );
    let headers: Vec<_> =
        (0..count).map(|i| av2_encoder::key_header(&seq, width, height, qp, i as i32)).collect();
    let stream = av2_encoder::encode_stream(&seq, &headers, |_| av2_encoder::Flat)?;
    std::fs::File::create(out)?.write_all(&stream)?;
    eprintln!("wrote {count} frames, {} bytes", stream.len());
    Ok(())
}
