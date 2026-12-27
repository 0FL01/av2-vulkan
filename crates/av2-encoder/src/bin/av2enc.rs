//! Writes a stream with one key frame: `av2enc <width> <height> <output.obu> [qp]`.
//! So far every block is predicted with DC and has no residual, so the picture is flat.
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: av2enc <width> <height> <out.obu> [qp]";
    let width: u32 = args.next().ok_or(usage)?.parse()?;
    let height: u32 = args.next().ok_or(usage)?.parse()?;
    let out = args.next().ok_or(usage)?;
    let qp: i32 = match args.next() {
        Some(s) => s.parse()?,
        None => 100,
    };
    let stream = av2_encoder::encode_key_frame_stream(width, height, qp, av2_encoder::Flat)?;
    std::fs::File::create(out)?.write_all(&stream)?;
    eprintln!("wrote {} bytes", stream.len());
    Ok(())
}
