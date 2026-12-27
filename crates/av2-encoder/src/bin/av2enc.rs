//! Writes a stream of key frames from a raw YUV 4:2:0 file:
//! `av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]`.
//! With `-` a flat gray input is synthesized. Each frame is intra-coded with DC
//! prediction and quantized DCT residuals.
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: av2enc <input.yuv|-> <width> <height> <out.obu> [frames] [qp]";
    let mut args = std::env::args().skip(1);
    let input = args.next().ok_or(usage)?;
    let width: usize = args.next().ok_or(usage)?.parse()?;
    let height: usize = args.next().ok_or(usage)?.parse()?;
    let out = args.next().ok_or(usage)?;
    let frames: usize = match args.next() {
        Some(s) => s.parse()?,
        None => usize::MAX,
    };
    let qp: i32 = match args.next() {
        Some(s) => s.parse()?,
        None => 100,
    };

    let frame_bytes = width * height * 3 / 2;
    let raw = if input == "-" { Vec::new() } else { std::fs::read(&input)? };
    let count = if raw.is_empty() {
        if frames == usize::MAX {
            1
        } else {
            frames
        }
    } else {
        frames.min(raw.len() / frame_bytes)
    };

    let mut stream = Vec::new();
    let seq = av2_bitstream::SequenceHeader::simple(
        (width as u32, height as u32),
        8,
        av2_bitstream::ChromaFormat::Yuv420,
    );
    stream.extend(av2_bitstream::write_obu(av2_bitstream::ObuType::SequenceHeader, &seq.write()?));
    for i in 0..count {
        let y = if raw.is_empty() {
            vec![128u8; width * height]
        } else {
            raw[i * frame_bytes..i * frame_bytes + width * height].to_vec()
        };
        let (u, v) = if raw.is_empty() {
            (vec![128u8; width * height / 4], vec![128u8; width * height / 4])
        } else {
            let off = i * frame_bytes;
            let chroma = width * height / 4;
            (
                raw[off + width * height..off + width * height + chroma].to_vec(),
                raw[off + width * height + chroma..off + frame_bytes].to_vec(),
            )
        };
        let frame = av2_encoder::intra::Frame { y: &y, u: &u, v: &v, width, height };
        let header = av2_encoder::key_header(&seq, width as u32, height as u32, qp, i as i32);
        let chooser = av2_encoder::intra::frame_chooser(&frame, &seq, &header);
        let payload = av2_encoder::encode_frame(&seq, &header, chooser)?;
        stream.extend(av2_bitstream::write_obu(av2_bitstream::ObuType::ClosedLoopKey, &payload));
    }
    std::fs::File::create(out)?.write_all(&stream)?;
    eprintln!("wrote {count} frames, {} bytes", stream.len());
    Ok(())
}
