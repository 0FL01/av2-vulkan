//! Encodes one frame with content and decodes it back: `probe <width> <height>`.
use av2_bitstream::ObuIter;
use av2_decoder::Decoder;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let width: usize = args.next().unwrap_or("64".into()).parse()?;
    let height: usize = args.next().unwrap_or("64".into()).parse()?;
    let qp: i32 = args.next().unwrap_or_else(|| "100".into()).parse()?;
    // A gradient frame.
    let y: Vec<u8> = (0..width * height).map(|i| ((i % width) * 2 + (i / width)) as u8).collect();
    let u = vec![128u8; width * height / 4];
    let v = vec![128u8; width * height / 4];
    let frame = av2_encoder::intra::Frame { y: &y, u: &u, v: &v, width, height };
    let stream = av2_encoder::encode_intra_frame(frame, qp)?;
    eprintln!("stream: {} bytes", stream.len());
    if std::env::var_os("AV2_DUMP").is_some() {
        std::fs::write("target/probe.obu", &stream).unwrap();
    }
    let mut decoder = Decoder::default();
    let mut frames = 0;
    for obu in ObuIter::new(&stream) {
        for frame in decoder.decode(&obu?)? {
            eprintln!("decoded {}x{}", frame.width, frame.height);
            frames += 1;
        }
    }
    assert_eq!(frames, 1);
    Ok(())
}
