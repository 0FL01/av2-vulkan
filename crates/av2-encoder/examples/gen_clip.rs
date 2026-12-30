//! Writes a deterministic structured Y4M test clip with 4:2:0 chroma (moving gradient background,
//! moving bright square, mild noise), for encoder benchmarks:
//! `gen_clip <width> <height> <frames> <out.y4m>`.
use std::io::Write;

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(w), Some(h), Some(n), Some(out)) =
        (args.first(), args.get(1), args.get(2), args.get(3))
    else {
        return Err("usage: gen_clip <width> <height> <frames> <out.y4m>".into());
    };
    let (w, h, n): (usize, usize, usize) = (w.parse()?, h.parse()?, n.parse()?);
    let mut raw = vec![0u8; w * h * 3 / 2 * n];
    let mut state = 987654321u32;
    let mut next = move || {
        state = state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        (state % 11) as i32 - 5
    };
    for f in 0..n {
        let off = f * w * h * 3 / 2;
        for y in 0..h {
            for x in 0..w {
                let mut v = 128.0
                    + 60.0 * ((x + f * 3) as f64 / 37.0).sin()
                    + 40.0 * ((y as i64 - f as i64 * 2) as f64 / 53.0).sin();
                let (sx, sy) = (40 + f * 12, 60 + f * 7);
                if (x >= sx && x < sx + 80) && (y >= sy && y < sy + 80) {
                    v += 90.0;
                }
                let v = (v as i32 + next()).clamp(0, 255) as u8;
                raw[off + y * w + x] = v;
            }
        }
        for i in 0..w * h / 4 {
            raw[off + w * h + i] = (128 + (f * 7 + i) % 40) as u8;
            raw[off + w * h + w * h / 4 + i] = (100 + (f * 5) % 30) as u8;
        }
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    writeln!(file, "YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1 C420jpeg")?;
    for frame in raw.chunks(w * h * 3 / 2) {
        file.write_all(b"FRAME\n")?;
        file.write_all(frame)?;
    }
    file.flush()?;
    eprintln!("wrote {out}: {w}x{h}x{n}");
    Ok(())
}
