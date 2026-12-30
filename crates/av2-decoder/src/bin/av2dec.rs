//! Decodes a length-delimited AV2 stream (`.obu` or `.ivf`) to raw planar video
//! or YUV4MPEG2 (`.y4m`).
//! 8-bit samples use one byte, others two bytes in little endian order.
//!
//! With `AV2_DUMP_PLANES=<base>` the samples after each stage are appended to
//! `<base>.<stage>`, always with two bytes.
use av2_bitstream::{ChromaFormat, ObuIter, VisibleArea, extract_obu_bytes};
use av2_decoder::{Decoder, Frame, Stage, write_raw};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufWriter, Write},
    sync::Arc,
    time::Instant,
};

struct Cli {
    input: String,
    output: Option<String>,
    y4m: bool,
    null: bool,
    info: bool,
}

fn parse_args() -> Result<Cli, Box<dyn std::error::Error>> {
    let mut input = None;
    let mut output = None;
    let mut y4m = false;
    let mut null = false;
    let mut info = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--y4m" => y4m = true,
            "--null" => null = true,
            "--info" => info = true,
            "-" if input.is_some() && output.is_none() => output = Some(arg),
            s if s.starts_with('-') => return Err(format!("unknown flag: {s}").into()),
            _ if input.is_none() => input = Some(arg),
            _ if output.is_none() => output = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}").into()),
        }
    }
    let Some(input) = input else {
        return Err(
            "usage: av2dec <input.obu|input.ivf> [output.yuv|output.y4m|-] [--y4m] [--null] [--info]"
                .into(),
        );
    };
    if !null && output.is_none() {
        return Err("missing output path (use `-` for stdout or `--null` to discard)".into());
    }
    if let Some(out) = &output
        && out.to_ascii_lowercase().ends_with(".y4m")
    {
        y4m = true;
    }
    Ok(Cli { input, output, y4m, null, info })
}

fn y4m_colorspace(format: ChromaFormat, bit_depth: u8) -> &'static str {
    match (format, bit_depth) {
        (ChromaFormat::Monochrome, ..=8) => "mono",
        (ChromaFormat::Monochrome, 10) => "mono10",
        (ChromaFormat::Monochrome, _) => "mono12",
        (ChromaFormat::Yuv420, ..=8) => "420jpeg",
        (ChromaFormat::Yuv420, 10) => "420p10",
        (ChromaFormat::Yuv420, _) => "420p12",
        (ChromaFormat::Yuv422, ..=8) => "422",
        (ChromaFormat::Yuv422, 10) => "422p10",
        (ChromaFormat::Yuv422, _) => "422p12",
        (ChromaFormat::Yuv444, ..=8) => "444",
        (ChromaFormat::Yuv444, 10) => "444p10",
        (ChromaFormat::Yuv444, _) => "444p12",
    }
}

fn write_y4m_header(
    out: &mut impl Write,
    frame: &Frame,
    fps_ratio: (u64, u64),
) -> std::io::Result<()> {
    let area = frame.visible();
    let (sar_w, sar_h) = frame.sar.unwrap_or((1, 1));
    let cs = y4m_colorspace(frame.chroma_format, frame.bit_depth);
    writeln!(
        out,
        "YUV4MPEG2 W{} H{} F{}:{} Ip A{}:{} C{cs}",
        area.width, area.height, fps_ratio.0, fps_ratio.1, sar_w, sar_h
    )
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_args()?;
    let dump = std::env::var("AV2_DUMP_PLANES").ok();
    let start = Instant::now();
    let raw_input = std::fs::read(&cli.input)?;
    let (ivf_header, data) = extract_obu_bytes(&raw_input)?;
    let ivf_fps = ivf_header.and_then(|h| {
        (h.timebase_den > 0 && h.timebase_num > 0)
            .then(|| (u64::from(h.timebase_den), u64::from(h.timebase_num)))
    });

    let stdout = std::io::stdout();
    let mut output: Option<Box<dyn Write>> = if cli.null {
        None
    } else if cli.output.as_deref() == Some("-") {
        Some(Box::new(BufWriter::new(stdout.lock())))
    } else {
        let path = cli.output.as_deref().unwrap();
        Some(Box::new(BufWriter::new(File::create(path)?)))
    };

    let mut decoder = Decoder::default();
    let mut dumps: Vec<(&'static str, Vec<u8>)> = Vec::new();
    let mut dump_files: HashMap<&'static str, BufWriter<File>> = HashMap::new();
    let mut raw_buf = Vec::new();
    let mut wrote_header = false;
    let mut frame_count = 0u64;
    let mut summary: Option<String> = None;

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

    let mut emit_frames = |frames: &[Arc<Frame>]| -> std::io::Result<()> {
        for frame in frames {
            frame_count += 1;
            let fps_ratio =
                ivf_fps.or_else(|| frame.timing.and_then(|t| t.fps_ratio())).unwrap_or((25, 1));
            if cli.info && summary.is_none() {
                let c = frame.color;
                summary = Some(format!(
                    "{}x{}, {}-bit {:?}, color cp={} trc={} mc={} full={}, fps={}/{}",
                    frame.visible().width,
                    frame.visible().height,
                    frame.bit_depth,
                    frame.chroma_format,
                    c.color_primaries,
                    c.transfer_characteristics,
                    c.matrix_coefficients,
                    u8::from(c.full_range),
                    fps_ratio.0,
                    fps_ratio.1,
                ));
            }
            if let Some(out) = output.as_mut() {
                if cli.y4m {
                    if !wrote_header {
                        write_y4m_header(out, frame, fps_ratio)?;
                        wrote_header = true;
                    }
                    out.write_all(b"FRAME\n")?;
                }
                raw_buf.clear();
                frame.write_raw(frame.bit_depth > 8, &mut raw_buf);
                out.write_all(&raw_buf)?;
            }
        }
        Ok(())
    };

    for obu in ObuIter::new(&data) {
        let frames = decoder.decode_with(&obu?, &mut |frame, stage, planes| {
            if dump.is_some() {
                let size = (frame.header.width, frame.header.height);
                let area = VisibleArea::new(size, [0; 4]);
                let mut bytes = Vec::new();
                write_raw(planes, area, frame.sequence.chroma_format, true, &mut bytes);
                dumps.push((extension(stage), bytes));
            }
        })?;
        flush_dumps(&mut dumps)?;
        emit_frames(&frames)?;
    }
    let frames = decoder.finish_with(&mut |frame, stage, planes| {
        if dump.is_some() {
            let size = (frame.header.width, frame.header.height);
            let area = VisibleArea::new(size, [0; 4]);
            let mut bytes = Vec::new();
            write_raw(planes, area, frame.sequence.chroma_format, true, &mut bytes);
            dumps.push((extension(stage), bytes));
        }
    })?;
    flush_dumps(&mut dumps)?;
    emit_frames(&frames)?;
    if let Some(out) = output.as_mut() {
        out.flush()?;
    }
    for writer in dump_files.values_mut() {
        writer.flush()?;
    }
    if cli.info {
        let elapsed = start.elapsed();
        let fps = frame_count as f64 / elapsed.as_secs_f64().max(1e-9);
        let details = summary.as_deref().unwrap_or("no frames");
        eprintln!(
            "av2dec: {frame_count} frames ({details}) in {:.3}s ({fps:.1} fps)",
            elapsed.as_secs_f64()
        );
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
