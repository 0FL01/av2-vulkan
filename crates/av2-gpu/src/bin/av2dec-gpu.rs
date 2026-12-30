//! Decodes a length-delimited AV2 stream (`.obu` or `.ivf`) on the GPU (Vulkan
//! compute) to raw planar video or YUV4MPEG2 (`.y4m`).
//! 8-bit samples use one byte, others two bytes in little endian order.
use av2_bitstream::{ChromaFormat, ColorInfo, ObuIter, TimingInfo, extract_obu_bytes};
use av2_gpu::{Context, Decoder, Downloader, HostPicture, Picture};
use std::{
    collections::VecDeque,
    fs::File,
    io::{BufWriter, Write},
    sync::Arc,
    time::Instant,
};

const COPIES_IN_FLIGHT: usize = 4;

struct Cli {
    input: String,
    output: Option<String>,
    y4m: bool,
    null: bool,
    info: bool,
    gpu: Option<String>,
}

fn parse_args() -> Result<Cli, Box<dyn std::error::Error>> {
    let mut input = None;
    let mut output = None;
    let mut y4m = false;
    let mut null = false;
    let mut info = false;
    let mut gpu = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--y4m" => y4m = true,
            "--null" => null = true,
            "--info" => info = true,
            "--gpu" => gpu = Some(args.next().ok_or("--gpu needs a device name filter")?),
            "-" if input.is_some() && output.is_none() => output = Some(arg),
            s if s.starts_with('-') => return Err(format!("unknown flag: {s}").into()),
            _ if input.is_none() => input = Some(arg),
            _ if output.is_none() => output = Some(arg),
            _ => return Err(format!("unexpected argument: {arg}").into()),
        }
    }
    let Some(input) = input else {
        return Err(
            "usage: av2dec-gpu <input.obu|input.ivf> [output.yuv|output.y4m|-] [--y4m] [--null] [--info] [--gpu <name>]"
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
    Ok(Cli { input, output, y4m, null, info, gpu })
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

struct Pending {
    copy: HostPicture,
    color: ColorInfo,
    timing: Option<TimingInfo>,
    sar: Option<(u32, u32)>,
}

fn write_host_picture(
    out: &mut impl Write,
    pending: &Pending,
    y4m: bool,
    wrote_header: &mut bool,
    ivf_fps: Option<(u64, u64)>,
) -> Result<(), Box<dyn std::error::Error>> {
    let copy = &pending.copy;
    let area = copy.visible();
    let fps_ratio =
        ivf_fps.or_else(|| pending.timing.and_then(|t| t.fps_ratio())).unwrap_or((25, 1));
    if y4m {
        if !*wrote_header {
            let (sar_w, sar_h) = pending.sar.unwrap_or((1, 1));
            let cs = y4m_colorspace(copy.chroma_format, copy.bit_depth);
            writeln!(
                out,
                "YUV4MPEG2 W{} H{} F{}:{} Ip A{}:{} C{cs}",
                area.width, area.height, fps_ratio.0, fps_ratio.1, sar_w, sar_h
            )?;
            *wrote_header = true;
        }
        out.write_all(b"FRAME\n")?;
    }
    let bpp = if copy.bit_depth <= 8 { 1usize } else { 2usize };
    let planes = copy.planes()?;
    for (i, plane) in planes.iter().enumerate() {
        let (ss_x, ss_y) = if i > 0 { copy.chroma_format.subsampling() } else { (0, 0) };
        let (start, [w, h]) = area.in_plane((ss_x, ss_y), plane.stride / bpp);
        for y in 0..h {
            let row = &plane.data[start * bpp + y * plane.stride..];
            out.write_all(&row[..w * bpp])?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_args()?;
    let start = Instant::now();
    let raw_input = std::fs::read(&cli.input)?;
    let (ivf_header, data) = extract_obu_bytes(&raw_input)?;
    let ivf_fps = ivf_header.and_then(|h| {
        (h.timebase_den > 0 && h.timebase_num > 0)
            .then(|| (u64::from(h.timebase_den), u64::from(h.timebase_num)))
    });

    let context = Context::with_device_filter(cli.gpu)?;
    let device_name = context.device_name().to_string();
    let mut decoder = Decoder::new(&context)?;
    let downloader = Downloader::new(&context);

    let stdout = std::io::stdout();
    let mut output: Option<Box<dyn Write>> = if cli.null {
        None
    } else if cli.output.as_deref() == Some("-") {
        Some(Box::new(BufWriter::new(stdout.lock())))
    } else {
        let path = cli.output.as_deref().unwrap();
        Some(Box::new(BufWriter::new(File::create(path)?)))
    };

    let mut queue: VecDeque<Pending> = VecDeque::new();
    let mut wrote_header = false;
    let mut frame_count = 0u64;
    let mut summary: Option<String> = None;

    let mut drain_one = |queue: &mut VecDeque<Pending>,
                         output: &mut Option<Box<dyn Write>>|
     -> Result<(), Box<dyn std::error::Error>> {
        let Some(pending) = queue.pop_front() else { return Ok(()) };
        if cli.info && summary.is_none() {
            let fps_ratio =
                ivf_fps.or_else(|| pending.timing.and_then(|t| t.fps_ratio())).unwrap_or((25, 1));
            let c = pending.color;
            summary = Some(format!(
                "{}x{}, {}-bit {:?}, color cp={} trc={} mc={} full={}, fps={}/{}",
                pending.copy.visible().width,
                pending.copy.visible().height,
                pending.copy.bit_depth,
                pending.copy.chroma_format,
                c.color_primaries,
                c.transfer_characteristics,
                c.matrix_coefficients,
                u8::from(c.full_range),
                fps_ratio.0,
                fps_ratio.1,
            ));
        }
        if let Some(out) = output.as_mut() {
            write_host_picture(out, &pending, cli.y4m, &mut wrote_header, ivf_fps)?;
        } else {
            let _ = pending.copy.planes()?;
        }
        Ok(())
    };

    let mut enqueue = |pictures: Vec<Arc<Picture>>,
                       queue: &mut VecDeque<Pending>,
                       output: &mut Option<Box<dyn Write>>|
     -> Result<(), Box<dyn std::error::Error>> {
        for picture in pictures {
            frame_count += 1;
            let copy = downloader.start(&picture)?;
            queue.push_back(Pending {
                copy,
                color: picture.color,
                timing: picture.timing,
                sar: picture.sar,
            });
            while queue.len() > COPIES_IN_FLIGHT {
                drain_one(queue, output)?;
            }
        }
        Ok(())
    };

    for obu in ObuIter::new(&data) {
        let pictures = decoder.decode(&obu?)?;
        enqueue(pictures, &mut queue, &mut output)?;
    }
    let pictures = decoder.finish()?;
    enqueue(pictures, &mut queue, &mut output)?;
    while !queue.is_empty() {
        drain_one(&mut queue, &mut output)?;
    }
    if let Some(out) = output.as_mut() {
        out.flush()?;
    }
    if cli.info {
        let elapsed = start.elapsed();
        let fps = frame_count as f64 / elapsed.as_secs_f64().max(1e-9);
        let details = summary.as_deref().unwrap_or("no frames");
        eprintln!(
            "av2dec-gpu ({device_name}): {frame_count} frames ({details}) in {:.3}s ({fps:.1} fps)",
            elapsed.as_secs_f64()
        );
    }
    Ok(())
}
