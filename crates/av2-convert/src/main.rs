//! Converts a video file to AV2 in Matroska, to store it in less space. The other streams, chapters
//! and attachments are kept. Needs `ffmpeg` and `ffprobe`, patched with `docker/ffmpeg-av2.patch`.
//!
//! The video is divided into parts of about ten seconds. Several are encoded at the same time, and
//! each is decoded again and compared with the source. Encoded parts stay in a directory next to the
//! output until it is complete, so that a later run goes on where one was stopped.
mod mkv;
mod part;
mod plan;
mod source;

use part::{Done, Job, psnr};
use source::{Entries, Format, Source, run};
use std::collections::BTreeMap;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::{Duration, Instant};

#[global_allocator]
static ALLOCATOR: av2_gpu::BlockCache = av2_gpu::BlockCache::new();

type Error = Box<dyn std::error::Error + Send + Sync>;

const USAGE: &str = "usage: av2conv [options] <input> <output.mkv>

  -q <1..255>     quantizer index: less is better and larger (150)
  --jobs <n>      parts to encode at the same time (as many as fit in the memory, up to 5)
  --least <part>  stop if the video does not get smaller than this part of it (0.95, 0: never stop)
  --no-check      do not decode the result to compare it with the source
  --gpu <name>    use the device whose name contains this

Exit status: 0 if the output is complete, 3 if the video would not get small enough, else 1.";

/// More parts at once do not make a Radeon 780M faster.
const MOST_JOBS: usize = 5;
/// What a part needs for each sample of a picture, with the source and what the device keeps
const BYTES_PER_SAMPLE: usize = 1100;
/// Parts have about this many seconds, as players can only jump to where one or a scene begins.
const SECONDS: f64 = 10.0;
/// How many pictures are coded together
const GROUP: usize = 16;

struct Options {
    input: PathBuf,
    output: PathBuf,
    q_index: i32,
    jobs: Option<usize>,
    least: f64,
    has_check: bool,
    gpu: Option<String>,
}

fn options() -> Result<Option<Options>, Error> {
    let mut paths = Vec::new();
    let (mut q_index, mut jobs, mut least, mut has_check, mut gpu) = (150, None, 0.95, true, None);
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let text = arg.to_string_lossy().into_owned();
        let mut value = || {
            let value = args.next().ok_or_else(|| format!("{text} needs a value"))?;
            value.into_string().map_err(|_| format!("{text} needs a value"))
        };
        match text.as_str() {
            "-q" => q_index = value()?.parse()?,
            "--jobs" => jobs = Some(value()?.parse::<usize>()?.max(1)),
            "--least" => least = value()?.parse()?,
            "--no-check" => has_check = false,
            "--gpu" => gpu = Some(value()?),
            "-h" | "--help" => return Ok(None),
            _ if text.starts_with('-') => return Err(format!("unknown option: {text}").into()),
            _ => paths.push(PathBuf::from(arg)),
        }
    }
    let Ok([input, output]) = <[PathBuf; 2]>::try_from(paths) else { return Ok(None) };
    if !(1..=255).contains(&q_index) {
        return Err("-q has to be 1 to 255".into());
    }
    Ok(Some(Options { input, output, q_index, jobs, least, has_check, gpu }))
}

/// How many parts fit in the memory that is free
fn jobs_that_fit(format: &Format) -> usize {
    let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let line = text.lines().find_map(|line| line.strip_prefix("MemAvailable:"));
    let free = line.and_then(|line| line.trim().trim_end_matches(" kB").parse::<usize>().ok());
    let need = format.width * format.height * BYTES_PER_SAMPLE / 1024;
    free.map_or(MOST_JOBS, |free| (free / need.max(1)).clamp(1, MOST_JOBS))
}

/// The number that H.273 has for a name of `ffprobe`
fn code(names: &[(&str, u64)], name: Option<&str>) -> Option<u64> {
    names.iter().find(|(known, _)| Some(*known) == name).map(|&(_, code)| code)
}

fn track(video: &Entries, format: &Format) -> mkv::Track {
    let primaries = [
        ("bt709", 1),
        ("bt470m", 4),
        ("bt470bg", 5),
        ("smpte170m", 6),
        ("smpte240m", 7),
        ("film", 8),
        ("bt2020", 9),
        ("smpte428", 10),
        ("smpte431", 11),
        ("smpte432", 12),
        ("ebu3213", 22),
    ];
    let transfer = [
        ("bt709", 1),
        ("gamma22", 4),
        ("bt470m", 4),
        ("gamma28", 5),
        ("bt470bg", 5),
        ("smpte170m", 6),
        ("smpte240m", 7),
        ("linear", 8),
        ("log100", 9),
        ("log316", 10),
        ("iec61966-2-4", 11),
        ("bt1361e", 12),
        ("iec61966-2-1", 13),
        ("bt2020-10", 14),
        ("bt2020-12", 15),
        ("smpte2084", 16),
        ("arib-std-b67", 18),
    ];
    let matrix = [
        ("bt709", 1),
        ("fcc", 4),
        ("bt470bg", 5),
        ("smpte170m", 6),
        ("smpte240m", 7),
        ("bt2020nc", 9),
        ("bt2020c", 10),
    ];
    let mut color = Vec::new();
    let mut add = |id, code: Option<u64>| color.extend(code.map(|code| (id, code)));
    add(0x55b1, code(&matrix, video.get("color_space")));
    add(0x55ba, code(&transfer, video.get("color_transfer")));
    add(0x55bb, code(&primaries, video.get("color_primaries")));
    let range = video.get("color_range").is_some() || format.is_full_range;
    add(0x55b9, range.then_some(if format.is_full_range { 2 } else { 1 }));
    // Where chroma samples are between those of luma: 1 at the first, 2 in the middle
    let siting = match video.get("chroma_location") {
        Some("left") => Some((1, 2)),
        Some("topleft") => Some((1, 1)),
        Some("center") => Some((2, 2)),
        _ => None,
    };
    add(0x55b7, siting.map(|(x, _)| x));
    add(0x55b8, siting.map(|(_, y)| y));
    let duration = |(num, den): (u64, u64)| (1_000_000_000 * den + num / 2) / num;
    let orders = [("tt", 1), ("bb", 6), ("tb", 9), ("bt", 14)];
    let is_turned = video.number("width") != Some(format.width);
    let ratio = video.ratio("sample_aspect_ratio");
    mkv::Track {
        width: format.width as u64,
        height: format.height as u64,
        sample_ratio: if is_turned { ratio.map(|(w, h)| (h, w)) } else { ratio },
        duration: video.ratio("avg_frame_rate").map(duration),
        color,
        field_order: code(&orders, video.get("field_order")),
    }
}

/// Puts the encoded video into the output together with the other streams of the source.
fn finish(
    source: &Source,
    job: &Job,
    parts: &[Done],
    track: &mkv::Track,
    quality: i32,
) -> Result<PathBuf, Error> {
    let path = job.dir.join("video.mkv");
    let (data, sequence) = job.read(0, &parts[0])?;
    let file = BufWriter::with_capacity(1 << 20, std::fs::File::create(&path)?);
    let mut writer = mkv::Writer::new(file, track, &sequence)?;
    let milliseconds = |time: i64| (time + 500).div_euclid(1000);
    let times = parts.iter().flat_map(|part| &part.units).map(|unit| milliseconds(unit.time));
    // Blocks cannot be before 0. The other streams move as well.
    let shift = (-times.min().unwrap_or(0)).max(0);
    let mut data = Some(data);
    for (index, part) in parts.iter().enumerate() {
        let data = match data.take() {
            Some(data) => data,
            None => {
                let (data, own) = job.read(index, part)?;
                if own != sequence {
                    return Err("parts have different sequence headers".into());
                }
                data
            }
        };
        let mut rest = &data[..];
        for unit in &part.units {
            let (this, after) = rest.split_at(unit.size);
            writer.write(mkv::block(this)?.0, milliseconds(unit.time) + shift, unit.is_key)?;
            rest = after;
        }
    }
    writer.finish()?;

    // The times of both inputs stay as they are, and then all move to where the source starts.
    let output = job.dir.join("output.mkv");
    let mut command = Command::new("ffmpeg");
    command.args(["-nostdin", "-v", "error", "-y", "-copyts"]);
    command.args(["-itsoffset", &format!("{:.3}", -shift as f64 / 1000.0)]).arg("-i").arg(&path);
    command.arg("-i").arg(&source.path).args(["-map", "0:v:0", "-c", "copy"]);
    let video = source.video()?;
    let (mut audio, mut subtitles) = (0, 0);
    for stream in &source.streams {
        let Some(index) = stream.get("index") else { continue };
        let map = format!("1:{index}");
        let codec = stream.get("codec_name").unwrap_or("");
        match stream.get("codec_type") {
            Some("audio") => {
                // As `av1` does, but without a loss where that is possible
                let new: &[&str] = match codec {
                    "pcm_s16le" | "pcm_s16be" | "pcm_s24le" | "pcm_s24be" => &["flac"],
                    "pcm_mulaw" | "pcm_alaw" | "pcm_u8" => &["aac", "128k"],
                    _ => &["copy"],
                };
                command.args(["-map", &map, &format!("-c:a:{audio}"), new[0]]);
                if let Some(rate) = new.get(1) {
                    command.args([&format!("-b:a:{audio}"), *rate]);
                }
                audio += 1;
            }
            Some("subtitle") if codec != "eia_608" => {
                let new = if matches!(codec, "mov_text" | "webvtt") { "srt" } else { "copy" };
                command.args(["-map", &map, &format!("-c:s:{subtitles}"), new]);
                subtitles += 1;
            }
            Some("attachment") => {
                command.args(["-map", &map]);
            }
            _ => {}
        }
    }
    command.args(["-map_metadata", "1", "-map_chapters", "1"]);
    for name in ["language", "title"] {
        if let Some(value) = video.get(&format!("TAG:{name}")) {
            command.args(["-metadata:s:v:0", &format!("{name}={value}")]);
        }
    }
    let encoder = format!("av2-vulkan {} q{quality}", env!("CARGO_PKG_VERSION"));
    command.args(["-metadata:s:v:0", &format!("encoder={encoder}")]);
    command.args(["-output_ts_offset", &format!("{:.6}", -source.start())]);
    command.args(["-max_interleave_delta", "0", "-f", "matroska"]).arg(&output);
    run(&mut command)?;
    std::fs::remove_file(path)?;
    Ok(output)
}

/// Removes the encoded parts, and nothing else.
fn remove_parts(dir: &Path) -> Result<(), Error> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let is_ours = |end| ["obu", "txt", "times", "new", "mkv"].contains(&end);
        let end = path.extension().unwrap_or_default().to_string_lossy();
        if is_ours(end.as_ref()) {
            std::fs::remove_file(path)?;
        }
    }
    Ok(())
}

fn convert(options: &Options) -> Result<ExitCode, Error> {
    let start = Instant::now();
    let dir = part::dir(&options.output);
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut source = Source::open(&options.input)?;
    source.video()?;
    let packets = match source.packets()? {
        Some(packets) => packets,
        None => {
            // The times follow from the order of the pictures. A copy has them.
            let copy = dir.join("source.mkv");
            run(Command::new("ffmpeg")
                .args(["-nostdin", "-v", "error", "-y", "-fflags", "+genpts", "-i"])
                .arg(&options.input)
                .args(["-map", "0", "-map", "-0:d?", "-c", "copy"])
                .arg(&copy))?;
            source = Source::open(&copy)?;
            source.packets()?.ok_or("the file does not tell when pictures are shown")?
        }
    };
    let video = source.video()?;
    let format = Format::new(video)?;
    let length = match video.ratio("avg_frame_rate") {
        Some((num, den)) => (SECONDS * num as f64 / den as f64).round() as usize,
        None => 240,
    };
    let length = length.clamp(120, 600);
    let plan = plan::parts(&packets, length);
    // 10 bits have two more steps of 24 for the same distance between levels.
    let q_index = options.q_index + if format.bit_depth == 10 { 48 } else { 0 };
    let key_interval = plan::longest(length) as u32;
    let settings = av2_encoder::Settings { q_index, key_interval, group: GROUP };

    // Parts of an earlier run only fit if nothing has changed.
    let about = std::fs::metadata(&options.input)?;
    let changed = about.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok());
    let version = env!("CARGO_PKG_VERSION");
    let text = format!("{version} {} {changed:?} {settings:?} {length}\n", about.len());
    let name = dir.join("job");
    if std::fs::read_to_string(&name).unwrap_or_default() != text {
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().is_some_and(|end| end == "txt") {
                std::fs::remove_file(path)?;
            }
        }
        std::fs::write(&name, text)?;
    }

    let device = av2_gpu::Context::with_device_filter(options.gpu.clone())?;
    let jobs = options.jobs.unwrap_or_else(|| jobs_that_fit(&format)).min(plan.len());
    let total = packets.len();
    let all_bytes: u64 = packets.iter().map(|packet| packet.size).sum();
    println!(
        "start device={} pictures={total} bytes={all_bytes} size={}x{} bits={} parts={} jobs={jobs} q={}",
        device.device_name().replace(' ', "_"),
        format.width,
        format.height,
        format.bit_depth,
        plan.len(),
        options.q_index,
    );
    let job = Job {
        input: source.path.clone(),
        format,
        settings,
        device,
        dir: dir.clone(),
        has_check: options.has_check,
        pictures: AtomicUsize::new(0),
        bytes: AtomicU64::new(0),
    };
    let samples = MOST_JOBS.min(plan.len());
    let order = plan::order(plan.len(), samples);
    let done: Mutex<BTreeMap<usize, Done>> = Mutex::new(BTreeMap::new());
    let lock = || done.lock().unwrap_or_else(|e| e.into_inner());
    for index in 0..plan.len() {
        if let Some(part) = job.earlier(index) {
            job.pictures.fetch_add(part.units.len(), Ordering::Relaxed);
            job.bytes.fetch_add(part.bytes(), Ordering::Relaxed);
            lock().insert(index, part);
        }
    }
    let earlier = job.pictures.load(Ordering::Relaxed);
    if earlier > 0 {
        println!("resume pictures={earlier}");
    }
    let is_too_large =
        |new: u64, old: u64| options.least > 0.0 && new as f64 > old as f64 * options.least;
    let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let too_large = AtomicBool::new(false);
    let work = || -> Result<(), String> {
        while !failed.load(Ordering::Relaxed) && !too_large.load(Ordering::Relaxed) {
            let Some(&index) = order.get(next.fetch_add(1, Ordering::Relaxed)) else { break };
            if lock().contains_key(&index) {
                continue;
            }
            let part = job.encode(index, &plan[index]).map_err(|error| {
                failed.store(true, Ordering::Relaxed);
                format!("part {index} of {}: {error}", plan.len())
            })?;
            let mut done = lock();
            done.insert(index, part);
            // The first parts are from all over the video.
            let first: Option<Vec<_>> = order[..samples].iter().map(|i| done.get(i)).collect();
            if let Some(first) = first {
                let new = first.iter().map(|part| part.bytes()).sum();
                let old = order[..samples].iter().map(|&i| plan[i].bytes).sum();
                if is_too_large(new, old) {
                    too_large.store(true, Ordering::Relaxed);
                }
            }
        }
        Ok(())
    };
    let report = |begin: Instant| {
        let pictures = job.pictures.load(Ordering::Relaxed);
        let fps = (pictures - earlier) as f64 / begin.elapsed().as_secs_f64().max(1e-3);
        let bytes = job.bytes.load(Ordering::Relaxed);
        println!("progress pictures={pictures} total={total} fps={fps:.2} bytes={bytes}");
    };
    let begin = Instant::now();
    let results: Vec<Result<(), String>> = std::thread::scope(|scope| {
        let (end, ended) = mpsc::channel::<()>();
        let threads: Vec<_> = (0..jobs).map(|_| scope.spawn(work)).collect();
        scope.spawn(move || {
            while ended.recv_timeout(Duration::from_secs(1)) == Err(mpsc::RecvTimeoutError::Timeout)
            {
                report(begin);
            }
            report(begin);
        });
        let results = threads
            .into_iter()
            .map(|thread| thread.join().unwrap_or_else(|_| Err("a thread panicked".into())));
        let results = results.collect();
        drop(end);
        results
    });
    results.into_iter().collect::<Result<Vec<()>, String>>()?;
    let parts: Vec<Done> = std::mem::take(&mut *lock()).into_values().collect();
    let new: u64 = parts.iter().map(Done::bytes).sum();
    let is_complete = parts.len() == plan.len();
    if !is_complete || is_too_large(new, all_bytes) {
        println!("too_large bytes={new}");
        remove_parts(&dir)?;
        std::fs::remove_file(&name)?;
        let _ = std::fs::remove_dir(&dir);
        return Ok(ExitCode::from(3));
    }
    let count: usize = parts.iter().map(|part| part.units.len()).sum();
    if count != total {
        println!("warning the source has {total} packets, but {count} pictures");
        // Damaged files can lose some.
        if count * 100 < total * 99 {
            return Err("too many pictures of the source are missing".into());
        }
    }
    println!("mux");
    let output =
        finish(&source, &job, &parts, &track(source.video()?, &job.format), options.q_index)?;
    let size = std::fs::metadata(&output)?.len();
    std::fs::rename(output, &options.output)?;
    remove_parts(&dir)?;
    std::fs::remove_file(&name)?;
    let _ = std::fs::remove_dir(&dir);
    let mut line = format!(
        "done pictures={count} bytes={new} size={size} seconds={:.1}",
        start.elapsed().as_secs_f64()
    );
    let errors: Option<f64> =
        parts.iter().map(|part| Some(part.error? * part.units.len() as f64)).sum();
    if let Some(sum) = errors {
        let worst = parts
            .iter()
            .map(|part| part.worst)
            .fold((0.0, 0), |a, b| if b.0 > a.0 { b } else { a });
        let depth = job.format.bit_depth;
        line += &format!(
            " psnr={:.2} worst={:.2} worst_time={:.3}",
            psnr(sum / count as f64, depth),
            psnr(worst.0, depth),
            // In the times of the output
            worst.1 as f64 / 1e6 - source.start()
        );
    }
    println!("{line}");
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let result = match options() {
        Ok(Some(options)) => convert(&options),
        Ok(None) => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
        Err(error) => Err(error),
    };
    result.unwrap_or_else(|error| {
        eprintln!("av2conv: {error}");
        ExitCode::FAILURE
    })
}
