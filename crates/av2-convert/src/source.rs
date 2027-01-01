//! What `ffprobe` and `ffmpeg` tell about a file, and its pictures.
use crate::Error;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};

/// The entries of one stream or of the file, as `ffprobe` prints them
#[derive(Default)]
pub struct Entries(Vec<(String, String)>);

impl Entries {
    /// What is known. `ffprobe` also prints words for what is not.
    pub fn get(&self, key: &str) -> Option<&str> {
        let (_, value) = self.0.iter().find(|(name, _)| name == key)?;
        (!matches!(value.as_str(), "" | "N/A" | "unknown" | "unspecified")).then_some(value)
    }

    pub fn number<T: std::str::FromStr>(&self, key: &str) -> Option<T> {
        self.get(key)?.parse().ok()
    }

    pub fn is(&self, key: &str, value: &str) -> bool {
        self.get(key) == Some(value)
    }

    /// A fraction like `24000/1001` or `1:1`, unless a part of it is 0
    pub fn ratio(&self, key: &str) -> Option<(u64, u64)> {
        let (a, b) = self.get(key)?.split_once(['/', ':'])?;
        let (a, b) = (a.parse().ok()?, b.parse().ok()?);
        (a > 0 && b > 0).then_some((a, b))
    }
}

/// Runs a program to the end. Returns what it printed.
pub fn run(command: &mut Command) -> Result<String, Error> {
    let name = command.get_program().to_string_lossy().into_owned();
    let output = command.stdin(Stdio::null()).output().map_err(|e| format!("{name}: {e}"))?;
    if !output.status.success() {
        let text = String::from_utf8_lossy(&output.stderr);
        return Err(format!("{name}: {}", text.trim()).into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub struct Source {
    pub path: PathBuf,
    pub format: Entries,
    pub streams: Vec<Entries>,
}

/// One packet of the video
#[derive(Clone, Copy)]
pub struct Packet {
    /// When it is shown, in seconds
    pub time: f64,
    pub size: u64,
    pub is_key: bool,
}

impl Source {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let text = run(Command::new("ffprobe")
            .args(["-v", "error", "-show_format", "-show_streams", "-of", "default"])
            .arg(path))?;
        let mut source = Self { path: path.into(), format: Entries::default(), streams: vec![] };
        let mut entries = Entries::default();
        for line in text.lines() {
            match line {
                "[STREAM]" | "[FORMAT]" => entries = Entries::default(),
                "[/STREAM]" => source.streams.push(std::mem::take(&mut entries)),
                "[/FORMAT]" => source.format = std::mem::take(&mut entries),
                _ => {
                    if let Some((key, value)) = line.split_once('=') {
                        entries.0.push((key.into(), value.into()));
                    }
                }
            }
        }
        Ok(source)
    }

    /// When the first stream starts, in seconds
    pub fn start(&self) -> f64 {
        self.format.number("start_time").unwrap_or(0.0)
    }

    /// The first video stream that is not the picture of a cover
    pub fn video(&self) -> Result<&Entries, Error> {
        let is_video =
            |s: &&Entries| s.is("codec_type", "video") && !s.is("DISPOSITION:attached_pic", "1");
        self.streams.iter().find(is_video).ok_or_else(|| "there is no video stream".into())
    }

    /// The packets of the video in the order in which they are shown, or nothing if the file does
    /// not tell the time of each.
    pub fn packets(&self) -> Result<Option<Vec<Packet>>, Error> {
        let text = run(Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "V:0"])
            .args(["-show_entries", "packet=pts_time,size,flags", "-of", "compact=p=0"])
            .arg(&self.path))?;
        let mut packets = Vec::new();
        for line in text.lines() {
            let mut entries = Entries::default();
            for part in line.split('|') {
                if let Some((key, value)) = part.split_once('=') {
                    entries.0.push((key.into(), value.into()));
                }
            }
            let flags = entries.get("flags").unwrap_or("");
            // These are not shown.
            if flags.contains('D') {
                continue;
            }
            let Some(time) = entries.number("pts_time") else { return Ok(None) };
            let size = entries.number("size").unwrap_or(0);
            packets.push(Packet { time, size, is_key: flags.contains('K') });
        }
        packets.sort_by(|a, b| a.time.total_cmp(&b.time));
        Ok((!packets.is_empty()).then_some(packets))
    }
}

/// How pictures come from `ffmpeg`
#[derive(Clone)]
pub struct Format {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub is_full_range: bool,
}

impl Format {
    pub fn new(video: &Entries) -> Result<Self, Error> {
        let (Some(mut width), Some(mut height)) = (video.number("width"), video.number("height"))
        else {
            return Err("the size of the video is not known".into());
        };
        // `ffmpeg` turns the pictures of phones upright.
        if video.number::<f64>("rotation").is_some_and(|angle| (angle / 90.0) as i32 % 2 != 0) {
            (width, height) = (height, width);
        }
        let pixels = video.get("pix_fmt").unwrap_or("yuv420p");
        let is_deep = ["9le", "9be", "10le", "10be", "12le", "12be", "14le", "16le"]
            .iter()
            .any(|depth| pixels.ends_with(depth));
        let is_full_range = video.is("color_range", "pc") || pixels.starts_with("yuvj");
        Ok(Self { width, height, bit_depth: if is_deep { 10 } else { 8 }, is_full_range })
    }
}

/// The pictures between two times, from `ffmpeg`
pub struct Pictures {
    child: Child,
    times: PathBuf,
}

impl Pictures {
    /// Starts to decode the pictures from `start` up to `end`. Their times go to the file `times`.
    pub fn start(
        path: &Path,
        format: &Format,
        (start, end): (Option<f64>, Option<f64>),
        times: &Path,
    ) -> Result<Self, Error> {
        let mut command = Command::new("ffmpeg");
        command.args(["-nostdin", "-v", "error", "-y", "-copyts"]);
        let mut trim = Vec::new();
        if let Some(start) = start {
            // The trim below is exact, in the times of the file.
            command.args([
                "-noaccurate_seek",
                "-seek_timestamp",
                "1",
                "-ss",
                &format!("{start:.6}"),
            ]);
            trim.push(format!("start={start:.6}"));
        }
        if let Some(end) = end {
            trim.push(format!("end={end:.6}"));
        }
        let mut filter = String::new();
        if !trim.is_empty() {
            filter = format!("trim={},", trim.join(":"));
        }
        let Format { width, height, bit_depth, is_full_range } = format;
        let range = if *is_full_range { "pc" } else { "tv" };
        let (pixels, sent) = match (bit_depth, is_full_range) {
            (8, true) => ("yuvj420p|yuv420p", "yuvj420p"),
            (8, false) => ("yuv420p", "yuv420p"),
            _ => ("yuv420p10le", "yuv420p10le"),
        };
        filter += &format!("scale={width}:{height}:out_range={range},format={pixels}");
        command.arg("-i").arg(path);
        command.args(["-map", "0:V:0", "-vf", &filter, "-pix_fmt", sent]);
        command.args(["-fps_mode", "passthrough", "-enc_time_base", "demux"]);
        command.args(["-stats_enc_post_fmt", "{ptsi} {tbi}", "-stats_enc_post"]).arg(times);
        command.args(["-strict", "-1", "-f", "yuv4mpegpipe", "pipe:1"]);
        let child = command.stdin(Stdio::null()).stdout(Stdio::piped()).spawn();
        Ok(Self { child: child.map_err(|e| format!("ffmpeg: {e}"))?, times: times.into() })
    }

    pub fn output(&mut self) -> Result<ChildStdout, Error> {
        self.child.stdout.take().ok_or_else(|| "ffmpeg: its output is taken".into())
    }

    /// Waits for the end. Returns the times of the pictures in microseconds.
    pub fn finish(mut self) -> Result<Vec<i64>, Error> {
        let status = self.child.wait()?;
        if !status.success() {
            return Err(format!("ffmpeg could not decode the video: {status}").into());
        }
        let text = std::fs::read_to_string(&self.times)?;
        std::fs::remove_file(&self.times)?;
        let time = |line: &str| {
            let (ticks, base) = line.split_once(' ')?;
            let (num, den) = base.split_once('/')?;
            let (ticks, num, den): (i128, i128, i128) =
                (ticks.parse().ok()?, num.parse().ok()?, den.trim().parse().ok()?);
            Some((ticks * num * 1_000_000).checked_div_euclid(den)? as i64)
        };
        let times = text.lines().map(time).collect::<Option<Vec<_>>>();
        times.ok_or_else(|| "ffmpeg: the times of pictures are not known".into())
    }
}

impl Drop for Pictures {
    fn drop(&mut self) {
        // It would wait for its output to be read if something else failed.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
