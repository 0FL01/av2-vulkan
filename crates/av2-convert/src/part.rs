//! Encodes one part of a video, and decodes it again to compare it with the source.
use crate::plan::Part;
use crate::source::{Format, Pictures};
use crate::{Error, mkv};
use av2_bitstream::ObuIter;
use av2_encoder::{Encoder, Settings, y4m};
use av2_gpu::{Context, Decoder, Downloader, HostPicture};
use std::collections::VecDeque;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// A temporal unit of a part
pub struct Unit {
    pub size: usize,
    pub is_key: bool,
    /// When it is shown, in microseconds
    pub time: i64,
}

/// What is known about an encoded part. It is in a file next to the stream.
pub struct Done {
    pub units: Vec<Unit>,
    /// The mean squared error of luma over all pictures, or nothing if it was not compared
    pub error: Option<f64>,
    /// The largest error of a picture, and when this is shown, in microseconds
    pub worst: (f64, i64),
}

impl Done {
    pub fn bytes(&self) -> u64 {
        self.units.iter().map(|unit| unit.size as u64).sum()
    }

    fn to_text(&self) -> String {
        let error = self.error.map_or("-".into(), |error| error.to_string());
        let mut text = format!("{error} {} {}\n", self.worst.0, self.worst.1);
        for unit in &self.units {
            text += &format!("{} {} {}\n", unit.size, u8::from(unit.is_key), unit.time);
        }
        text + "end\n"
    }

    fn from_text(text: &str) -> Option<Self> {
        let mut lines = text.strip_suffix("end\n")?.lines();
        let mut head = lines.next()?.split(' ');
        let error = head.next()?.parse().ok();
        let worst = (head.next()?.parse().ok()?, head.next()?.parse().ok()?);
        let unit = |line: &str| {
            let mut words = line.split(' ');
            let size = words.next()?.parse().ok()?;
            let is_key = words.next()? == "1";
            Some(Unit { size, is_key, time: words.next()?.parse().ok()? })
        };
        Some(Self { units: lines.map(unit).collect::<Option<_>>()?, error, worst })
    }
}

/// What all parts have in common
pub struct Job {
    pub input: PathBuf,
    pub format: Format,
    pub settings: Settings,
    pub device: Arc<Context>,
    /// Where the encoded parts are
    pub dir: PathBuf,
    pub has_check: bool,
    /// How many pictures are encoded, and how many bytes they have
    pub pictures: AtomicUsize,
    pub bytes: AtomicU64,
}

/// The peak signal to noise ratio for a mean squared error
pub fn psnr(error: f64, bit_depth: u8) -> f64 {
    let most = f64::from((255u32) << (bit_depth - 8));
    10.0 * (most * most / error.max(1e-4)).log10()
}

impl Job {
    pub fn stream(&self, index: usize) -> PathBuf {
        self.dir.join(format!("{index:05}.obu"))
    }

    fn about(&self, index: usize) -> PathBuf {
        self.dir.join(format!("{index:05}.txt"))
    }

    /// The part from an earlier run, if it was done
    pub fn earlier(&self, index: usize) -> Option<Done> {
        let done = Done::from_text(&std::fs::read_to_string(self.about(index)).ok()?)?;
        let size = std::fs::metadata(self.stream(index)).ok()?.len();
        (size == done.bytes() && (done.error.is_some() || !self.has_check)).then_some(done)
    }

    pub fn encode(&self, index: usize, part: &Part) -> Result<Done, Error> {
        let times = self.dir.join(format!("{index:05}.times"));
        let range = (part.start, part.end);
        let mut pictures = Pictures::start(&self.input, &self.format, range, &times)?;
        let mut input = BufReader::with_capacity(1 << 20, pictures.output()?);
        let format @ (width, height, bit_depth) = y4m::read_header(&mut input)?;
        if (width, height) != (self.format.width, self.format.height) {
            return Err(format!("the pictures have {width}x{height} samples").into());
        }
        let mut encoder = Encoder::new((width, height), bit_depth, self.settings)?;
        encoder.use_device(&self.device)?;
        let mut stream = BufWriter::new(std::fs::File::create(self.stream(index))?);
        // The units in the order of the stream, with the number of the picture that each shows
        let mut units: Vec<(usize, bool, usize)> = Vec::new();
        let (mut key, mut count) = (0, 0);
        loop {
            let picture = y4m::read_picture(&mut input, format)?;
            let encoded = match &picture {
                Some(picture) => encoder.push(picture)?,
                None => encoder.finish()?,
            };
            for encoded in encoded {
                // All pictures before a key frame come before it in the stream.
                if encoded.is_key {
                    key = units.len();
                }
                stream.write_all(&encoded.data)?;
                let shown = key + encoded.order_hint as usize;
                units.push((encoded.data.len(), encoded.is_key, shown));
                self.bytes.fetch_add(encoded.data.len() as u64, Ordering::Relaxed);
                self.pictures.fetch_add(1, Ordering::Relaxed);
            }
            if picture.is_none() {
                break;
            }
            count += 1;
        }
        stream.flush()?;
        let times = pictures.finish()?;
        let mut shown: Vec<usize> = units.iter().map(|unit| unit.2).collect();
        shown.sort_unstable();
        if times.len() != count || !shown.into_iter().eq(0..count) {
            let (units, times) = (units.len(), times.len());
            let text = format!("{count} pictures have {units} frames and {times} times");
            return Err(text.into());
        }
        let units = units.iter();
        let units: Vec<_> =
            units.map(|&(size, is_key, n)| Unit { size, is_key, time: times[n] }).collect();
        let mut done = Done { units, error: None, worst: (0.0, 0) };
        if self.has_check {
            self.check(index, part, &times, &mut done)?;
        }
        // This comes last, as it tells that the part is done.
        let about = self.about(index);
        let new = about.with_extension("new");
        std::fs::write(&new, done.to_text())?;
        std::fs::rename(new, about)?;
        Ok(done)
    }

    /// Decodes a part, and compares it with the source.
    fn check(
        &self,
        index: usize,
        part: &Part,
        times: &[i64],
        done: &mut Done,
    ) -> Result<(), Error> {
        let path = self.dir.join(format!("{index:05}.times"));
        let range = (part.start, part.end);
        let mut pictures = Pictures::start(&self.input, &self.format, range, &path)?;
        let mut input = BufReader::with_capacity(1 << 20, pictures.output()?);
        let format = y4m::read_header(&mut input)?;
        let data = std::fs::read(self.stream(index))?;
        let mut decoder = Decoder::new(&self.device)?;
        let downloader = Downloader::new(&self.device);
        let mut copies: VecDeque<HostPicture> = VecDeque::new();
        let (mut count, mut sum) = (0, 0.0);
        let mut compare = |copy: HostPicture| -> Result<(), Error> {
            let source = y4m::read_picture(&mut input, format)?;
            let source = source.ok_or("the stream has more pictures than the source")?;
            let error = error(&source, &copy)?;
            sum += error;
            if error >= done.worst.0 {
                done.worst = (error, times.get(count).copied().unwrap_or(0));
            }
            count += 1;
            Ok(())
        };
        for obu in ObuIter::new(&data) {
            for picture in decoder.decode(&obu?)? {
                copies.push_back(downloader.start(&picture)?);
            }
            while copies.len() > 4 {
                copies.pop_front().map_or(Ok(()), &mut compare)?;
            }
        }
        for picture in decoder.finish()? {
            copies.push_back(downloader.start(&picture)?);
        }
        for copy in copies {
            compare(copy)?;
        }
        if count != times.len() {
            return Err(format!("only {count} of {} pictures can be decoded", times.len()).into());
        }
        done.error = Some(sum / count.max(1) as f64);
        Ok(())
    }

    /// The stream of a part, and its sequence header
    pub fn read(&self, index: usize, done: &Done) -> Result<(Vec<u8>, Vec<u8>), Error> {
        let data = std::fs::read(self.stream(index))?;
        let first = done.units.first().ok_or("a part is empty")?;
        let first = data.get(..first.size).ok_or("a part is not complete")?;
        let sequence = mkv::block(first)?.1.ok_or("a part has no sequence header")?.to_vec();
        Ok((data, sequence))
    }
}

/// The mean squared error of the luma samples of a decoded picture
fn error(source: &av2_encoder::Picture, copy: &HostPicture) -> Result<f64, Error> {
    let area = copy.visible();
    let bytes = if copy.bit_depth <= 8 { 1 } else { 2 };
    let planes = copy.planes()?;
    let luma = planes.first().ok_or("a picture has no samples")?;
    let (start, [width, height]) = area.in_plane((0, 0), luma.stride / bytes);
    if (width, height) != (source.width, source.height) {
        return Err(format!("the decoded pictures have {width}x{height} samples").into());
    }
    let mut sum = 0u64;
    for y in 0..height {
        let row = &luma.data[start * bytes + y * luma.stride..][..width * bytes];
        let source = &source.planes[0].row(y)[..width];
        let square = |a: u16, b: u16| u64::from(a.abs_diff(b)).pow(2);
        sum += if bytes == 1 {
            row.iter().zip(source).map(|(&a, &b)| square(a.into(), b)).sum::<u64>()
        } else {
            let samples = row.chunks_exact(2).map(|s| u16::from_le_bytes([s[0], s[1]]));
            samples.zip(source).map(|(a, &b)| square(a, b)).sum::<u64>()
        };
    }
    Ok(sum as f64 / (width * height) as f64)
}

/// The directory for the parts of `output`, next to it
pub fn dir(output: &Path) -> PathBuf {
    let name = output.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    output.with_file_name(format!(".{name}.av2parts"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_can_be_read_again() {
        let units = vec![
            Unit { size: 10, is_key: true, time: 0 },
            Unit { size: 3, is_key: false, time: -41000 },
        ];
        let text = Done { units, error: Some(1.25), worst: (7.5, 41000) }.to_text();
        let done = Done::from_text(&text).unwrap();
        assert_eq!((done.bytes(), done.error, done.worst), (13, Some(1.25), (7.5, 41000)));
        assert!(done.units[0].is_key && !done.units[1].is_key);
        assert_eq!(done.units[1].time, -41000);
        // One that was not written to the end
        assert!(Done::from_text(&text[..text.len() - 1]).is_none());
    }
}
