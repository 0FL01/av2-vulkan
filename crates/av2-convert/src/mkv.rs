//! Writes AV2 to Matroska. `ffmpeg` then adds the other streams.
//!
//! Matroska has no official mapping for AV2 yet. This follows the one of AV1 with what the draft of
//! the Alliance for Open Media for MP4 says (<https://github.com/AOMediaCodec/av2-isobmff>): the codec
//! is `V_AV2`, its private data is the content of the `av2C` box, and a block is a temporal unit in
//! the length delimited format without the temporal delimiter. Colors are described by the container.
use crate::Error;
use av2_bitstream::{ObuIter, ObuType};
use std::io::Write;

fn element(id: u32, data: &[u8]) -> Vec<u8> {
    let mut out = header(id, data.len());
    out.extend_from_slice(data);
    out
}

/// The ID and the size of an element. The size has always 8 bytes, which is allowed.
fn header(id: u32, size: usize) -> Vec<u8> {
    let bytes = id.to_be_bytes();
    let mut out = bytes[id.leading_zeros() as usize / 8..].to_vec();
    out.extend((1u64 << 56 | size as u64).to_be_bytes());
    out
}

fn number(id: u32, value: u64) -> Vec<u8> {
    element(id, &value.to_be_bytes())
}

/// What the container tells about the pictures
#[derive(Default)]
pub struct Track {
    pub width: u64,
    pub height: u64,
    /// The shape of samples
    pub sample_ratio: Option<(u64, u64)>,
    /// Nanoseconds from one picture to the next
    pub duration: Option<u64>,
    /// The fields of the element `Colour`
    pub color: Vec<(u32, u64)>,
    /// If pictures have fields, the value of `FieldOrder`
    pub field_order: Option<u64>,
}

/// A temporal unit as a block stores it, and its sequence header if it has one
pub fn block(unit: &[u8]) -> Result<(&[u8], Option<&[u8]>), Error> {
    let mut rest = unit;
    let mut start = 0;
    let mut sequence = None;
    for obu in ObuIter::new(unit) {
        let obu = obu?;
        // The number of bytes comes before each OBU.
        let digits = rest.iter().take_while(|&&byte| byte & 0x80 != 0).count() + 1;
        let size =
            rest[..digits].iter().rev().fold(0, |size, byte| size << 7 | usize::from(byte & 0x7f));
        let (this, after) = rest.split_at(digits + size);
        match obu.header.obu_type {
            ObuType::TemporalDelimiter if start == 0 => start = this.len(),
            ObuType::SequenceHeader => sequence = Some(this),
            _ => {}
        }
        rest = after;
    }
    Ok((&unit[start..], sequence))
}

pub struct Writer<W: Write> {
    output: W,
    cluster: Vec<u8>,
    /// The time of the cluster in milliseconds
    time: i64,
}

impl<W: Write> Writer<W> {
    /// `sequence` is the sequence header with its size before it.
    pub fn new(mut output: W, track: &Track, sequence: &[u8]) -> Result<Self, Error> {
        let head = [
            number(0x4286, 1),
            number(0x42f7, 1),
            number(0x42f2, 4),
            number(0x42f3, 8),
            element(0x4282, b"matroska"),
            number(0x4287, 4),
            number(0x4285, 2),
        ];
        output.write_all(&element(0x1a45dfa3, &head.concat()))?;
        // The segment goes on to the end of the file.
        output.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 255, 255, 255, 255, 255, 255, 255])?;
        let info = [
            number(0x2ad7b1, 1_000_000),
            element(0x4d80, b"av2-vulkan"),
            element(0x5741, b"av2-vulkan"),
        ];
        output.write_all(&element(0x1549a966, &info.concat()))?;

        let mut video = [number(0xb0, track.width), number(0xba, track.height)].concat();
        if let Some((w, h)) = track.sample_ratio
            && w != h
        {
            // The larger shape, so that no samples are lost
            let (width, height) = if w > h {
                ((track.width * w + h / 2) / h, track.height)
            } else {
                (track.width, (track.height * h + w / 2) / w)
            };
            video.extend([number(0x54b0, width), number(0x54ba, height)].concat());
        }
        // 1: fields, 2: frames
        video.extend(number(0x9a, if track.field_order.is_some() { 1 } else { 2 }));
        if let Some(order) = track.field_order {
            video.extend(number(0x9d, order));
        }
        if !track.color.is_empty() {
            let color: Vec<_> = track.color.iter().map(|&(id, value)| number(id, value)).collect();
            video.extend(element(0x55b0, &color.concat()));
        }
        // `av2C`: the version, how many OBUs follow minus 1, and these OBUs
        let private = [&[0, 0], sequence].concat();
        let mut entry = [
            number(0xd7, 1),
            number(0x73c5, 1),
            number(0x83, 1),
            number(0x9c, 0),
            element(0x86, b"V_AV2"),
            element(0x63a2, &private),
        ]
        .concat();
        if let Some(duration) = track.duration {
            entry.extend(number(0x23e383, duration));
        }
        entry.extend(element(0xe0, &video));
        output.write_all(&element(0x1654ae6b, &element(0xae, &entry)))?;
        Ok(Self { output, cluster: Vec::new(), time: 0 })
    }

    /// Adds a block that is shown at `time` milliseconds, which are at least 0.
    pub fn write(&mut self, block: &[u8], time: i64, is_key: bool) -> Result<(), Error> {
        let offset = i16::try_from(time - self.time);
        let is_full = self.cluster.len() > 1 << 22 || (is_key && self.cluster.len() > 1 << 16);
        let offset = match offset {
            Ok(offset) if !is_full && !self.cluster.is_empty() => offset,
            _ => {
                self.end_cluster()?;
                self.time = time;
                self.cluster = number(0xe7, time as u64);
                0
            }
        };
        self.cluster.extend(header(0xa3, block.len() + 4));
        let [a, b] = offset.to_be_bytes();
        self.cluster.extend([0x81, a, b, if is_key { 0x80 } else { 0 }]);
        self.cluster.extend_from_slice(block);
        Ok(())
    }

    fn end_cluster(&mut self) -> Result<(), Error> {
        if !self.cluster.is_empty() {
            self.output.write_all(&header(0x1f43b675, self.cluster.len()))?;
            self.output.write_all(&self.cluster)?;
            self.cluster.clear();
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), Error> {
        self.end_cluster()?;
        Ok(self.output.flush()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_bitstream::write_obu;

    #[test]
    fn blocks_have_no_temporal_delimiter() {
        let sequence = write_obu(ObuType::SequenceHeader, &[7; 200]);
        let frame = write_obu(ObuType::ClosedLoopKey, &[9; 20000]);
        let delimiter = write_obu(ObuType::TemporalDelimiter, &[]);
        let unit = [&delimiter[..], &sequence, &frame].concat();
        let (stored, header) = block(&unit).unwrap();
        assert_eq!(stored, [&sequence[..], &frame].concat());
        assert_eq!(header, Some(&sequence[..]));
        let unit = [delimiter, frame.clone()].concat();
        assert_eq!(block(&unit).unwrap(), (&frame[..], None));
    }

    #[test]
    fn elements() {
        assert_eq!(
            number(0x23e383, 5),
            [0x23, 0xe3, 0x83, 1, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 5]
        );
        assert_eq!(element(0xa3, &[1]), [0xa3, 1, 0, 0, 0, 0, 0, 0, 1, 1]);
    }
}
