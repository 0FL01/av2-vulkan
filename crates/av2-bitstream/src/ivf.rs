//! Minimal IVF container reader for AV2 sample streams (`DKIF` header).
//!
//! IVF stores a 32-byte (or longer) header followed by frames prefixed with a
//! 4-byte little-endian payload size and an 8-byte little-endian timestamp.
//! For AV2, each frame payload already contains length-delimited OBUs.
use crate::{Error, Result};
use std::borrow::Cow;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IvfHeader {
    pub fourcc: [u8; 4],
    pub width: u16,
    pub height: u16,
    pub timebase_den: u32,
    pub timebase_num: u32,
    pub frame_count: u32,
}

impl IvfHeader {
    /// Returns the container frame rate in frames per second when the timebase
    /// is valid and within a sane playback range (`0.1..=1000.0`).
    pub fn fps(&self) -> Option<f64> {
        if self.timebase_den == 0 || self.timebase_num == 0 {
            return None;
        }
        let fps = f64::from(self.timebase_den) / f64::from(self.timebase_num);
        (fps.is_finite() && (0.1..=1000.0).contains(&fps)).then_some(fps)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IvfFrame<'a> {
    pub pts: u64,
    pub data: &'a [u8],
}

/// Returns `true` when `data` begins with the IVF `DKIF` signature.
pub fn is_ivf(data: &[u8]) -> bool {
    data.len() >= 32 && &data[0..4] == b"DKIF"
}

/// Parses an IVF container into its header and frame slices.
pub fn parse_ivf(data: &[u8]) -> Result<(IvfHeader, Vec<IvfFrame<'_>>)> {
    if !is_ivf(data) {
        return Err(Error::Invalid("not an IVF file"));
    }
    let header_len = usize::from(u16::from_le_bytes([data[6], data[7]]));
    if header_len < 32 || header_len > data.len() {
        return Err(Error::Invalid("invalid IVF header length"));
    }
    let header = IvfHeader {
        fourcc: [data[8], data[9], data[10], data[11]],
        width: u16::from_le_bytes([data[12], data[13]]),
        height: u16::from_le_bytes([data[14], data[15]]),
        timebase_den: u32::from_le_bytes([data[16], data[17], data[18], data[19]]),
        timebase_num: u32::from_le_bytes([data[20], data[21], data[22], data[23]]),
        frame_count: u32::from_le_bytes([data[24], data[25], data[26], data[27]]),
    };
    let mut frames = Vec::new();
    let mut pos = header_len;
    while pos < data.len() {
        if data.len() - pos < 12 {
            return Err(Error::UnexpectedEnd);
        }
        let size =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let pts = u64::from_le_bytes([
            data[pos + 4],
            data[pos + 5],
            data[pos + 6],
            data[pos + 7],
            data[pos + 8],
            data[pos + 9],
            data[pos + 10],
            data[pos + 11],
        ]);
        let start = pos + 12;
        let end = start.checked_add(size).ok_or(Error::Invalid("IVF frame size overflow"))?;
        if end > data.len() {
            return Err(Error::UnexpectedEnd);
        }
        frames.push(IvfFrame { pts, data: &data[start..end] });
        pos = end;
    }
    Ok((header, frames))
}

/// Accepts either an IVF container or a raw length-delimited OBU stream and
/// returns the optional IVF header paired with contiguous OBU bytes.
pub fn extract_obu_bytes(data: &[u8]) -> Result<(Option<IvfHeader>, Cow<'_, [u8]>)> {
    if !is_ivf(data) {
        return Ok((None, Cow::Borrowed(data)));
    }
    let (header, frames) = parse_ivf(data)?;
    let total = frames.iter().map(|f| f.data.len()).sum();
    let mut out = Vec::with_capacity(total);
    for frame in frames {
        out.extend_from_slice(frame.data);
    }
    Ok((Some(header), Cow::Owned(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_ivf(den: u32, num: u32, frames: &[(u64, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"DKIF");
        out.extend_from_slice(&0u16.to_le_bytes()); // version
        out.extend_from_slice(&32u16.to_le_bytes()); // header_len
        out.extend_from_slice(b"AV02");
        out.extend_from_slice(&320u16.to_le_bytes());
        out.extend_from_slice(&240u16.to_le_bytes());
        out.extend_from_slice(&den.to_le_bytes());
        out.extend_from_slice(&num.to_le_bytes());
        out.extend_from_slice(&(frames.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &(pts, payload) in frames {
            out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            out.extend_from_slice(&pts.to_le_bytes());
            out.extend_from_slice(payload);
        }
        out
    }

    #[test]
    fn parses_ivf_and_fps() {
        let data = make_ivf(30000, 1001, &[(0, b"\x01\xaa"), (1, b"\x02\xbb\xcc")]);
        let (header, obu) = extract_obu_bytes(&data).unwrap();
        let header = header.unwrap();
        assert_eq!(header.fourcc, *b"AV02");
        assert_eq!((header.width, header.height), (320, 240));
        assert_eq!(header.frame_count, 2);
        let fps = header.fps().unwrap();
        assert!((fps - 30000.0 / 1001.0).abs() < 1e-6);
        assert_eq!(&*obu, b"\x01\xaa\x02\xbb\xcc");

        let (_, frames) = parse_ivf(&data).unwrap();
        assert_eq!(frames[0].pts, 0);
        assert_eq!(frames[1].pts, 1);

        let ivf_25 = make_ivf(25, 1, &[]);
        assert_eq!(parse_ivf(&ivf_25).unwrap().0.fps(), Some(25.0));

        let ivf_zero = make_ivf(0, 0, &[]);
        assert_eq!(parse_ivf(&ivf_zero).unwrap().0.fps(), None);
    }

    #[test]
    fn rejects_truncated_ivf_and_passes_through_raw_obu() {
        let mut truncated = make_ivf(25, 1, &[(0, b"hello")]);
        truncated.pop();
        assert_eq!(parse_ivf(&truncated), Err(Error::UnexpectedEnd));

        let raw = b"\x04\x01\x02\x03";
        let (header, bytes) = extract_obu_bytes(raw).unwrap();
        assert!(header.is_none());
        assert_eq!(&*bytes, raw);
    }
}
