//! Only probe the Matroska track header. VLC's native demuxer handles the
//! segment, clusters, timestamps, cues, audio, subtitles and attachments.
use av2_bitstream::{Error, ObuIter, ObuType, Result, SequenceHeader};

const INVALID: Error = Error::Invalid("Matroska AV2 track");

fn vint(input: &mut &[u8], id: bool) -> Result<u64> {
    let first = *input.first().ok_or(Error::UnexpectedEnd)?;
    let n = first.leading_zeros() as usize + 1;
    if n > 8 || (id && n > 4) {
        return Err(INVALID);
    }
    let bytes = input.get(..n).ok_or(Error::UnexpectedEnd)?;
    *input = &input[n..];
    let value = number(bytes)?;
    if id {
        return Ok(value);
    }
    let marker = 1 << (7 * n);
    let size = value ^ marker;
    // All data bits set means unknown size (even for a one-byte VINT).
    Ok(if size == marker - 1 { u64::MAX } else { size })
}

fn element<'a>(input: &mut &'a [u8]) -> Result<(u64, &'a [u8])> {
    let id = vint(input, true)?;
    let size = vint(input, false)?;
    if size == u64::MAX {
        return Err(INVALID);
    }
    let len = usize::try_from(size).map_err(|_| INVALID)?;
    let data = input.get(..len).ok_or(Error::UnexpectedEnd)?;
    *input = &input[len..];
    Ok((id, data))
}

fn number(data: &[u8]) -> Result<u64> {
    if data.is_empty() || data.len() > 8 {
        return Err(INVALID);
    }
    Ok(data.iter().fold(0u64, |v, &b| (v << 8) | u64::from(b)))
}

// These fields are missing or incomplete in VLC 3's Matroska mapping.
#[derive(Default, Debug, PartialEq)]
#[repr(C)]
struct Colour {
    matrix: u8,
    transfer: u8,
    horizontal: u8,
    vertical: u8,
}

fn colour(mut video: &[u8]) -> Result<Colour> {
    let mut out = Colour::default();
    while !video.is_empty() {
        let (id, mut fields) = element(&mut video)?;
        if id != 0x55b0 {
            continue;
        }
        while !fields.is_empty() {
            let (id, data) = element(&mut fields)?;
            let field = match id {
                0x55b1 => &mut out.matrix,
                0x55ba => &mut out.transfer,
                0x55b7 => &mut out.horizontal,
                0x55b8 => &mut out.vertical,
                _ => continue,
            };
            *field = number(data)?.try_into().unwrap_or_default();
        }
    }
    Ok(out)
}

fn tracks(mut input: &[u8]) -> Result<(&[u8], Colour)> {
    let mut found = None;
    while !input.is_empty() {
        let (id, mut entry) = element(&mut input)?;
        if id != 0xae {
            continue;
        }
        let mut video = false;
        let mut codec = &[][..];
        let mut private = &[][..];
        let mut color = Colour::default();
        while !entry.is_empty() {
            let (id, data) = element(&mut entry)?;
            match id {
                0x83 => video = number(data)? == 1,
                0x86 => codec = data,
                0x63a2 => private = data,
                0xe0 => color = colour(data)?,
                _ => {}
            }
        }
        if !video {
            continue;
        }
        // VLC 3 does not expose TrackNumber to es_out_Add. av2conv has
        // exactly one video track; never guess between unknown codecs.
        if found.is_some() || codec != b"V_AV2" {
            return Err(INVALID);
        }
        let [0, count, config @ ..] = private else { return Err(INVALID) };
        let mut obus = ObuIter::new(config);
        let mut sequence = false;
        for _ in 0..=*count {
            let obu = obus.next().ok_or(INVALID)??;
            match obu.header.obu_type {
                ObuType::SequenceHeader => {
                    SequenceHeader::parse(&obu)?;
                    sequence = true;
                }
                ObuType::MetadataShort | ObuType::MetadataGroup | ObuType::Padding => {}
                _ => return Err(INVALID),
            }
        }
        if !sequence || obus.next().is_some() {
            return Err(INVALID);
        }
        found = Some((config, color));
    }
    found.ok_or(INVALID)
}

fn probe(mut data: &[u8]) -> Result<(&[u8], Colour)> {
    if element(&mut data)?.0 != 0x1a45dfa3 || vint(&mut data, true)? != 0x18538067 {
        return Err(INVALID);
    }
    // The Segment may have unknown size. Never request the whole file.
    let size = vint(&mut data, false)?;
    data = &data[..size.min(data.len() as u64) as usize];
    loop {
        let (id, body) = element(&mut data)?;
        match id {
            0x1654ae6b => return tracks(body).map_err(|_| INVALID),
            0x1f43b675 => return Err(INVALID),
            _ => {}
        }
    }
}

/// The returned configuration borrows VLC's peek buffer until the next read.
#[unsafe(no_mangle)]
unsafe extern "C" fn av2_vlc_mkv(
    data: *const u8,
    len: usize,
    config: *mut *const u8,
    size: *mut usize,
    color: *mut Colour,
) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    match std::panic::catch_unwind(|| probe(bytes)) {
        Ok(Ok((private, fields))) => {
            unsafe {
                config.write(private.as_ptr());
                size.write(private.len());
                color.write(fields);
            }
            crate::AV2_OK
        }
        Ok(Err(Error::UnexpectedEnd)) => crate::AV2_EAGAIN,
        _ => crate::AV2_ERROR,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_bitstream::{ChromaFormat, write_obu};

    fn element(id: u32, body: &[u8]) -> Vec<u8> {
        let mut bytes = id.to_be_bytes()[id.leading_zeros() as usize / 8..].to_vec();
        bytes.extend(((1 << 56) | body.len() as u64).to_be_bytes());
        bytes.extend(body);
        bytes
    }

    fn header(codec: &[u8], private: &[u8]) -> Vec<u8> {
        let color = [element(0x55b1, &[9]), element(0x55ba, &[16])].concat();
        let video = [
            element(0x86, codec),
            element(0x83, &[1]),
            element(0xe0, &element(0x55b0, &color)),
            element(0x63a2, private),
        ]
        .concat();
        let audio = [element(0x83, &[2]), element(0x86, b"A_AAC")].concat();
        let tracks = [element(0xae, &audio), element(0xae, &video)].concat();
        [
            element(0x1a45dfa3, &element(0x4282, b"matroska")),
            vec![0x18, 0x53, 0x80, 0x67, 0xff],
            element(0xec, b"V_AV2"), // A string match is not a track.
            element(0x1654ae6b, &tracks),
        ]
        .concat()
    }

    #[test]
    fn matroska_probe_requires_a_complete_av2_track() {
        let seq = SequenceHeader::simple((320, 180), 10, ChromaFormat::Yuv420).write().unwrap();
        let config = write_obu(ObuType::SequenceHeader, &seq);
        let mut private = vec![0, 0];
        private.extend(&config);
        let bytes = header(b"V_AV2", &private);
        for n in 0..bytes.len() {
            assert_eq!(probe(&bytes[..n]), Err(Error::UnexpectedEnd));
        }
        let (obus, color) = probe(&bytes).unwrap();
        assert_eq!(obus, config);
        assert_eq!((color.matrix, color.transfer), (9, 16));
        assert!(probe(&header(b"V_AV1", &private)).is_err());
        private[1] = 1;
        assert!(probe(&header(b"V_AV2", &private)).is_err());
        private.extend(write_obu(ObuType::RegularTileGroup, &[0x80]));
        assert!(probe(&header(b"V_AV2", &private)).is_err());
        assert!(probe(&header(b"V_AV2", &[0, 0, 1, 4])).is_err());
        assert!(probe(&[0; 8]).is_err());
    }
}
