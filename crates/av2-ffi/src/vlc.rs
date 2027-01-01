//! Private ABI for contrib/vlc-av2. Scan a borrowed VLC peek buffer without
//! consuming bytes (other demuxers must still be able to probe on failure).
mod matroska;

use av2_bitstream::{Error, Obu, ObuType::*, Result, leb128};

#[derive(Default)]
#[repr(C)]
struct Unit {
    size: usize,
    fps: f64,
    sequence: bool,
    key: bool,
    frame: bool,
}

fn scan(data: &[u8], end: bool, ivf: bool) -> Result<Unit> {
    let mut unit = Unit::default();
    let mut delimiter = false;
    while unit.size < data.len() {
        let rest = &data[unit.size..];
        let (size, prefix) = leb128(rest)?;
        let size = size as usize;
        if size == 0 || size > 64 << 20 {
            return Err(Error::Invalid("OBU size"));
        }
        let body = &rest[prefix..];
        // Only the header and first payload bit of the next unit are needed.
        let obu = Obu::parse(&body[..size.min(body.len())])?;
        let kind = obu.header.obu_type;
        let tile = kind.is_tile_group();
        let frame =
            tile || matches!(kind, LeadingSef | RegularSef | LeadingTip | RegularTip | BridgeFrame);
        if !ivf && unit.frame {
            if kind == TemporalDelimiter {
                return Ok(unit);
            }
            if !delimiter
                && (matches!(kind, SequenceHeader | MultiFrameHeader)
                    || (frame
                        && (!tile || obu.payload.first().ok_or(Error::UnexpectedEnd)? & 0x80 != 0)))
            {
                return Ok(unit);
            }
        }
        if body.len() < size {
            return Err(Error::UnexpectedEnd);
        }
        match kind {
            TemporalDelimiter => delimiter = true,
            SequenceHeader => {
                av2_bitstream::SequenceHeader::parse(&obu)?;
                unit.sequence = true;
            }
            ContentInterpretation => {
                if let Some(rate) = av2_bitstream::ContentInterpretation::parse(obu.payload)?
                    .timing
                    .and_then(|t| t.fps())
                {
                    unit.fps = rate;
                }
            }
            ClosedLoopKey if !unit.frame && unit.sequence => unit.key = true,
            _ => {}
        }
        unit.frame |= frame;
        unit.size += prefix + size;
    }
    if end && unit.size != 0 { Ok(unit) } else { Err(Error::UnexpectedEnd) }
}

// The C caller owns both buffers for the duration of this call.
#[unsafe(no_mangle)]
unsafe extern "C" fn av2_vlc_scan(
    data: *const u8,
    len: usize,
    end: bool,
    ivf: bool,
    out: *mut Unit,
) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    match std::panic::catch_unwind(|| scan(bytes, end, ivf)) {
        Ok(Ok(unit)) => {
            unsafe { out.write(unit) };
            super::AV2_OK
        }
        Ok(Err(Error::UnexpectedEnd)) if !end => super::AV2_EAGAIN,
        _ => super::AV2_ERROR,
    }
}

// Private to the plugin: report the actual device and reject software Vulkan
// (e.g. lavapipe) so VLC can reopen with the faster scalar CPU backend.
#[cfg(feature = "gpu")]
#[unsafe(no_mangle)]
unsafe extern "C" fn av2_vlc_device(
    dec: *const super::Av2Decoder,
    name: *mut u8,
    size: usize,
) -> bool {
    let decoder = unsafe { &*dec };
    let super::Backend::Gpu { context, .. } = &decoder.backend else {
        return false;
    };
    if context.is_software() || size == 0 {
        return false;
    }
    let device = context.device_name().as_bytes();
    let len = device.len().min(size - 1);
    unsafe {
        std::ptr::copy_nonoverlapping(device.as_ptr(), name, len);
        name.add(len).write(0);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_bitstream::write_obu;

    #[test]
    fn scanner_handles_short_peeks_and_continuation_tiles() {
        let mut unit = write_obu(ClosedLoopKey, &[0x80]);
        unit.extend(write_obu(ClosedLoopKey, &[0]));
        for n in 0..=unit.len() {
            assert!(matches!(scan(&unit[..n], false, false), Err(Error::UnexpectedEnd)));
        }
        let mut pair = unit.clone();
        pair.extend(write_obu(RegularTileGroup, &[0x80]));
        assert_eq!(scan(&pair, false, false).unwrap().size, unit.len());
        assert_eq!(scan(&pair, true, true).unwrap().size, pair.len());
        assert!(scan(&pair[..pair.len() - 1], true, true).is_err());
        assert!(scan(&[0], true, false).is_err());
        assert!(scan(&[0xff; 8], false, false).is_err());
    }

    #[test]
    fn reference_units_have_valid_sequences_and_boundaries() {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../av2-decoder/tests/data");
        for dir in [root.clone(), root.join("inter"), root.join("others")] {
            for line in std::fs::read_to_string(dir.join("reference.txt")).unwrap().lines() {
                let name = line.split_whitespace().next().unwrap();
                let bytes = std::fs::read(dir.join(format!("{name}.obu"))).unwrap();
                let mut data = &bytes[..];
                assert!(scan(data, true, false).unwrap().sequence, "{name}");
                while !data.is_empty() {
                    let unit = scan(data, true, false).unwrap();
                    assert!(unit.frame && unit.size > 0, "{name}");
                    let part = &data[..unit.size];
                    let delimiters = av2_bitstream::ObuIter::new(part)
                        .filter(|o| o.as_ref().unwrap().header.obu_type == TemporalDelimiter)
                        .count();
                    assert_eq!(delimiters, 1, "{name}");
                    data = &data[unit.size..];
                }
            }
        }
    }
}
