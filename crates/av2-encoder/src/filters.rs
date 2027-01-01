//! Chooses the parameters of the in-loop filters by trying them.
use crate::Result;
use av2_bitstream::{CdefParams, CdefStrength, CodedFrame, FrameHeader};
use av2_decoder::{Stage, filter};
use av2_dsp::plane::Plane;
use av2_gpu::{FilterTrials, tried_block};
use rayon::prelude::*;
use std::sync::Arc;

/// Adds the filters to the header of a frame. `planes` are its samples without them. Also returns
/// the filtered samples and the squared errors of each plane. A device gets the same results.
pub fn choose(
    mut device: Option<&mut FilterTrials>,
    frame: &CodedFrame,
    planes: &[Plane; 3],
    source: &[Plane; 3],
) -> Result<(FrameHeader, [Plane; 3], [u64; 3])> {
    let mut header = FrameHeader::clone(&frame.header);
    let run = |planes: &[Plane], header: &FrameHeader| {
        let mut frame = frame.clone();
        frame.header = Arc::new(header.clone());
        filter(&frame, planes.to_vec(), &None, &mut |_, _| ()).planes
    };
    let best = |errors: &[[u64; 3]], planes: std::ops::Range<usize>| {
        let error = |i: &usize| errors[*i][planes.clone()].iter().sum::<u64>();
        (0..errors.len()).min_by_key(error).unwrap_or(0)
    };

    // Other strengths of deblocking than the normal ones gain less than 0.1%.
    let mut deblocking = header.clone();
    (deblocking.deblock, deblocking.cdef) = ([true; 4], None);
    let deblocked = match &mut device {
        Some(device) => {
            device.start(frame, planes, source)?;
            Vec::new()
        }
        None => run(planes, &deblocking),
    };

    // The primary strengths, then the secondary ones
    const PRIMARY: [u8; 6] = [0, 1, 2, 4, 7, 12];
    let damping = 3 + (header.quant.base_q_idx / 64).clamp(0, 3) as u8;
    let with_cdef = |strength: CdefStrength| {
        let mut header = header.clone();
        header.deblock = [false; 4];
        header.cdef = Some(CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
        header
    };
    let mut strength = CdefStrength { y_pri: 0, y_sec: 0, uv_pri: 0, uv_sec: 0 };
    // The errors in some of the blocks are enough to choose.
    let cdef_on_host = |strengths: &[CdefStrength]| -> Vec<[u64; 3]> {
        let errors = |&strength: &CdefStrength| {
            let filtered = run(&deblocked, &with_cdef(strength));
            std::array::from_fn(|i| some_squared_errors(&filtered[i], &source[i], i > 0))
        };
        strengths.par_iter().map(errors).collect()
    };
    let strengths = PRIMARY.map(|v| CdefStrength { y_pri: v, uv_pri: v, ..strength });
    let errors = match &mut device {
        Some(device) => device.cdef_errors(frame, Some(&deblocking), damping, &strengths)?,
        None => cdef_on_host(&strengths),
    };
    strength.y_pri = PRIMARY[best(&errors, 0..1)];
    strength.uv_pri = PRIMARY[best(&errors, 1..3)];
    let secondary = [0, 1, 2, 4].map(|v| CdefStrength { y_sec: v, uv_sec: v, ..strength });
    let errors = match &mut device {
        Some(device) => device.cdef_errors(frame, None, damping, &secondary)?,
        None => cdef_on_host(&secondary),
    };
    // The strengths of luma do not change chroma.
    let (luma, chroma) = (best(&errors, 0..1), best(&errors, 1..3));
    strength.y_sec = secondary[luma].y_sec;
    strength.uv_sec = secondary[chroma].uv_sec;

    let filtered = match &mut device {
        Some(device) => {
            let new = |plane: &Plane| Plane::new(plane.width, plane.height);
            let mut filtered: Vec<Plane> = planes.iter().map(new).collect();
            device.finish(frame, &with_cdef(strength), &mut filtered, Stage::Cdef)?;
            filtered
        }
        None => run(&deblocked, &with_cdef(strength)),
    };
    let filtered = <[Plane; 3]>::try_from(filtered).expect("there are three planes");
    let errors = std::array::from_fn(|i| squared_errors(&filtered[i], &source[i]));
    header.deblock = [true; 4];
    let has_cdef = [strength.y_pri, strength.y_sec, strength.uv_pri, strength.uv_sec] != [0; 4];
    header.cdef =
        has_cdef.then(|| CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
    Ok((header, filtered, errors))
}

pub fn squared_errors(a: &Plane, b: &Plane) -> u64 {
    // As many samples as fit into the sum
    const PART: usize = 1024;
    let rows = a.data.chunks(a.stride).zip(b.data.chunks(b.stride)).take(b.height);
    let parts = |(a, b_row): (&[u16], &[u16])| -> u64 {
        let parts = a[..b.width].chunks(PART).zip(b_row[..b.width].chunks(PART));
        parts.map(|(a, b)| u64::from(squares(a, b))).sum()
    };
    rows.map(parts).sum()
}

fn squares(a: &[u16], b: &[u16]) -> u32 {
    a.iter().zip(b).map(|(a, b)| u32::from(a.abs_diff(*b)).pow(2)).sum()
}

/// The squared errors in the blocks that the device looks at
fn some_squared_errors(a: &Plane, b: &Plane, is_chroma: bool) -> u64 {
    let size = if is_chroma { 4 } else { 8 };
    let squares_of = |(x, y): (usize, usize)| -> u64 {
        let (x, y) = tried_block(x, y);
        let row = |plane: &Plane, i: usize| (y * size + i) * plane.stride + x * size;
        let rows = (0..size).map(|i| {
            let (from, to) = (row(a, i), row(b, i));
            u64::from(squares(&a.data[from..from + size], &b.data[to..to + size]))
        });
        rows.sum()
    };
    let (columns, rows) = (a.width / (2 * size), a.height / (4 * size));
    (0..rows).flat_map(|y| (0..columns).map(move |x| (x, y))).map(squares_of).sum()
}
