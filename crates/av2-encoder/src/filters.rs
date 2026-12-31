//! Chooses the parameters of the in-loop filters by trying them.
use crate::Result;
use av2_bitstream::{CdefParams, CdefStrength, CodedFrame, FrameHeader};
use av2_decoder::{Stage, filter};
use av2_dsp::plane::Plane;
use av2_gpu::FilterPass;
use rayon::prelude::*;
use std::sync::Arc;

/// Adds the filters to the header of a frame. `planes` are its samples without them. Also returns
/// the filtered samples and the squared errors of each plane. A device gets the same results.
pub fn choose(
    mut pass: Option<&mut FilterPass>,
    frame: &CodedFrame,
    planes: &[Plane; 3],
    source: &[Plane; 3],
) -> Result<(FrameHeader, [Plane; 3], [u64; 3])> {
    let mut header = FrameHeader::clone(&frame.header);
    // Filters the planes for each header, and returns the squared errors of each plane.
    let errors = |filtered: &[Plane]| -> [u64; 3] {
        std::array::from_fn(|i| squared_errors(&filtered[i], &source[i]))
    };
    let mut run = |planes: &[Plane], headers: Vec<FrameHeader>| -> Result<Vec<_>> {
        if let Some(pass) = &mut pass {
            let mut frame = frame.clone();
            let run = |header: FrameHeader| {
                frame.header = Arc::new(header);
                let mut filtered = planes.to_vec();
                pass.run(&frame, &mut filtered, Stage::Cdef)?;
                Ok((filtered, [0; 3]))
            };
            let mut results = headers.into_iter().map(run).collect::<Result<Vec<_>>>()?;
            results.par_iter_mut().for_each(|(filtered, sums)| *sums = errors(filtered));
            return Ok(results);
        }
        let run = |header: FrameHeader| {
            let mut frame = frame.clone();
            frame.header = Arc::new(header);
            let filtered = filter(&frame, planes.to_vec(), &None, &mut |_, _| ()).planes;
            let errors = errors(&filtered);
            (filtered, errors)
        };
        Ok(headers.into_par_iter().map(run).collect())
    };
    let best = |results: &[(Vec<Plane>, [u64; 3])], planes: std::ops::Range<usize>| {
        let error = |i: &usize| results[*i].1[planes.clone()].iter().sum::<u64>();
        (0..results.len()).min_by_key(error).unwrap_or(0)
    };

    const DEBLOCK_DELTAS: [i32; 6] = [0, 1, -1, 2, -2, -4];
    let with_deblock = |delta: i32| {
        let mut header = header.clone();
        (header.deblock, header.deblock_delta_q, header.cdef) = ([true; 4], [delta; 4], None);
        header
    };
    let results = run(planes, DEBLOCK_DELTAS.map(with_deblock).to_vec())?;
    let chosen: [usize; 3] = std::array::from_fn(|i| best(&results, i..i + 1));
    let deltas = [chosen[0], chosen[0], chosen[1], chosen[2]].map(|i| DEBLOCK_DELTAS[i]);
    let deblocked: Vec<Plane> = (0..3).map(|i| results[chosen[i]].0[i].clone()).collect();

    // The primary strengths, then the secondary ones
    const PRIMARY: [u8; 9] = [0, 1, 2, 3, 4, 6, 8, 11, 15];
    let damping = 3 + (header.quant.base_q_idx / 64).clamp(0, 3) as u8;
    let with_cdef = |strength: CdefStrength| {
        let mut header = header.clone();
        header.deblock = [false; 4];
        header.cdef = Some(CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
        header
    };
    let mut strength = CdefStrength { y_pri: 0, y_sec: 0, uv_pri: 0, uv_sec: 0 };
    let primary = PRIMARY.map(|v| CdefStrength { y_pri: v, uv_pri: v, ..strength });
    let results = run(&deblocked, primary.map(with_cdef).to_vec())?;
    strength.y_pri = PRIMARY[best(&results, 0..1)];
    strength.uv_pri = PRIMARY[best(&results, 1..3)];
    let secondary = [0, 1, 2, 4].map(|v| CdefStrength { y_sec: v, uv_sec: v, ..strength });
    let mut results = run(&deblocked, secondary.map(with_cdef).to_vec())?;
    let (luma, chroma) = (best(&results, 0..1), best(&results, 1..3));
    strength.y_sec = secondary[luma].y_sec;
    strength.uv_sec = secondary[chroma].uv_sec;
    let errors = [results[luma].1[0], results[chroma].1[1], results[chroma].1[2]];

    header.deblock = [true; 4];
    header.deblock_delta_q = deltas;
    let has_cdef = [strength.y_pri, strength.y_sec, strength.uv_pri, strength.uv_sec] != [0; 4];
    header.cdef =
        has_cdef.then(|| CdefParams { damping, on_skip_txfm: true, strengths: vec![strength] });
    // The strengths of luma do not change chroma.
    let mut filtered = |i: usize, plane: usize| std::mem::take(&mut results[i].0[plane]);
    let filtered = [filtered(luma, 0), filtered(chroma, 1), filtered(chroma, 2)];
    Ok((header, filtered, errors))
}

pub fn squared_errors(a: &Plane, b: &Plane) -> u64 {
    let rows = a.data.chunks(a.stride).zip(b.data.chunks(b.stride)).take(b.height);
    let square = |(a, b): (&u16, &u16)| u64::from(a.abs_diff(*b)).pow(2);
    rows.map(|(a, b)| a[..b.len().min(a.len())].iter().zip(b).map(square).sum::<u64>()).sum()
}
