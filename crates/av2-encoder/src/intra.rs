//! Intra key-frame encoding with residuals.
//!
//! Configuration: 64x64 superblocks, one block per superblock (partition NONE), DC
//! prediction, one DCT transform per block (the largest), quantized residuals. Frame
//! width and height must be multiples of 64.
//!
//! The chooser drives the tile parser of av2-bitstream: it holds one answer per symbol
//! or bit, in the order the parser asks for them.
use av2_bitstream::{FrameHeader, Result, SequenceHeader, Symbols};
use av2_dsp::plane::Plane;
use av2_dsp::scan::{scan, TxClass};
use av2_dsp::transform::{inverse_add, Tx1d, TxKind, TxSize};
use std::collections::VecDeque;

/// One answer of the chooser: a symbol value, or a raw bit.
#[derive(Clone, Copy, Debug)]
enum Answer {
    Sym(usize),
    Bit(bool),
}

/// Drives the tile parser with precomputed answers.
pub struct Chooser {
    answers: VecDeque<Answer>,
}

impl Chooser {
    fn sym(&mut self, v: usize) {
        self.answers.push_back(Answer::Sym(v));
    }
    fn bit(&mut self, b: bool) {
        self.answers.push_back(Answer::Bit(b));
    }
    /// A literal of `bits` bits, most significant first.
    fn literal(&mut self, bits: u32, v: u32) {
        for i in (0..bits).rev() {
            self.bit(v >> i & 1 != 0);
        }
    }
}

impl Symbols for Chooser {
    fn symbol<const LEN: usize>(&mut self, _cdf: &mut [u16; LEN]) -> usize {
        match self.answers.pop_front() {
            Some(Answer::Sym(s)) => s,
            other => panic!("expected a symbol, got {other:?}"),
        }
    }

    fn bit(&mut self) -> bool {
        match self.answers.pop_front() {
            Some(Answer::Bit(b)) => b,
            other => panic!("expected a bit, got {other:?}"),
        }
    }

    fn finish(&self) -> Result<()> {
        assert!(self.answers.is_empty(), "answers left over");
        Ok(())
    }
}

/// round2() of the specification.
fn round2(v: i64, shift: u32) -> i32 {
    ((v + (1 << (shift - 1))) >> shift) as i32
}

/// Forward 1D DCT with the kernel table, transposed relative to the inverse.
fn forward_1d(x: &[i32], kernel: &[i8], shift: u32) -> Vec<i32> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let sum: i64 = (0..n).map(|j| i64::from(x[j]) * i64::from(kernel[i * n + j])).sum();
            round2(sum, shift)
        })
        .collect()
}

/// Forward 2D DCT_DCT of a block of `w` by `h` samples.
fn forward_dct(w: usize, h: usize, samples: &[i32]) -> Vec<i32> {
    let size = TxSize::all().find(|s| s.dims() == (w, h)).unwrap();
    let (row_shift, col_shift) = size.shifts();
    // Calibrated so that inverse_2d(forward(x)) is close to x (see the test below).
    let shift = row_shift + col_shift - 11;
    forward_dct_with(w, h, samples, shift)
}

fn forward_dct_with(w: usize, h: usize, samples: &[i32], shift: u32) -> Vec<i32> {
    let kernel_w = Tx1d::Dct.kernel(w).expect("DCT kernel");
    let kernel_h = Tx1d::Dct.kernel(h).expect("DCT kernel");
    let (shift_w, shift_h) = (shift, shift);
    let rows: Vec<Vec<i32>> =
        samples.chunks_exact(w).map(|row| forward_1d(row, kernel_w, shift_w)).collect();
    let mut out = vec![0; w * h];
    for x in 0..w {
        let col: Vec<i32> = rows.iter().map(|row| row[x]).collect();
        let col = forward_1d(&col, kernel_h, shift_h);
        for (y, v) in col.into_iter().enumerate() {
            out[y * w + x] = v;
        }
    }
    out
}

/// The DC prediction of a block, as the decoder computes it (section 7.13.2.10).
fn dc_predict(
    recon: &Plane,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    have_above: bool,
    have_left: bool,
) -> i32 {
    let sum = |edge: &[i32]| edge.iter().sum::<i32>();
    let above = || (0..w).map(|i| recon.at(x + i, y - 1)).collect::<Vec<i32>>();
    let left = || (0..h).map(|i| recon.at(x - 1, y + i)).collect::<Vec<i32>>();
    let approx_divide = |n: i32, d: u32| {
        // resolve_division() of the specification, enough for these sizes
        let mut q = n / d as i32;
        let r = n - q * d as i32;
        if 2 * r >= d as i32 {
            q += 1;
        }
        q
    };
    match (have_above, have_left) {
        (true, true) => approx_divide(sum(&above()) + sum(&left()), (w + h) as u32).min(255),
        (true, false) => round2(i64::from(sum(&above())), w.ilog2()).min(255),
        (false, true) => round2(i64::from(sum(&left())), h.ilog2()).min(255),
        (false, false) => 128,
    }
}

/// The largest level the encoder writes; anything above max_level goes into the
/// high-range Golomb, so this only bounds its length (MAX_GOLOMB_LENGTH is 20).
const MAX_CODED_LEVEL: i32 = 4096;

/// Appends the answers for one transform block: skip flag, eob, coefficients.
fn tx_answers(
    out: &mut Chooser,
    plane: usize,
    size: TxSize,
    levels: &[i32], // quantized levels in coded order, row by row
    bit_depth: u32,
) {
    let (tw, th) = size.coded_dims();
    let scan = scan(tw.ilog2(), th.ilog2(), TxClass::TwoD);
    let eob = scan.iter().rposition(|&pos| levels[usize::from(pos)] != 0).map_or(0, |i| i + 1);
    let _ = (tw, th);
    // txb_skip: flag true means all coefficients are zero.
    out.sym(usize::from(eob == 0));
    if eob == 0 {
        return;
    }
    // eob_pt_1024 branch of read_eob().
    let e = eob;
    let class = if e == 1 { 1 } else { (e - 1).ilog2() + 2 } as usize;
    if class <= 7 {
        out.sym(class - 1);
    } else {
        out.sym(7);
        out.literal(2, (class - 8) as u32);
    }
    if class >= 3 {
        let base = (1usize << (class - 2)) + 1;
        let rem = e - base;
        let extra = rem >> (class - 3);
        out.sym(extra);
        out.literal((class - 3) as u32, (rem & ((1 << (class - 3)) - 1)) as u32);
    }
    // First pass: base and br symbols, in reverse scan order. Each non-zero
    // coefficient remembers its high range for the second pass.
    let w_log2 = tw.ilog2();
    let mut found: Vec<(usize, i32, Option<u32>)> = Vec::new(); // (scan index, level, high)
    for c in (0..eob).rev() {
        let pos = usize::from(scan[c]);
        let level = levels[pos].unsigned_abs() as usize;
        let (row, col) = (pos >> w_log2, pos & (tw - 1));
        let low = TxClass::TwoD.is_low_frequency(row, col, plane);
        let base_levels = if low { 4 } else { 2 };
        let is_eob_pos = c == eob - 1;
        // max_level of read_coeffs(): a base value at or above it reads a high range.
        let max_level = if plane == 0 {
            if low {
                8
            } else {
                6
            }
        } else if low {
            5
        } else {
            6
        };
        // The largest symbol of this position's base CDF.
        let base_max = match (plane, low, is_eob_pos) {
            (0, true, true) => 4,   // coeff_base_lf_eob, LEN 6
            (0, false, true) => 2,  // coeff_base_eob, LEN 4
            (0, true, false) => 5,  // coeff_base_lf, LEN 7
            (0, false, false) => 3, // coeff_base, LEN 5
            (_, true, true) => 4,   // coeff_base_lf_eob_uv, LEN 6
            (_, false, true) => 2,  // coeff_base_eob_uv, LEN 4
            (_, true, false) => 5,  // coeff_base_lf_uv, LEN 7
            (_, false, false) => 3, // coeff_base_uv, LEN 5
        };
        let br_allowed = !(low && plane > 0);
        // The base value: the level itself below max_level, else max_level (the rest
        // of the level goes into the high range).
        let v = level.min(max_level);
        // Split v into the base symbol and the optional br symbol. At the eob position
        // the value is 1 + sym, plus br when 1 + sym > base_levels.
        let (sym, br): (usize, Option<usize>) = if is_eob_pos {
            if v <= base_levels {
                (v - 1, None)
            } else if br_allowed {
                let sym = base_max.min(v - 1);
                (sym, Some(v - 1 - sym))
            } else {
                (v - 1, None) // v <= 1 + base_max because v <= max_level
            }
        } else if v <= base_levels {
            (v, None)
        } else if br_allowed {
            (base_levels + 1, Some(v - base_levels - 1))
        } else {
            (v, None) // v <= base_max because v <= max_level
        };
        debug_assert!(sym <= base_max);
        if let Some(br) = br {
            debug_assert!(br <= 3);
        }
        out.sym(sym);
        if let Some(br) = br {
            out.sym(br);
        }
        if level != 0 {
            let high = (level >= max_level).then(|| (level - v) as u32);
            found.push((c, levels[pos], high));
        }
    }
    // Second pass: signs, then high ranges, over the non-zero coefficients in the same
    // order. `average` is the running average of the high ranges, as the decoder keeps it.
    let mut average: u32 = 0;
    for &(c, level, high) in &found {
        let pos = usize::from(scan[c]);
        let negative = level < 0;
        if plane == 0 && pos == 0 {
            out.sym(usize::from(negative)); // dc_sign
        } else {
            out.bit(negative);
        }
        if let Some(high) = high {
            write_high_range(out, high, average);
            average = (high + average) >> 1;
        }
    }
    let _ = bit_depth;
}

/// Writes the Golomb code of `high` that read_high_range() reads back, with the running
/// `average` as the prediction.
fn write_high_range(out: &mut Chooser, high: u32, predicted: u32) {
    let m = predicted.max(1).ilog2().clamp(1, 6);
    let max = (m + 4).min(6);
    let q = high >> m;
    if q < max {
        for _ in 0..q {
            out.bit(false);
        }
        out.bit(true);
        out.literal(m, high - (q << m));
    } else {
        // Escape: the decoder's q loop must reach max, so max zeros come first; the
        // length Golomb then follows.
        for _ in 0..max {
            out.bit(false);
        }
        let r = high - (max << m);
        let k = m + 1;
        let l = (r + (1 << k)).ilog2() - k;
        for _ in 0..l {
            out.bit(false);
        }
        out.bit(true);
        let lit = r - ((1 << (l + k)) - (1 << k));
        out.literal(l + k, lit);
    }
}

/// The planes of one input frame.
pub struct Frame<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// Builds the chooser for one key frame of `frame`.
pub fn frame_chooser(frame: &Frame, seq: &SequenceHeader, header: &FrameHeader) -> Chooser {
    assert_eq!(header.superblock_size, av2_bitstream::SuperblockSize::Sb64);
    let (w, h) = (frame.width, frame.height);
    assert!(w % 64 == 0 && h % 64 == 0, "frame size must be a multiple of 64");
    let mut out = Chooser { answers: VecDeque::new() };
    let mut encoder = BlockEncoder {
        frame,
        seq,
        header,
        recon: [Plane::new(w, h), Plane::new(w / 2, h / 2), Plane::new(w / 2, h / 2)],
    };
    let mi_rows = h / 4;
    let mi_cols = w / 4;
    for row in (0..mi_rows).step_by(16) {
        for col in (0..mi_cols).step_by(16) {
            // partition NONE: one 64x64 block; y_mode DC, uv_mode DC
            out.sym(0);
            out.sym(0);
            out.sym(0);
            out.sym(0);
            // Luma 64x64 block.
            encoder.encode_block(
                &mut out,
                Block {
                    plane: 0,
                    x: col * 4,
                    y: row * 4,
                    w: 64,
                    h: 64,
                    have_above: row > 0,
                    have_left: col > 0,
                },
            );
            // Chroma 32x32 blocks, U then V.
            for plane in 1..=2 {
                encoder.encode_block(
                    &mut out,
                    Block {
                        plane,
                        x: col * 2,
                        y: row * 2,
                        w: 32,
                        h: 32,
                        have_above: row > 0,
                        have_left: col > 0,
                    },
                );
            }
        }
    }
    out
}

/// One block to encode.
struct Block {
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    have_above: bool,
    have_left: bool,
}

/// Encodes the blocks of one frame, keeping the reconstruction the decoder will produce.
struct BlockEncoder<'a> {
    frame: &'a Frame<'a>,
    seq: &'a SequenceHeader,
    header: &'a FrameHeader,
    recon: [Plane; 3],
}

impl BlockEncoder<'_> {
    /// Encodes one block: predicts, transforms, quantizes, appends the answers, and
    /// reconstructs the block in `recon` as the decoder will.
    fn encode_block(&mut self, out: &mut Chooser, b: Block) {
        let Block { plane, x, y, w, h, have_above, have_left } = b;
        let frame = self.frame;
        let seq = self.seq;
        let header = self.header;
        let recon = &mut self.recon;
        let orig = [frame.y, frame.u, frame.v][plane];
        let stride = if plane == 0 { frame.width } else { frame.width / 2 };
        let pred = dc_predict(&recon[plane], x, y, w, h, have_above, have_left);
        let mut residual = vec![0i32; w * h];
        for j in 0..h {
            for i in 0..w {
                residual[j * w + i] = i32::from(orig[(y + j) * stride + x + i]) - pred;
            }
        }
        let size = TxSize::all().find(|s| s.dims() == (w, h)).expect("tx size");
        // 64x64 transforms are 32x32 with each coefficient covering a 2x2 area: average first.
        let (cw, ch) = size.coded_dims();
        let coefs = if (w, h) == (cw * 2, ch * 2) {
            let mut avg = vec![0i32; cw * ch];
            for j in 0..ch {
                for i in 0..cw {
                    avg[j * cw + i] = (residual[(2 * j) * w + 2 * i]
                        + residual[(2 * j) * w + 2 * i + 1]
                        + residual[(2 * j + 1) * w + 2 * i]
                        + residual[(2 * j + 1) * w + 2 * i + 1]
                        + 2)
                        / 4;
                }
            }
            forward_dct(cw, ch, &avg)
        } else {
            forward_dct(w, h, &residual)
        };
        // The decoder dequantizes with magnitude = (level * q + 4) >> shift, so
        // level = round(F * 2^shift / q).
        let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024);
        let q_deq = header.quant.quantizer(header.qindex(0, None), header.quant.dc_delta[plane]);
        // Cap the level at what the decoder's magnitude clip (2^(7+bit_depth)) can use,
        // and at MAX_CODED_LEVEL so the high-range Golomb stays short (see write_high_range).
        let cap = (((2048i64) << shift) / i64::from(q_deq)).clamp(1, i64::from(MAX_CODED_LEVEL));
        let mut levels = vec![0i32; cw * ch];
        for (i, &c) in coefs.iter().enumerate() {
            levels[i] = (((i64::from(c) << shift) + i64::from(q_deq) / 2) / i64::from(q_deq))
                .clamp(-cap, cap) as i32;
        }
        let _ = (q_deq, shift);
        let bit_depth = if seq.bit_depth == 8 { 8 } else { 10 };
        tx_answers(out, plane, size, &levels, bit_depth);
        // Reconstruct as the decoder does.
        let dequant: Vec<i32> = levels
            .iter()
            .enumerate()
            .map(|(pos, &l)| {
                let q = header.quant.quantizer(
                    header.qindex(0, None),
                    if pos == 0 {
                        header.quant.dc_delta[plane]
                    } else {
                        header.quant.ac_delta[plane]
                    },
                );
                let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024);
                let product = (l.unsigned_abs() as u64 * q as u64) & 0xff_ffff;
                let magnitude = ((product + 4) >> shift) as i32;
                if l < 0 {
                    -magnitude
                } else {
                    magnitude
                }
            })
            .collect();
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        {
            let plane_recon = &mut recon[plane];
            // Write the prediction first, then add the residual like the decoder.
            for j in 0..h {
                for i in 0..w {
                    let at = (y + j) * plane_recon.stride + x + i;
                    plane_recon.data[at] = pred.clamp(0, 255) as u16;
                }
            }
        }
        let stride = recon[plane].stride;
        inverse_add(size, kind, 8, &dequant, recon[plane].block_mut(x, y), stride);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::transform::inverse_2d;

    #[test]
    fn forward_dct_round_trips_through_the_inverse() {
        let size = TxSize::all().find(|s| s.dims() == (32, 32)).unwrap();
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let mut state = 12345u32;
        let x: Vec<i32> = (0..32 * 32)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 16) % 200) as i32 - 100
            })
            .collect();
        let f = forward_dct(32, 32, &x);
        let back = inverse_2d(size, kind, 8, &f);
        let err: f64 = back
            .iter()
            .zip(&x)
            .map(|(a, b)| {
                let d = *a as f64 - *b as f64;
                d * d
            })
            .sum::<f64>()
            / (32 * 32) as f64;
        let input: f64 = x
            .iter()
            .map(|v| {
                let d = *v as f64;
                d * d
            })
            .sum::<f64>()
            / (32 * 32) as f64;
        // The round trip keeps most of the energy (the i8 kernel is not exact).
        assert!(err < input / 4.0, "round-trip mse {err} vs input mse {input}");
    }
}
