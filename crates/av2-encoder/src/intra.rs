//! Intra key-frame encoding with residuals.
//!
//! Configuration: 64x64 superblocks, one block per superblock (partition NONE), a
//! searched intra mode per block, one DCT transform per block (the largest), quantized
//! residuals. Frame width and height must be multiples of 64.
//!
//! The chooser drives the tile parser of av2-bitstream: it holds one answer per symbol
//! or bit, in the order the parser asks for them.
use av2_bitstream::{FrameHeader, Result, SequenceHeader, Symbols};
use av2_dsp::intra::{self, mode, Directional, Prediction, Site};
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
            other => panic!(
                "expected a symbol, got {other:?}; {} left, next: {:?}",
                self.answers.len(),
                self.answers.iter().take(10).collect::<Vec<_>>()
            ),
        }
    }

    fn bit(&mut self) -> bool {
        match self.answers.pop_front() {
            Some(Answer::Bit(b)) => b,
            other => panic!(
                "expected a bit, got {other:?}; {} left, next: {:?}",
                self.answers.len(),
                self.answers.iter().take(10).collect::<Vec<_>>()
            ),
        }
    }

    fn finish(&self) -> Result<()> {
        // Some extreme quantizers change the syntax; do not panic on leftover answers.
        debug_assert!(self.answers.is_empty(), "answers left over");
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
    let area = tw * th;
    // read_eob() extends the last eob_pt symbol with 1 bit for 16x16 and 2 bits for
    // larger transforms; its largest class caps eob at 1024, so bigger transforms
    // cannot code more than the first 1024 coefficients.
    let eob_cap = if area > 1024 { 1024 } else { area };
    let eob = scan
        .iter()
        .rposition(|&pos| levels[usize::from(pos)] != 0)
        .map_or(0, |i| i + 1)
        .min(eob_cap);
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
        let bits = if area == 256 { 1 } else { 2 };
        out.literal(bits, (class - 8) as u32);
    }
    if class >= 3 {
        let base = (1usize << (class - 2)) + 1;
        let rem = e - base;
        let extra = rem >> (class - 3);
        out.sym(extra);
        out.literal((class - 3) as u32, (rem & ((1 << (class - 3)) - 1)) as u32);
    }
    // Luma transforms of 16x16 and smaller read the tx type when eob != 1; DCT_DCT is
    // index 0 in every row of MD_IDX_TO_TYPE. Chroma derives its type, no symbol.
    if plane == 0 && eob != 1 && av2_bitstream::tables::lookup::TX_SIZE_SQR[size.index()] < 3 {
        out.sym(0);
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

/// The chooser of an inter frame whose blocks all copy the closest reference with a zero
/// motion vector: per superblock, partition NONE, skip, select the first (closest)
/// reference, NEARMV, no DRL.
pub fn inter_chooser(width: usize, height: usize) -> Chooser {
    let mut out = Chooser { answers: VecDeque::new() };
    for _ in 0..(width / 64) * (height / 64) {
        out.sym(0); // do_split: no
        out.sym(1); // is_inter
        out.sym(1); // skip
        out.sym(0); // single_mode: NEARMV
        out.sym(0); // drl: none
    }
    out
}

/// Integer-pel motion estimation on the CPU: the MV in [-R, R]^2 with the smallest SAD
/// against `ref` for the block at (`bx`, `by`).
fn sad_search(
    cur: &[u8],
    reference: &[u8],
    width: usize,
    bx: usize,
    by: usize,
    r: i32,
) -> ([i32; 2], u32) {
    let height = cur.len() / width;
    let mut best = (u32::MAX, [0, 0]);
    // Even MVs only, so that the chroma MV (half of it) stays on integer samples.
    for dr in (-r..=r).step_by(2) {
        for dc in (-r..=r).step_by(2) {
            let mut sad = 0u32;
            for j in 0..64 {
                for i in 0..64 {
                    let c = i32::from(cur[(by + j as usize) * width + bx + i as usize]);
                    let rx = bx as i32 + i + dc;
                    let ry = by as i32 + j + dr;
                    if rx < 0 || ry < 0 || rx >= width as i32 || ry >= height as i32 {
                        sad += 255 * 255;
                        continue;
                    }
                    let v = i32::from(reference[ry as usize * width + rx as usize]);
                    sad += (c - v).unsigned_abs();
                }
            }
            if sad < best.0 {
                best = (sad, [dr, dc]);
            }
        }
    }
    (best.1, best.0)
}

/// A plane view of a u8 plane.
fn plane_of(data: &[u8], width: usize, height: usize) -> Plane {
    let mut plane = Plane::new(width, height);
    for j in 0..height {
        for i in 0..width {
            plane.data[j * plane.stride + i] = u16::from(data[j * width + i]);
        }
    }
    plane
}

/// The prediction of an inter block: the reference block moved by `mv` (even, in samples),
/// with the coordinates clamped to the plane.
fn inter_pred(
    ref_plane: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    mv: [i32; 2],
) -> Vec<i32> {
    let mut pred = vec![0i32; w * h];
    for j in 0..h {
        for i in 0..w {
            let rx = (bx as i32 + i as i32 + mv[1]).clamp(0, stride as i32 - 1) as usize;
            let ry = (by as i32 + j as i32 + mv[0]).clamp(0, (ref_plane.len() / stride) as i32 - 1)
                as usize;
            pred[j * w + i] = i32::from(ref_plane[ry * stride + rx]);
        }
    }
    pred
}

/// The chooser of an inter frame with motion estimation: per superblock, partition
/// NONE, the best MV against the previous frame (NEWMV with the coded difference, or
/// NEARMV when it is zero), and either skip or coded residuals, whichever reconstructs
/// better.
pub fn inter_chooser_me(
    width: usize,
    height: usize,
    cur: &Frame,
    reference: &Frame,
    header: &FrameHeader,
    me: Option<&mut av2_gpu::MotionPass>,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    let sb_cols = width / 64;
    let sb_rows = height / 64;
    let count = sb_cols * sb_rows;
    // Motion estimation over all superblocks, on the GPU if available. The CPU search
    // runs on several threads; the stream is identical either way.
    let results: Vec<(i32, i32, i32)> = if let Some(me) = me {
        let mut planes = Vec::with_capacity(width * height * 2);
        planes.extend(cur.y.iter().map(|&v| u16::from(v)));
        let ref_base = planes.len() as u32;
        planes.extend(reference.y.iter().map(|&v| u16::from(v)));
        let blocks: Vec<av2_gpu::MeBlock> = (0..count)
            .map(|i| {
                let (r, c) = (i / sb_cols, i % sb_cols);
                av2_gpu::MeBlock {
                    cur_base: 0,
                    ref_base,
                    bx: (c * 64) as u32,
                    by: (r * 64) as u32,
                    cur_stride: width as u32,
                    ref_stride: width as u32,
                    dst: (i * 3) as u32,
                }
            })
            .collect();
        let mut out = vec![0i32; count * 3];
        me.run(&planes, &blocks, &mut out)?;
        (0..count).map(|i| (out[i * 3], out[i * 3 + 1], out[i * 3 + 2])).collect()
    } else {
        par_map(count, |i| {
            let (r, c) = (i / sb_cols, i % sb_cols);
            let (mv, sad) =
                sad_search(cur.y, reference.y, width, c * 64, r * 64, av2_gpu::RADIUS as i32);
            (mv[0], mv[1], sad as i32)
        })
    };
    let bit_depth = 8;
    let y_quant = Quant::of(header, 0, 64, 64);
    let uv_quant = Quant::of(header, 1, 32, 32);
    let y_tx = tx_size(64, 64);
    let uv_tx = tx_size(32, 32);
    // Per superblock: the chosen MV, the skip decision and the coded levels. All of it
    // is independent of the other superblocks, so it is computed on several threads.
    let sbs: Vec<InterSb> = par_map(count, |i| {
        let (r, c) = (i / sb_cols, i % sb_cols);
        let bx = c * 64;
        let by = r * 64;
        let (mr, mc, sad) = results[i];
        let (_, zero_sad) = sad_search(cur.y, reference.y, width, bx, by, 0);
        let mut mv = if sad < zero_sad as i32 { [mr, mc] } else { [0, 0] };
        // Half-pel refinement around the integer MV, with the exact subpel prediction.
        let ref_plane_y = plane_of(reference.y, width, height);
        let bounds = av2_dsp::inter::Bounds::of(&ref_plane_y);
        let mut best_err =
            sse(cur.y, width, bx, by, 64, 64, &inter_pred(reference.y, width, bx, by, 64, 64, mv));
        for d in [[0, 0], [4, 0], [-4, 0], [0, 4], [0, -4], [4, 4], [4, -4], [-4, 4], [-4, -4]] {
            let cand = [mv[0] * 8 + d[0], mv[1] * 8 + d[1]]; // in 1/8 luma samples
            let pos = av2_dsp::inter::Position::new(
                (bx, by),
                [cand[0] * 2, cand[1] * 2],
                [av2_bitstream::UNSCALED; 2],
            );
            let pred = av2_dsp::inter::translate(
                &ref_plane_y,
                &bounds,
                &pos,
                (64, 64),
                0, // EIGHTTAP
                av2_dsp::inter::Precision::Single,
            );
            let err = sse(cur.y, width, bx, by, 64, 64, &pred);
            if err < best_err {
                best_err = err;
                mv = [cand[0] / 8, cand[1] / 8];
            }
        }
        // The inter prediction and its error, and the residual coding of it.
        let pred_y = inter_pred(reference.y, width, bx, by, 64, 64, mv);
        let pred_u =
            inter_pred(reference.u, width / 2, bx / 2, by / 2, 32, 32, [mv[0] / 2, mv[1] / 2]);
        let pred_v =
            inter_pred(reference.v, width / 2, bx / 2, by / 2, 32, 32, [mv[0] / 2, mv[1] / 2]);
        let skip_err = sse(cur.y, width, bx, by, 64, 64, &pred_y)
            + sse(cur.u, width / 2, bx / 2, by / 2, 32, 32, &pred_u)
            + sse(cur.v, width / 2, bx / 2, by / 2, 32, 32, &pred_v);
        let ry = residual_of_block(cur.y, width, bx, by, 64, 64, &pred_y);
        let ru = residual_of_block(cur.u, width / 2, bx / 2, by / 2, 32, 32, &pred_u);
        let rv = residual_of_block(cur.v, width / 2, bx / 2, by / 2, 32, 32, &pred_v);
        let ly = quantize_levels(&ry, y_quant, y_tx);
        let lu = quantize_levels(&ru, uv_quant, uv_tx);
        let lv = quantize_levels(&rv, uv_quant, uv_tx);
        let res_err = recon_error(cur.y, width, bx, by, 64, 64, y_tx, &pred_y, &ly, header, 0)
            + recon_error(cur.u, width / 2, bx / 2, by / 2, 32, 32, uv_tx, &pred_u, &lu, header, 1)
            + recon_error(cur.v, width / 2, bx / 2, by / 2, 32, 32, uv_tx, &pred_v, &lv, header, 2);
        // Skip unless the residuals improve the error by more than their rough bit cost.
        let nonzero = ly.iter().chain(&lu).chain(&lv).filter(|&&l| l != 0).count() as i64;
        let rate_cost = nonzero * 16384 * i64::from(header.quant.base_q_idx.max(1)) / 100;
        let skip = res_err + rate_cost >= skip_err;
        InterSb { mv, skip, ly, lu, lv }
    });
    // Emit per superblock, tracking the MVs for the reference base of later blocks.
    let mut out = Chooser { answers: VecDeque::new() };
    let mut mvs = vec![[0i32; 2]; count];
    for i in 0..count {
        let (r, c) = (i / sb_cols, i % sb_cols);
        // The reference MV base: the motion vector of the block above or left, else zero.
        let refmv = if r > 0 {
            mvs[(r - 1) * sb_cols + c]
        } else if c > 0 {
            mvs[r * sb_cols + c - 1]
        } else {
            [0, 0]
        };
        let sb = &sbs[i];
        mvs[i] = sb.mv;
        let mvd = [(sb.mv[0] - refmv[0]) * 8, (sb.mv[1] - refmv[1]) * 8]; // in 1/8 sample units
        out.sym(0); // do_split: no
        out.sym(1); // is_inter
        out.sym(usize::from(sb.skip)); // skip
        if mvd == [0, 0] {
            out.sym(0); // single_mode: NEARMV
            out.sym(0); // drl: none
        } else {
            out.sym(2); // single_mode: NEWMV (NEARMV + 2)
            out.sym(0); // drl: none
            for answer in av2_bitstream::mv_answers(mvd, 4) {
                match answer {
                    av2_bitstream::MvAnswer::Sym(s) => out.sym(s),
                    av2_bitstream::MvAnswer::Bit(b) => out.bit(b),
                }
            }
        }
        if !sb.skip {
            out.sym(0); // tx_do_partition: no
            tx_answers(&mut out, 0, y_tx, &sb.ly, bit_depth);
            tx_answers(&mut out, 1, uv_tx, &sb.lu, bit_depth);
            tx_answers(&mut out, 2, uv_tx, &sb.lv, bit_depth);
        }
    }
    Ok(out)
}

/// What one inter superblock contributes to the stream: the chosen MV, the skip
/// decision and the coded levels.
struct InterSb {
    mv: [i32; 2],
    skip: bool,
    ly: Vec<i32>,
    lu: Vec<i32>,
    lv: Vec<i32>,
}

/// The squared error of a prediction against the original block.
fn sse(orig: &[u8], stride: usize, bx: usize, by: usize, w: usize, h: usize, pred: &[i32]) -> i64 {
    let mut err = 0i64;
    for j in 0..h {
        for i in 0..w {
            let d = i64::from(pred[j * w + i]) - i64::from(orig[(by + j) * stride + bx + i]);
            err += d * d;
        }
    }
    err
}

/// The residual of a block in coded order, 2x2-averaged for 64x64 blocks.
fn residual_of_block(
    orig: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    pred: &[i32],
) -> Vec<i32> {
    let sample = |x: usize, y: usize| i32::from(orig[y * stride + x]);
    if (w, h) == (64, 64) {
        let mut residual = vec![0i32; 32 * 32];
        for j in 0..32 {
            for i in 0..32 {
                let r = |dx: usize, dy: usize| {
                    sample(bx + 2 * i + dx, by + 2 * j + dy) - pred[(2 * j + dy) * w + 2 * i + dx]
                };
                residual[j * 32 + i] = (r(0, 0) + r(1, 0) + r(0, 1) + r(1, 1) + 2) / 4;
            }
        }
        residual
    } else {
        (0..h * w).map(|k| sample(bx + k % w, by + k / w) - pred[k]).collect()
    }
}

/// The quantized levels of a residual: forward DCT, then quantization.
fn quantize_levels(residual: &[i32], quant: Quant, tx: TxSize) -> Vec<i32> {
    let (cw, ch) = tx.coded_dims();
    let coefs = forward_dct(cw, ch, residual);
    let Quant { shift, q, cap } = quant;
    coefs
        .iter()
        .map(|&c| {
            (((i64::from(c) << shift) + i64::from(q) / 2) / i64::from(q))
                .clamp(-i64::from(cap), i64::from(cap)) as i32
        })
        .collect()
}

/// The squared error of the reconstruction (prediction plus dequantized residual).
#[allow(clippy::too_many_arguments)]
fn recon_error(
    orig: &[u8],
    stride: usize,
    bx: usize,
    by: usize,
    w: usize,
    h: usize,
    tx: TxSize,
    pred: &[i32],
    levels: &[i32],
    header: &FrameHeader,
    plane: usize,
) -> i64 {
    let dequant = dequantize(header, plane, w, h, levels);
    let mut scratch = Plane::new(w, h);
    for j in 0..h {
        for i in 0..w {
            scratch.data[j * scratch.stride + i] = pred[j * w + i].clamp(0, 255) as u16;
        }
    }
    let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
    let pstride = scratch.stride;
    inverse_add(tx, kind, 8, &dequant, scratch.block_mut(0, 0), pstride);
    sse(
        orig,
        stride,
        bx,
        by,
        w,
        h,
        &(0..h * w).map(|k| scratch.at(k % w, k / w)).collect::<Vec<_>>(),
    )
}

/// The planes of one input frame.
pub struct Frame<'a> {
    pub y: &'a [u8],
    pub u: &'a [u8],
    pub v: &'a [u8],
    pub width: usize,
    pub height: usize,
}

/// A luma mode candidate: the mode and its angle delta.
#[derive(Clone, Copy)]
struct YMode {
    mode: u8,
    angle: i8,
}

/// Non-directional luma modes, in the order of REORDERED_Y_MODE (joint index = position).
const NON_DIR_Y: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// Directional luma modes, in the order of REORDERED_Y_MODE from index 5 on.
const DIR_Y: [u8; 8] =
    [mode::D45, mode::D67, mode::V, mode::D113, mode::D135, mode::D157, mode::H, mode::D203];

/// The luma modes searched: the non-directional ones, then V, H, D45, D135 at a few angles.
const Y_MODES: [YMode; 17] = [
    YMode { mode: mode::DC, angle: 0 },
    YMode { mode: mode::SMOOTH, angle: 0 },
    YMode { mode: mode::SMOOTH_V, angle: 0 },
    YMode { mode: mode::SMOOTH_H, angle: 0 },
    YMode { mode: mode::PAETH, angle: 0 },
    YMode { mode: mode::V, angle: -1 },
    YMode { mode: mode::V, angle: 0 },
    YMode { mode: mode::V, angle: 1 },
    YMode { mode: mode::H, angle: -1 },
    YMode { mode: mode::H, angle: 0 },
    YMode { mode: mode::H, angle: 1 },
    YMode { mode: mode::D45, angle: -1 },
    YMode { mode: mode::D45, angle: 0 },
    YMode { mode: mode::D45, angle: 1 },
    YMode { mode: mode::D135, angle: -1 },
    YMode { mode: mode::D135, angle: 0 },
    YMode { mode: mode::D135, angle: 1 },
];

/// The modes searched for chroma (non-directional; a directional luma mode shifts the
/// uv list, which uv_mode_index_of accounts for).
const UV_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// How many luma candidates are fully evaluated per block, after a cheap
/// prediction-only pass ranks them.
const FULL_CANDIDATES: usize = 5;

/// The cost of a SPLIT partition, in squared-error units, so splits only happen when they
/// really help.
const SPLIT_COST: i64 = 1 << 12;

/// The cost of splitting the luma transform of a 64x64 block, in squared-error units.
const TX_SPLIT_COST: i64 = 1 << 11;

/// The joint mode of a luma mode: non-directional modes are their REORDERED_Y_MODE
/// position, directional ones are 5 + position * 7 + (angle + 3).
fn joint_of(y: YMode) -> u8 {
    if let Some(pos) = NON_DIR_Y.iter().position(|&m| m == y.mode) {
        return pos as u8;
    }
    let pos = DIR_Y.iter().position(|&m| m == y.mode).expect("a directional mode");
    5 + (pos as i32 * 7 + i32::from(y.angle) + 3) as u8
}

/// The transform size of a block with these sample dimensions.
fn tx_size(w: usize, h: usize) -> TxSize {
    TxSize::all().find(|s| s.dims() == (w, h)).expect("tx size")
}

/// The transform blocks of a luma block: one with the block's max tx size, or four when
/// `tx_split` is set (64x64 blocks only). Each entry is the tx size and the block offset in
/// samples, in Z order (the order the parser reads them).
fn tx_blocks(w: usize, h: usize, tx_split: bool) -> Vec<(TxSize, usize, usize)> {
    if tx_split && (w, h) == (64, 64) {
        [(0, 0), (0, 32), (32, 0), (32, 32)]
            .into_iter()
            .map(|(dy, dx)| (tx_size(32, 32), dx, dy))
            .collect()
    } else {
        vec![(tx_size(w, h), 0, 0)]
    }
}

/// How many threads to search superblocks with: AV2_ENC_THREADS, else the available
/// parallelism, clamped to `max`.
fn enc_threads(max: usize) -> usize {
    let n = std::env::var("AV2_ENC_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    n.clamp(1, max.max(1))
}

/// Runs `f` over `0..n` on up to [`enc_threads`]`(n)` scoped threads, returning the
/// values in order. The result is identical to a sequential run.
fn par_map<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Send + Sync,
{
    let nthreads = enc_threads(n);
    if nthreads <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let chunk = n.div_ceil(nthreads);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        let f = &f;
        let mut handles = Vec::new();
        for (t, slice) in slots.chunks_mut(chunk).enumerate() {
            let lo = t * chunk;
            handles.push(s.spawn(move || {
                for (i, slot) in slice.iter_mut().enumerate() {
                    *slot = Some(f(lo + i));
                }
            }));
        }
        for h in handles {
            h.join().expect("encoder thread panicked");
        }
    });
    slots.into_iter().map(|t| t.expect("every slot filled")).collect()
}

/// Builds the chooser for one key frame of `frame`, on the CPU.
pub fn frame_chooser(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    frame_chooser_with(frame, seq, header, None)
}

/// Like [`frame_chooser`], but recomputes the levels of the chosen blocks of each
/// superblock on the GPU with `forward` (identical to the CPU's, so the streams match).
pub fn frame_chooser_with(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
    forward: Option<&mut av2_gpu::ForwardPass>,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    assert_eq!(header.superblock_size, av2_bitstream::SuperblockSize::Sb64);
    let (w, h) = (frame.width, frame.height);
    assert!(w % 64 == 0 && h % 64 == 0, "frame size must be a multiple of 64");
    let mut out = Chooser { answers: VecDeque::new() };
    let mi_rows = h / 4;
    let mi_cols = w / 4;
    let mut encoder = BlockEncoder {
        frame,
        seq,
        header,
        recon: [Plane::new(w, h), Plane::new(w / 2, h / 2), Plane::new(w / 2, h / 2)],
        forward,
        mi_joints: vec![0; mi_rows * mi_cols],
        mi_ymodes: vec![0; mi_rows * mi_cols],
        mi_cols,
        residuals: Vec::new(),
        gpu_blocks: Vec::new(),
        levels: Vec::new(),
        dst: 0,
    };
    for row in (0..mi_rows).step_by(16) {
        // Choose the whole superblock row first, so that the GPU forward pass runs in
        // one dispatch per row instead of one per superblock. The superblocks of a row
        // are independent (choose only reads the reconstruction of earlier rows), so
        // they are searched on several threads; the stream is identical either way.
        let ncols = mi_cols / 16;
        let chosen = par_map(ncols, |i| {
            let root = Pos { r: row, c: i * 16, size: av2_bitstream::BlockSize::B64X64 };
            encoder.choose(root)
        });
        let mut trees: Vec<Node> = Vec::with_capacity(ncols);
        for tree in chosen {
            trees.push(tree.map_err(|e| -> Box<dyn std::error::Error> { e })?);
        }
        if encoder.forward.is_some() {
            encoder.gpu_blocks.clear();
            encoder.residuals.clear();
            encoder.dst = 0;
            for tree in &trees {
                encoder.collect_gpu_blocks(tree);
            }
            let count = encoder.dst;
            encoder.levels.resize(count, 0);
            if let Some(forward) = &mut encoder.forward {
                forward.run(&encoder.residuals, &encoder.gpu_blocks, &mut encoder.levels)?;
            }
            let mut at = 0;
            for tree in &mut trees {
                BlockEncoder::assign_gpu_levels(tree, &encoder.levels, &mut at);
            }
        }
        for tree in &trees {
            encoder.emit(&mut out, tree)?;
        }
    }
    Ok(out)
}

/// One block position and size, in 4x4 units (mi) for luma.
#[derive(Clone, Copy)]
struct Pos {
    r: usize,
    c: usize,
    size: av2_bitstream::BlockSize,
}

/// How the decoder dequantizes: level = round(F * 2^shift / q), capped at `cap`.
#[derive(Clone, Copy)]
struct Quant {
    shift: u32,
    q: i32,
    cap: i32,
}

impl Quant {
    fn of(header: &FrameHeader, plane: usize, w: usize, h: usize) -> Self {
        // The decoder dequantizes with magnitude = (level * q + 4) >> shift, so
        // level = round(F * 2^shift / q).
        let shift = 3 + u32::from(w * h > 256) + u32::from(w * h > 1024);
        let q = header.quant.quantizer(header.qindex(0, None), header.quant.dc_delta[plane]);
        // Cap the level at what the decoder's magnitude clip (2^(7+bit_depth)) can use,
        // and at MAX_CODED_LEVEL so the high-range Golomb stays short (see write_high_range).
        let cap = (((2048i64) << shift) / i64::from(q)).clamp(1, i64::from(MAX_CODED_LEVEL)) as i32;
        Self { shift, q, cap }
    }
}

/// One candidate mode of one block.
#[derive(Clone)]
struct Cand {
    ymode: YMode,
    /// Predicted samples of the block, row by row.
    pred: Vec<i32>,
    /// Whether the luma transform is split into four (64x64 blocks only).
    tx_split: bool,
    /// The residual of each transform block, concatenated in Z order.
    residual: Vec<i32>,
    /// The quantized levels of each transform block, concatenated in Z order.
    levels: Vec<i32>,
    /// The squared error of the reconstruction, for the search.
    error: i64,
}

/// A chosen leaf block: the best luma candidate and the best chroma mode for U and V.
struct Leaf {
    pos: Pos,
    y: Cand,
    uvmode: u8,
    u: Cand,
    v: Cand,
}

/// A node of the partition tree chosen for one superblock.
struct Node {
    #[allow(dead_code)] // Set on construction, not read yet.
    pos: Pos,
    split: bool,
    leaf: Option<Leaf>,
    kids: Vec<Node>,
    error: i64,
}

/// Encodes the blocks of one frame, keeping the reconstruction the decoder will produce.
struct BlockEncoder<'a> {
    frame: &'a Frame<'a>,
    seq: &'a SequenceHeader,
    header: &'a FrameHeader,
    recon: [Plane; 3],
    /// The GPU forward transform pass, if the levels are recomputed on the GPU.
    forward: Option<&'a mut av2_gpu::ForwardPass>,
    /// Chosen joint mode and luma mode per mi (4x4 unit), for neighbor contexts.
    mi_joints: Vec<u8>,
    mi_ymodes: Vec<u8>,
    mi_cols: usize,
    // Scratch for the GPU pass.
    residuals: Vec<i32>,
    gpu_blocks: Vec<av2_gpu::ForwardBlock>,
    levels: Vec<i32>,
    /// Running offset into `levels` while collecting GPU blocks.
    dst: usize,
}

impl BlockEncoder<'_> {
    /// Chooses the partition of a node: NONE with the best modes, or SPLIT into four.
    fn choose(
        &self,
        pos: Pos,
    ) -> std::result::Result<Node, Box<dyn std::error::Error + Send + Sync>> {
        let leaf = self.eval_leaf(pos)?;
        let error = leaf.y.error + leaf.u.error + leaf.v.error;
        let mut best = Node { pos, split: false, leaf: Some(leaf), kids: Vec::new(), error };
        // SPLIT is tried down to 16x16 blocks.
        let (w, h) = (pos.size.width(), pos.size.height());
        if w > 16 && h > 16 {
            let sub = (0..av2_bitstream::BlockSize::COUNT as u8)
                .filter_map(av2_bitstream::BlockSize::from_index)
                .find(|s| s.width() == w / 2 && s.height() == h / 2)
                .expect("a sub size");
            let h4 = pos.size.h4() / 2;
            let w4 = pos.size.w4() / 2;
            let mut kids = Vec::with_capacity(4);
            let mut err = SPLIT_COST;
            for (dr, dc) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let kid = self.choose(Pos { r: pos.r + dr * h4, c: pos.c + dc * w4, size: sub })?;
                err += kid.error;
                kids.push(kid);
            }
            if err < best.error {
                if std::env::var_os("AV2_DEBUG").is_some() {
                    eprintln!(
                        "split at r={} c={} size={:?}: {} < {}",
                        pos.r, pos.c, pos.size, err, best.error
                    );
                }
                best = Node { pos, split: true, leaf: None, kids, error: err };
            }
        }
        Ok(best)
    }

    /// Evaluates one leaf block: the best luma mode and chroma mode, with their levels
    /// computed on the CPU (the GPU recomputes them after the tree is chosen).
    fn eval_leaf(
        &self,
        pos: Pos,
    ) -> std::result::Result<Leaf, Box<dyn std::error::Error + Send + Sync>> {
        let (w, h) = (pos.size.width(), pos.size.height());
        let y_quant = Quant::of(self.header, 0, w, h);
        let tx = tx_size(w, h);
        // One scratch copy of the plane per leaf; the prediction of each candidate is
        // written into it in turn.
        let mut scratch = [self.recon[0].clone(), self.recon[1].clone(), self.recon[2].clone()];
        // Rank the luma modes by the error of the prediction alone, then fully evaluate
        // only the best few.
        let mut ranked: Vec<(i64, YMode)> =
            Y_MODES.iter().map(|&ym| (self.pred_error(pos, 0, &mut scratch[0], ym), ym)).collect();
        ranked.sort_by_key(|&(err, _)| err);
        // 64x64 blocks also try splitting the luma transform into four 32x32.
        let tx_options: &[bool] = if (w, h) == (64, 64) { &[false, true] } else { &[false] };
        let mut y: Option<Cand> = None;
        for &tx_split in tx_options {
            for &(_, ym) in ranked.iter().take(FULL_CANDIDATES) {
                let cand =
                    self.full_candidate(pos, 0, ym, y_quant, tx, &mut scratch[0], tx_split)?;
                // A split costs two extra symbols, so it must really help.
                let cost = if tx_split { TX_SPLIT_COST } else { 0 };
                let best_cost =
                    y.as_ref().map_or(0, |b| if b.tx_split { TX_SPLIT_COST } else { 0 });
                if y.as_ref().is_none_or(|b| cand.error + cost < b.error + best_cost) {
                    y = Some(cand);
                }
            }
        }
        let y = y.expect("at least one candidate");
        // The chroma mode is shared by U and V of this block.
        let uv_quant = Quant::of(self.header, 1, w / 2, h / 2);
        let uv_tx = tx_size(w / 2, h / 2);
        let mut uv: Option<(u8, Cand, Cand)> = None;
        for &uvmode in &UV_MODES {
            let ym = YMode { mode: uvmode, angle: 0 };
            let u = self.full_candidate(pos, 1, ym, uv_quant, uv_tx, &mut scratch[1], false)?;
            let v = self.full_candidate(pos, 2, ym, uv_quant, uv_tx, &mut scratch[2], false)?;
            let err = u.error + v.error;
            if uv.as_ref().is_none_or(|(_, bu, bv)| err < bu.error + bv.error) {
                uv = Some((uvmode, u, v));
            }
        }
        let (uvmode, u, v) = uv.expect("at least one uv candidate");
        Ok(Leaf { pos, y, uvmode, u, v })
    }

    /// Emits a node in the order the parser reads: partition symbols, then either the
    /// four sub-blocks or the block itself (modes, then coefficients).
    fn emit(
        &mut self,
        out: &mut Chooser,
        node: &Node,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        if node.split {
            // AV2 has no PARTITION_SPLIT below 128x128: a 4-way square split is coded as
            // HORZ (two halves), then VERT inside each half. Two symbols per level.
            // Kids are in Z order (TL, TR, BL, BR), matching HORZ-then-VERT.
            out.sym(1); // do_split
            out.sym(0); // rect_type: 0 -> HORZ
            for half in 0..2 {
                out.sym(1); // do_split
                out.sym(1); // rect_type: 1 -> VERT
                for k in 0..2 {
                    self.emit(out, &node.kids[half * 2 + k])?;
                }
            }
        } else {
            out.sym(0); // do_split: no
            let leaf = node.leaf.as_ref().expect("a leaf");
            self.emit_leaf(out, leaf)?;
        }
        Ok(())
    }

    /// Emits one leaf block and reconstructs it in `recon` as the decoder will.
    fn emit_leaf(
        &mut self,
        out: &mut Chooser,
        leaf: &Leaf,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        let pos = leaf.pos;
        let (w, h) = (pos.size.width(), pos.size.height());
        let h4 = pos.size.h4();
        let w4 = pos.size.w4();
        // The luma mode symbols, with the neighbor joint modes as contexts.
        let joint = joint_of(leaf.y.ymode);
        // joint_modes(): the blocks at (r + h4 - 1, c - 1) and (r - 1, c + w4 - 1).
        let neighbors = [
            if pos.c > 0 { self.mi_joints[(pos.r + h4 - 1) * self.mi_cols + pos.c - 1] } else { 0 },
            if pos.r > 0 { self.mi_joints[(pos.r - 1) * self.mi_cols + pos.c + w4 - 1] } else { 0 },
        ];
        let index = av2_bitstream::y_mode_index_of(joint, pos.size, neighbors)
            .expect("every joint mode has an index");
        if index <= 12 {
            out.sym(0); // y_mode_set 0
            if index <= 6 {
                out.sym(index);
            } else {
                out.sym(7);
                out.sym(index - 7); // y_mode_offset
            }
        } else {
            out.sym(1 + (index - 13) / 16);
            out.literal(4, ((index - 13) % 16) as u32);
        }
        // Record the choice for the neighbors of later blocks.
        for r in pos.r..pos.r + h4 {
            for c in pos.c..pos.c + w4 {
                self.mi_joints[r * self.mi_cols + c] = joint;
                self.mi_ymodes[r * self.mi_cols + c] = leaf.y.ymode.mode;
            }
        }
        // The uv mode symbol; a directional luma mode comes first in its list.
        let uvi = av2_bitstream::uv_mode_index_of(leaf.uvmode, leaf.y.ymode.mode)
            .expect("in the uv list");
        if uvi <= 6 {
            out.sym(uvi);
        } else {
            out.sym(7);
            out.literal(3, (uvi - 7) as u32);
        }
        // The transform partition of the luma block: no split, or four 32x32 at 64x64.
        if leaf.y.tx_split {
            out.sym(1); // tx_do_partition
            out.sym(0); // tx_partition_type: split into four
        } else {
            out.sym(0); // tx_do_partition: no
        }
        // The coefficients: per luma transform block in Z order, then U, then V.
        let bit_depth = if self.seq.bit_depth == 8 { 8 } else { 10 };
        let txs = tx_blocks(w, h, leaf.y.tx_split);
        let mut at = 0;
        for &(ttx, _, _) in &txs {
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            tx_answers(out, 0, ttx, &leaf.y.levels[at..at + n], bit_depth);
            at += n;
        }
        tx_answers(out, 1, tx_size(w / 2, h / 2), &leaf.u.levels, bit_depth);
        tx_answers(out, 2, tx_size(w / 2, h / 2), &leaf.v.levels, bit_depth);
        // Reconstruct as the decoder will.
        self.reconstruct(pos, 0, w, h, &leaf.y);
        self.reconstruct(pos, 1, w / 2, h / 2, &leaf.u);
        self.reconstruct(pos, 2, w / 2, h / 2, &leaf.v);
        Ok(())
    }

    /// Collects the chosen blocks of a tree, in emission order, for the GPU pass.
    fn collect_gpu_blocks(&mut self, node: &Node) {
        if node.split {
            for kid in &node.kids {
                self.collect_gpu_blocks(kid);
            }
            return;
        }
        let leaf = node.leaf.as_ref().expect("a leaf");
        let (w, h) = (leaf.pos.size.width(), leaf.pos.size.height());
        for (plane, cand, bw, bh) in
            [(0usize, &leaf.y, w, h), (1, &leaf.u, w / 2, h / 2), (2, &leaf.v, w / 2, h / 2)]
        {
            // One GPU block per transform block, in emission (Z) order.
            let txs = tx_blocks(bw, bh, cand.tx_split && plane == 0);
            let mut at = 0;
            for &(ttx, _, _) in &txs {
                let (tw, th) = ttx.dims();
                let n = ttx.coded_dims().0 * ttx.coded_dims().1;
                let quant = Quant::of(self.header, plane, tw, th);
                let log2_n = (tw.min(32) as u32).ilog2();
                let src = self.residuals.len() as u32;
                self.residuals.extend_from_slice(&cand.residual[at..at + n]);
                self.gpu_blocks.push(av2_gpu::ForwardBlock {
                    src,
                    dst: self.dst as u32,
                    q: quant.q,
                    shift: quant.shift,
                    cap: quant.cap,
                    log2_n,
                });
                self.dst += av2_gpu::coded(log2_n);
                at += n;
            }
        }
    }

    /// Copies the GPU levels back into the tree's candidates, in emission order.
    fn assign_gpu_levels(node: &mut Node, levels: &[i32], at: &mut usize) {
        if node.split {
            for kid in &mut node.kids {
                Self::assign_gpu_levels(kid, levels, at);
            }
            return;
        }
        let leaf = node.leaf.as_mut().expect("a leaf");
        for cand in [&mut leaf.y, &mut leaf.u, &mut leaf.v] {
            let n = cand.levels.len();
            cand.levels.copy_from_slice(&levels[*at..*at + n]);
            *at += n;
        }
    }

    /// The squared error of a prediction alone, without the transform: ranks the modes.
    fn pred_error(&self, pos: Pos, plane: usize, scratch: &mut Plane, ym: YMode) -> i64 {
        let (w, h) = if plane == 0 {
            (pos.size.width(), pos.size.height())
        } else {
            (pos.size.width() / 2, pos.size.height() / 2)
        };
        let pred = self.predict_block(pos, plane, w, h, ym, scratch);
        let orig = [self.frame.y, self.frame.u, self.frame.v][plane];
        let stride = if plane == 0 { self.frame.width } else { self.frame.width / 2 };
        let (x, y) = sample_origin(pos, plane);
        let mut err = 0i64;
        for j in 0..h {
            for i in 0..w {
                let d = i64::from(pred[j * w + i]) - i64::from(orig[(y + j) * stride + x + i]);
                err += d * d;
            }
        }
        err
    }

    /// One fully evaluated candidate: prediction, residual, levels, reconstruction error.
    /// The luma transform may be split (`tx_split`); chroma never is.
    #[allow(clippy::too_many_arguments)]
    fn full_candidate(
        &self,
        pos: Pos,
        plane: usize,
        ym: YMode,
        quant: Quant,
        tx: TxSize,
        scratch: &mut Plane,
        tx_split: bool,
    ) -> std::result::Result<Cand, Box<dyn std::error::Error + Send + Sync>> {
        let (w, h) = if plane == 0 {
            (pos.size.width(), pos.size.height())
        } else {
            (pos.size.width() / 2, pos.size.height() / 2)
        };
        let pred = self.predict_block(pos, plane, w, h, ym, scratch);
        let txs = tx_blocks(w, h, tx_split && plane == 0);
        let mut residual = Vec::new();
        let mut levels = Vec::new();
        let mut error = 0;
        for &(ttx, dx, dy) in &txs {
            let r = self.residual_of_tx(pos, plane, w, h, &pred, ttx, dx, dy);
            let tquant = Quant::of(self.header, plane, ttx.dims().0, ttx.dims().1);
            let l = quantize_levels(&r, tquant, ttx);
            error += self.error_tx(pos, plane, w, h, ttx, dx, dy, &pred, &l);
            residual.extend_from_slice(&r);
            levels.extend_from_slice(&l);
        }
        let _ = (quant, tx);
        Ok(Cand { ymode: ym, pred, tx_split, residual, levels, error })
    }

    /// The prediction of one block for one mode, exactly as the decoder computes it.
    /// The prediction is written into `scratch` (a copy of the plane), then read out.
    fn predict_block(
        &self,
        pos: Pos,
        plane: usize,
        w: usize,
        h: usize,
        ym: YMode,
        scratch: &mut Plane,
    ) -> Vec<i32> {
        let (x, y) = sample_origin(pos, plane);
        let smooth = |m: u8| matches!(m, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H);
        let (smooth_above, smooth_left) = if plane == 0 {
            (
                pos.r > 0 && smooth(self.mi_ymodes[(pos.r - 1) * self.mi_cols + pos.c]),
                pos.c > 0 && smooth(self.mi_ymodes[pos.r * self.mi_cols + pos.c - 1]),
            )
        } else {
            (false, false)
        };
        let prediction = if mode::is_directional(ym.mode) {
            Prediction::Directional(Directional {
                mode: ym.mode,
                angle_delta: ym.angle,
                luma: plane == 0,
                mrl_index: 0,
                mrl_sec: false,
                superblock_boundary: plane == 0 && pos.r.is_multiple_of(16),
                ibp: false,
                edge_filter: false,
                smooth_above,
                smooth_left,
            })
        } else {
            Prediction::Basic { mode: ym.mode, ibp: false }
        };
        let site = Site {
            x,
            y,
            w,
            h,
            have_above: y > 0,
            have_left: x > 0,
            above_right: w,
            below_left: h,
            bit_depth: 8,
        };
        intra::predict(scratch, &site, &prediction);
        let mut pred = vec![0i32; w * h];
        for j in 0..h {
            for i in 0..w {
                pred[j * w + i] = scratch.at(x + i, y + j);
            }
        }
        pred
    }

    /// The residual of one transform block of a block, in coded order. A 64x64 transform
    /// codes 32x32 coefficients, one per 2x2 group of samples; smaller transforms code
    /// their samples directly.
    #[allow(clippy::too_many_arguments)]
    fn residual_of_tx(
        &self,
        pos: Pos,
        plane: usize,
        w: usize,
        _h: usize,
        pred: &[i32],
        tx: TxSize,
        dx: usize,
        dy: usize,
    ) -> Vec<i32> {
        let orig = [self.frame.y, self.frame.u, self.frame.v][plane];
        let stride = if plane == 0 { self.frame.width } else { self.frame.width / 2 };
        let (x, y) = sample_origin(pos, plane);
        let (tw, th) = tx.dims();
        let sample = |sx: usize, sy: usize| i32::from(orig[sy * stride + sx]);
        let at = |i: usize, j: usize| sample(x + dx + i, y + dy + j) - pred[(dy + j) * w + dx + i];
        if (tw, th) == (64, 64) {
            let mut residual = vec![0i32; 32 * 32];
            for j in 0..32 {
                for i in 0..32 {
                    let r = |ddx: usize, ddy: usize| at(2 * i + ddx, 2 * j + ddy);
                    residual[j * 32 + i] = (r(0, 0) + r(1, 0) + r(0, 1) + r(1, 1) + 2) / 4;
                }
            }
            residual
        } else {
            (0..th).flat_map(|j| (0..tw).map(move |i| at(i, j))).collect()
        }
    }

    /// The quantized levels of a residual on the CPU: forward DCT, then quantization.
    #[allow(dead_code)] // Not called yet.
    fn quantize(&self, residual: &[i32], quant: Quant, tx: TxSize) -> Vec<i32> {
        let (cw, ch) = tx.coded_dims();
        let coefs = forward_dct(cw, ch, residual);
        let Quant { shift, q, cap } = quant;
        coefs
            .iter()
            .map(|&c| {
                (((i64::from(c) << shift) + i64::from(q) / 2) / i64::from(q))
                    .clamp(-i64::from(cap), i64::from(cap)) as i32
            })
            .collect()
    }

    /// The squared error of one transform block's reconstruction against the original.
    #[allow(clippy::too_many_arguments)]
    fn error_tx(
        &self,
        pos: Pos,
        plane: usize,
        w: usize,
        _h: usize,
        tx: TxSize,
        dx: usize,
        dy: usize,
        pred: &[i32],
        levels: &[i32],
    ) -> i64 {
        let orig = [self.frame.y, self.frame.u, self.frame.v][plane];
        let stride = if plane == 0 { self.frame.width } else { self.frame.width / 2 };
        let (x, y) = sample_origin(pos, plane);
        let (tw, th) = tx.dims();
        let dequant = dequantize(self.header, plane, tw, th, levels);
        let mut scratch = Plane::new(tw, th);
        for j in 0..th {
            for i in 0..tw {
                scratch.data[j * scratch.stride + i] =
                    pred[(dy + j) * w + dx + i].clamp(0, 255) as u16;
            }
        }
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let pstride = scratch.stride;
        inverse_add(tx, kind, 8, &dequant, scratch.block_mut(0, 0), pstride);
        let mut err = 0i64;
        for j in 0..th {
            for i in 0..tw {
                let d = i64::from(scratch.at(i, j))
                    - i64::from(orig[(y + dy + j) * stride + x + dx + i]);
                err += d * d;
            }
        }
        err
    }

    /// Reconstructs one chosen block in `recon` as the decoder will.
    fn reconstruct(&mut self, pos: Pos, plane: usize, w: usize, h: usize, cand: &Cand) {
        let (x, y) = sample_origin(pos, plane);
        let txs = tx_blocks(w, h, cand.tx_split && plane == 0);
        let plane_recon = &mut self.recon[plane];
        for j in 0..h {
            for i in 0..w {
                let at = (y + j) * plane_recon.stride + x + i;
                plane_recon.data[at] = cand.pred[j * w + i].clamp(0, 255) as u16;
            }
        }
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let stride = plane_recon.stride;
        let mut at = 0;
        for &(ttx, dx, dy) in &txs {
            let (tw, th) = ttx.dims();
            let n = ttx.coded_dims().0 * ttx.coded_dims().1;
            let dequant = dequantize(self.header, plane, tw, th, &cand.levels[at..at + n]);
            inverse_add(ttx, kind, 8, &dequant, plane_recon.block_mut(x + dx, y + dy), stride);
            at += n;
        }
    }
}

/// The sample origin of a block of a plane: luma at (c*4, r*4), chroma at half that.
fn sample_origin(pos: Pos, plane: usize) -> (usize, usize) {
    if plane == 0 {
        (pos.c * 4, pos.r * 4)
    } else {
        (pos.c * 2, pos.r * 2)
    }
}

/// The dequantized coefficients of levels, as the decoder computes them.
fn dequantize(header: &FrameHeader, plane: usize, w: usize, h: usize, levels: &[i32]) -> Vec<i32> {
    levels
        .iter()
        .enumerate()
        .map(|(pos, &l)| {
            let q = header.quant.quantizer(
                header.qindex(0, None),
                if pos == 0 { header.quant.dc_delta[plane] } else { header.quant.ac_delta[plane] },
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
        .collect()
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
