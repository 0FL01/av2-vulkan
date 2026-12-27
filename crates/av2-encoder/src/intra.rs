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

/// The modes searched for chroma (non-directional; the uv list starts with a directional
/// luma mode, which shifts these indices).
const UV_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];

/// The joint mode of a luma mode: non-directional modes are their REORDERED_Y_MODE
/// position, directional ones are 5 + position * 7 + (angle + 3).
fn joint_of(y: YMode) -> u8 {
    if let Some(pos) = NON_DIR_Y.iter().position(|&m| m == y.mode) {
        return pos as u8;
    }
    let pos = DIR_Y.iter().position(|&m| m == y.mode).expect("a directional mode");
    5 + (pos as i32 * 7 + i32::from(y.angle) + 3) as u8
}

/// Builds the chooser for one key frame of `frame`, on the CPU.
pub fn frame_chooser(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    frame_chooser_with(frame, seq, header, None)
}

/// Like [`frame_chooser`], but computes the forward transform and quantization of every
/// candidate block of a superblock on the GPU with `forward`, in one dispatch.
pub fn frame_chooser_with(
    frame: &Frame,
    seq: &SequenceHeader,
    header: &FrameHeader,
    mut forward: Option<&mut av2_gpu::ForwardPass>,
) -> std::result::Result<Chooser, Box<dyn std::error::Error>> {
    assert_eq!(header.superblock_size, av2_bitstream::SuperblockSize::Sb64);
    let (w, h) = (frame.width, frame.height);
    assert!(w % 64 == 0 && h % 64 == 0, "frame size must be a multiple of 64");
    let mut out = Chooser { answers: VecDeque::new() };
    let mut encoder = BlockEncoder {
        frame,
        seq,
        header,
        recon: [Plane::new(w, h), Plane::new(w / 2, h / 2), Plane::new(w / 2, h / 2)],
        forward,
        residuals: Vec::new(),
        gpu_blocks: Vec::new(),
        levels: Vec::new(),
        sb: None,
        joints: Vec::new(),
        ymodes: Vec::new(),
        sb_cols: w / 64,
    };
    encoder.joints.resize((w / 64) * (h / 64), 0);
    encoder.ymodes.resize((w / 64) * (h / 64), 0);
    let mi_rows = h / 4;
    let mi_cols = w / 4;
    for row in (0..mi_rows).step_by(16) {
        for col in (0..mi_cols).step_by(16) {
            let luma = Block {
                plane: 0,
                x: col * 4,
                y: row * 4,
                w: 64,
                h: 64,
                have_above: row > 0,
                have_left: col > 0,
            };
            let chroma = |plane| Block {
                plane,
                x: col * 2,
                y: row * 2,
                w: 32,
                h: 32,
                have_above: row > 0,
                have_left: col > 0,
            };
            encoder.begin_superblock(luma, [chroma(1), chroma(2)], col / 16, row / 16)?;
            encoder.finish_superblock(&mut out)?;
        }
    }
    Ok(out)
}

/// One block to encode.
#[derive(Clone, Copy)]
struct Block {
    plane: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    have_above: bool,
    have_left: bool,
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

/// One candidate mode of one block: its prediction, residual and (later) levels.
struct Cand {
    ymode: YMode,
    /// Predicted samples of the block, row by row.
    pred: Vec<i32>,
    /// The quantized levels, filled in when the forward transform runs.
    levels: Vec<i32>,
}

/// The candidates of one block, and the chosen one.
struct BlockSearch {
    block: Block,
    size: TxSize,
    quant: Quant,
    cands: Vec<Cand>,
}

/// The candidates of the chroma mode of one superblock: one mode, predicted and coded
/// for both U and V (they share the one uv_mode symbol).
struct UvCand {
    uvmode: u8,
    u: Cand,
    v: Cand,
}

/// A superblock being encoded: the luma mode search and the chroma mode search.
struct Superblock {
    y: BlockSearch,
    uv: Vec<UvCand>,
    uv_quant: Quant,
    uv_size: TxSize,
    uv_block: Block, // the U block; V has the same position and size
    /// Position of the superblock in the grid, in superblocks.
    sb_col: usize,
    sb_row: usize,
}

/// Encodes the blocks of one frame, keeping the reconstruction the decoder will produce.
struct BlockEncoder<'a> {
    frame: &'a Frame<'a>,
    seq: &'a SequenceHeader,
    header: &'a FrameHeader,
    recon: [Plane; 3],
    /// The GPU forward transform pass, if the levels are computed on the GPU.
    forward: Option<&'a mut av2_gpu::ForwardPass>,
    /// The residuals of the current superblock's candidates, for the GPU pass.
    residuals: Vec<i32>,
    /// One GPU block per candidate, in the order the candidates were made.
    gpu_blocks: Vec<av2_gpu::ForwardBlock>,
    levels: Vec<i32>,
    sb: Option<Superblock>,
    /// The chosen joint mode and luma mode of each superblock, row by row, for the
    /// neighbor contexts of later superblocks.
    joints: Vec<u8>,
    ymodes: Vec<u8>,
    sb_cols: usize,
}

impl BlockEncoder<'_> {
    /// Searches the luma mode and the chroma mode of one superblock, queueing the
    /// forward transforms of all candidates for the GPU pass.
    fn begin_superblock(
        &mut self,
        y_block: Block,
        [u_block, v_block]: [Block; 2],
        sb_col: usize,
        sb_row: usize,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        self.residuals.clear();
        self.gpu_blocks.clear();
        let y_quant = Quant::of(self.header, y_block.plane, y_block.w, y_block.h);
        let y_size = TxSize::all().find(|s| s.dims() == (y_block.w, y_block.h)).expect("tx size");
        let mut y_cands = Vec::with_capacity(Y_MODES.len());
        for &ym in &Y_MODES {
            y_cands.push(self.candidate(y_block, ym, y_quant, sb_col, sb_row)?);
        }
        let uv_quant = Quant::of(self.header, u_block.plane, u_block.w, u_block.h);
        let uv_size = TxSize::all().find(|s| s.dims() == (u_block.w, u_block.h)).expect("tx size");
        let mut uv = Vec::with_capacity(UV_MODES.len());
        for &uvmode in &UV_MODES {
            let ym = YMode { mode: uvmode, angle: 0 };
            let u = self.candidate(u_block, ym, uv_quant, sb_col, sb_row)?;
            let v = self.candidate(v_block, ym, uv_quant, sb_col, sb_row)?;
            uv.push(UvCand { uvmode, u, v });
        }
        self.sb = Some(Superblock {
            y: BlockSearch { block: y_block, size: y_size, quant: y_quant, cands: y_cands },
            uv,
            uv_quant,
            uv_size,
            uv_block: u_block,
            sb_col,
            sb_row,
        });
        Ok(())
    }

    /// One candidate of a block: prediction, residual, and levels (on the CPU) or a GPU
    /// block (on the GPU, levels arrive with [`BlockEncoder::finish_superblock`]).
    fn candidate(
        &mut self,
        b: Block,
        ym: YMode,
        quant: Quant,
        sb_col: usize,
        sb_row: usize,
    ) -> std::result::Result<Cand, Box<dyn std::error::Error>> {
        let pred = self.predict_block(b, ym, sb_col, sb_row);
        let residual = self.residual_of(b, &pred);
        let levels = if self.forward.is_some() {
            let src = self.residuals.len() as u32;
            self.residuals.extend_from_slice(&residual);
            let dst = self.gpu_blocks.len() * av2_gpu::CODED;
            self.gpu_blocks.push(av2_gpu::ForwardBlock {
                src,
                dst: dst as u32,
                q: quant.q,
                shift: quant.shift,
                cap: quant.cap,
                flags: 0,
            });
            vec![0; av2_gpu::CODED]
        } else {
            self.quantize(&residual, quant)
        };
        Ok(Cand { ymode: ym, pred, levels })
    }

    /// Runs the GPU pass for the current superblock (if any), then chooses the modes by
    /// the squared error of the reconstruction, emits the symbols, and reconstructs.
    fn finish_superblock(
        &mut self,
        out: &mut Chooser,
    ) -> std::result::Result<(), Box<dyn std::error::Error>> {
        // The GPU blocks are in candidate order: luma candidates, then per chroma
        // candidate U then V.
        if let Some(forward) = &mut self.forward {
            let count = self.gpu_blocks.len() * av2_gpu::CODED;
            self.levels.resize(count, 0);
            forward.run(&self.residuals, &self.gpu_blocks, &mut self.levels)?;
            let sb = self.sb.as_mut().expect("begin_superblock first");
            let mut at = 0;
            for cand in sb.y.cands.iter_mut() {
                cand.levels.copy_from_slice(&self.levels[at..at + av2_gpu::CODED]);
                at += av2_gpu::CODED;
            }
            for cand in sb.uv.iter_mut() {
                cand.u.levels.copy_from_slice(&self.levels[at..at + av2_gpu::CODED]);
                at += av2_gpu::CODED;
                cand.v.levels.copy_from_slice(&self.levels[at..at + av2_gpu::CODED]);
                at += av2_gpu::CODED;
            }
        }
        let sb = self.sb.take().expect("begin_superblock first");
        // Choose the luma mode by the error of the reconstruction.
        let y_chosen =
            sb.y.cands
                .iter()
                .enumerate()
                .map(|(i, cand)| (i, self.error(&sb.y.block, sb.y.size, sb.y.quant, cand)))
                .min_by_key(|&(_, err)| err)
                .map(|(i, _)| i)
                .unwrap_or(0);
        let y_cand = &sb.y.cands[y_chosen];
        // Choose the chroma mode by the error of both chroma planes.
        let uv_chosen = sb
            .uv
            .iter()
            .enumerate()
            .map(|(i, cand)| {
                let eu = self.error(&sb.uv_block, sb.uv_size, sb.uv_quant, &cand.u);
                let ev = self.error(
                    &Block { plane: 2, ..sb.uv_block },
                    sb.uv_size,
                    sb.uv_quant,
                    &cand.v,
                );
                (i, eu + ev)
            })
            .min_by_key(|&(_, err)| err)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let uv_cand = &sb.uv[uv_chosen];
        // partition NONE, then the luma mode symbols, then the uv mode symbol.
        out.sym(0);
        let ym = y_cand.ymode;
        let joint = joint_of(ym);
        let at = sb.sb_row * self.sb_cols + sb.sb_col;
        let neighbors = [
            if sb.sb_col > 0 { self.joints[at - 1] } else { 0 },
            if sb.sb_row > 0 { self.joints[at - self.sb_cols] } else { 0 },
        ];
        let index =
            av2_bitstream::y_mode_index_of(joint, av2_bitstream::BlockSize::B64X64, neighbors)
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
        self.joints[at] = joint;
        self.ymodes[at] = ym.mode;
        let uvi = av2_bitstream::uv_mode_index_of(uv_cand.uvmode, ym.mode).expect("in the uv list");
        if uvi <= 6 {
            out.sym(uvi);
        } else {
            out.sym(7);
            out.literal(3, (uvi - 7) as u32);
        }
        // The coefficients of the luma block, then U, then V.
        let bit_depth = if self.seq.bit_depth == 8 { 8 } else { 10 };
        tx_answers(out, 0, sb.y.size, &y_cand.levels, bit_depth);
        tx_answers(out, 1, sb.uv_size, &uv_cand.u.levels, bit_depth);
        tx_answers(out, 2, sb.uv_size, &uv_cand.v.levels, bit_depth);
        // Reconstruct as the decoder will.
        self.reconstruct(&sb.y.block, sb.y.size, y_cand);
        self.reconstruct(&sb.uv_block, sb.uv_size, &uv_cand.u);
        self.reconstruct(&Block { plane: 2, ..sb.uv_block }, sb.uv_size, &uv_cand.v);
        Ok(())
    }

    /// The prediction of one block for one mode, exactly as the decoder computes it.
    fn predict_block(&self, b: Block, ym: YMode, sb_col: usize, sb_row: usize) -> Vec<i32> {
        let mut scratch = self.recon[b.plane].clone();
        let smooth = |m: u8| matches!(m, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H);
        let (smooth_above, smooth_left) = if b.plane == 0 {
            let at = sb_row * self.sb_cols + sb_col;
            (
                sb_row > 0 && smooth(self.ymodes[at - self.sb_cols]),
                sb_col > 0 && smooth(self.ymodes[at - 1]),
            )
        } else {
            (false, false)
        };
        let prediction = if mode::is_directional(ym.mode) {
            Prediction::Directional(Directional {
                mode: ym.mode,
                angle_delta: ym.angle,
                luma: b.plane == 0,
                mrl_index: 0,
                mrl_sec: false,
                superblock_boundary: b.y.is_multiple_of(64),
                ibp: false,
                edge_filter: false,
                smooth_above,
                smooth_left,
            })
        } else {
            Prediction::Basic { mode: ym.mode, ibp: false }
        };
        let site = Site {
            x: b.x,
            y: b.y,
            w: b.w,
            h: b.h,
            have_above: b.have_above,
            have_left: b.have_left,
            above_right: b.w,
            below_left: b.h,
            bit_depth: 8,
        };
        intra::predict(&mut scratch, &site, &prediction);
        let mut pred = vec![0i32; b.w * b.h];
        for j in 0..b.h {
            for i in 0..b.w {
                pred[j * b.w + i] = scratch.at(b.x + i, b.y + j);
            }
        }
        pred
    }

    /// The residual of a block in coded order: 32x32, 2x2-averaged for 64x64 blocks.
    fn residual_of(&self, b: Block, pred: &[i32]) -> Vec<i32> {
        let orig = [self.frame.y, self.frame.u, self.frame.v][b.plane];
        let stride = if b.plane == 0 { self.frame.width } else { self.frame.width / 2 };
        let sample = |x: usize, y: usize| i32::from(orig[y * stride + x]);
        let (w, h) = (b.w, b.h);
        if (w, h) == (64, 64) {
            // A 64x64 transform codes 32x32 coefficients, one per 2x2 group of samples.
            let mut residual = vec![0i32; 32 * 32];
            for j in 0..32 {
                for i in 0..32 {
                    let r = |dx: usize, dy: usize| {
                        sample(b.x + 2 * i + dx, b.y + 2 * j + dy)
                            - pred[(2 * j + dy) * w + 2 * i + dx]
                    };
                    residual[j * 32 + i] = (r(0, 0) + r(1, 0) + r(0, 1) + r(1, 1) + 2) / 4;
                }
            }
            residual
        } else {
            (0..h * w).map(|k| sample(b.x + k % w, b.y + k / w) - pred[k]).collect()
        }
    }

    /// The quantized levels of a residual on the CPU: forward DCT, then quantization.
    fn quantize(&self, residual: &[i32], quant: Quant) -> Vec<i32> {
        let coefs = forward_dct(32, 32, residual);
        let Quant { shift, q, cap } = quant;
        coefs
            .iter()
            .map(|&c| {
                (((i64::from(c) << shift) + i64::from(q) / 2) / i64::from(q))
                    .clamp(-i64::from(cap), i64::from(cap)) as i32
            })
            .collect()
    }

    /// The squared error of a candidate's reconstruction against the original block.
    fn error(&self, b: &Block, size: TxSize, quant: Quant, cand: &Cand) -> i64 {
        let _ = quant;
        let orig = [self.frame.y, self.frame.u, self.frame.v][b.plane];
        let stride = if b.plane == 0 { self.frame.width } else { self.frame.width / 2 };
        let dequant = dequantize(self.header, b.plane, b.w, b.h, &cand.levels);
        let mut plane = Plane::new(b.w, b.h);
        for j in 0..b.h {
            for i in 0..b.w {
                plane.data[j * plane.stride + i] = cand.pred[j * b.w + i].clamp(0, 255) as u16;
            }
        }
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let plane_stride = plane.stride;
        inverse_add(size, kind, 8, &dequant, plane.block_mut(0, 0), plane_stride);
        let mut err = 0i64;
        for j in 0..b.h {
            for i in 0..b.w {
                let d = i64::from(plane.at(i, j)) - i64::from(orig[(b.y + j) * stride + b.x + i]);
                err += d * d;
            }
        }
        err
    }

    /// Reconstructs one chosen block in `recon` as the decoder will.
    fn reconstruct(&mut self, b: &Block, size: TxSize, cand: &Cand) {
        let dequant = dequantize(self.header, b.plane, b.w, b.h, &cand.levels);
        let plane_recon = &mut self.recon[b.plane];
        for j in 0..b.h {
            for i in 0..b.w {
                let at = (b.y + j) * plane_recon.stride + b.x + i;
                plane_recon.data[at] = cand.pred[j * b.w + i].clamp(0, 255) as u16;
            }
        }
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let stride = plane_recon.stride;
        inverse_add(size, kind, 8, &dequant, plane_recon.block_mut(b.x, b.y), stride);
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
