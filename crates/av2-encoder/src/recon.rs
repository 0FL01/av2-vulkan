//! Predicts blocks from decoded samples and quantizes the difference to the source.
use crate::SUPERBLOCK;
use crate::analysis::{
    Choice, Chroma, Inter, Modes, Tree, best_from_luma, predict_from_luma, prediction, residual,
    site, tx_of, tx_size,
};
use crate::motion::{self, Mv};
use crate::transform::{coefficient_scale, forward};
use av2_bitstream::{
    BlockPartition, BlockSize, FrameHeader, LumaTransform, Motion, TileSymbols, transform_types,
};
use av2_dsp::intra::{self, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::secondary::{self, Secondary};
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};

/// The quantizers of a frame.
pub struct Quantizers {
    /// The distance between levels, for the DC and AC coefficients of each plane, in units of
    /// the specification
    steps: [[u32; 2]; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    /// How much squared errors count in each plane
    weights: [f32; 3],
    max: i32,
}

/// Coefficients of the specification have 8 times the size of orthonormal ones, and quantizers
/// 8 times that of coefficients.
const STEP_SCALE: f32 = 64.0;

/// How many bits the last coefficient takes: its level, and its position by the logarithm of the
/// diagonal, for luma and chroma
const LAST_BITS: [f32; 2] = [1.5, 2.0];
const POSITION_BITS: [[f32; 2]; 2] = [[3.1, 1.25], [1.2, 2.0]];
/// How many bits it takes to say that there are no coefficients
const EMPTY_BITS: f32 = 0.5;

/// Transform types of the specification: that with DCTs, and the last one without identities
const DCT: u8 = 0;
const ADST: u8 = 3;
const LAST_TX_TYPE: u8 = 8;

/// The quantized coefficients of a block
pub struct Levels {
    values: Vec<i32>,
    tx_type: u8,
    secondary: Option<Secondary>,
    /// What says so in the stream, for luma
    luma: Option<LumaTransform>,
}

impl Quantizers {
    pub fn new(header: &FrameHeader) -> Self {
        let quant = &header.quant;
        let q = |delta: i32| quant.quantizer(quant.base_q_idx, delta) as u32;
        let steps = std::array::from_fn(|i| [q(quant.dc_delta[i]), q(quant.ac_delta[i])]);
        let step = steps[0][1] as f32 / STEP_SCALE;
        let bit_depth = if quant.max_q > 255 { 10 } else { 8 };
        let chroma = step * step / (steps[1][1] as f32 / STEP_SCALE).powi(2);
        let weights = [1.0, chroma, chroma];
        Self { steps, weights, lambda: 0.12 * step * step, max: 1 << (7 + bit_depth) }
    }

    /// The distance between AC levels of luma, relative to samples with 8 bits
    pub fn step(&self) -> f32 {
        self.steps[0][1] as f32 / STEP_SCALE / (self.max >> 15) as f32
    }

    fn shift(size: TxSize) -> u32 {
        let (w, h) = size.dims();
        3 + u32::from(w * h > 256) + u32::from(w * h > 1024)
    }

    /// The distance between levels for the DC and the AC coefficients, for orthonormal ones.
    fn orthonormal_steps(&self, plane: usize, size: TxSize) -> [f32; 2] {
        let scale = coefficient_scale(size) * (1u32 << Self::shift(size)) as f32;
        self.steps[plane].map(|step| step as f32 / scale)
    }

    /// Chooses the levels of a residual so that the squared errors and the approximate bits, for
    /// which `lambda` is the exchange rate, cost least. Returns no levels if zeros are best.
    pub fn code(&self, plane: usize, size: TxSize, residual: &[f32]) -> (f32, Option<Levels>) {
        let empty = self.empty_cost(plane, residual);
        let (coefs, lost) = forward(size, (Tx1d::Dct, Tx1d::Dct), residual);
        let (cost, levels) = self.levels(plane, size, &coefs, lost);
        let levels =
            levels.map(|values| Levels { values, tx_type: DCT, secondary: None, luma: None });
        if cost < empty { (cost, levels) } else { (empty, None) }
    }

    /// [`Self::code`] for luma, with the best type of transform. `intra` are the mode and the
    /// angle of a block with intra prediction.
    pub fn code_luma(
        &self,
        size: TxSize,
        intra: Option<(u8, i8)>,
        residual: &[f32],
    ) -> (f32, Option<Levels>) {
        let empty = self.empty_cost(0, residual);
        let mut best: (f32, Option<Levels>) = (empty, None);
        let steps = self.orthonormal_steps(0, size);
        for (tx_type, symbols) in transform_types(size, intra) {
            let kind = TxKind::from_tx_type(tx_type.into(), size, false);
            let Some(TxKind::Lossy { row, col }) = kind.filter(|_| tx_type <= LAST_TX_TYPE) else {
                continue;
            };
            let (coefs, lost) = forward(size, (row, col), residual);
            let type_bits = if tx_type == DCT { 1.0 } else { 4.0 };
            let mut consider =
                |coefs: &[f32], lost: f32, secondary: Option<Secondary>, has: Option<usize>| {
                    let (cost, levels) = self.levels(0, size, coefs, lost);
                    let bits = type_bits + if secondary.is_some() { 4.0 } else { 0.5 };
                    let cost = cost + self.lambda * bits;
                    let Some(values) = levels.filter(|_| cost < best.0) else { return };
                    // Intra blocks with only the first coefficient always have the DCT.
                    let is_simple = tx_type == DCT && secondary.is_none();
                    if is_simple || intra.is_none() || values[1..].iter().any(|&v| v != 0) {
                        let secondary_symbols = has.map(|count| match secondary {
                            Some(secondary) => (secondary.kind, secondary.set, count),
                            None => (0, 0, count),
                        });
                        let luma = Some(LumaTransform { symbols, secondary: secondary_symbols });
                        best = (cost, Some(Levels { values, tx_type, secondary, luma }));
                    }
                };
            let adst = tx_type == ADST;
            let mode = intra.filter(|(mode, _)| *mode != mode::PAETH && (tx_type == DCT || adst));
            let Some((mode, delta)) = mode else {
                consider(&coefs, lost, None, None);
                continue;
            };
            let count = secondary::count(size, adst);
            consider(&coefs, lost, None, Some(count));
            let mode = mode::angle(mode, delta)
                .map_or(mode, |angle| mode::wide_angle(mode, size.dims(), angle).0);
            // The one that seems to keep most with few coefficients. Sets are ordered by how
            // likely they are for the mode.
            let mut found = Vec::new();
            for set in 0..if adst { 4 } else { 2 } {
                for kind in 1..=3 {
                    let secondary = Secondary { kind, set, adst, mode };
                    let (coefs, more) = secondary::forward(size, &secondary, &coefs);
                    let lost = lost + more;
                    let value = |v: &f32| (v * v - 5.0 * self.lambda).max(0.0);
                    let gain: f32 =
                        coefs.iter().filter(|v| v.abs() > 0.6 * steps[1]).map(value).sum();
                    found.push((gain, secondary, coefs, lost));
                }
            }
            let best = found.iter().max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, secondary, coefs, lost)) = best {
                consider(coefs, *lost, Some(*secondary), Some(count));
            }
        }
        best
    }

    /// Chooses the levels of coefficients. Also returns the cost, which includes the squared errors
    /// `lost`.
    fn levels(
        &self,
        plane: usize,
        size: TxSize,
        coefs: &[f32],
        lost: f32,
    ) -> (f32, Option<Vec<i32>>) {
        let steps = self.orthonormal_steps(plane, size);
        let (w, h) = size.coded_dims();
        // Two more columns and rows make sure that there are neighbours.
        let stride = w + 2;
        let mut levels = vec![0i32; stride * (h + 2)];
        let weight = self.weights[plane];
        // Relative to a residual without coefficients
        let mut cost = 0.0f32;
        let mut has_levels = false;
        for diagonal in (0..w + h - 1).rev() {
            for y in (diagonal + 1).saturating_sub(w)..h.min(diagonal + 1) {
                let x = diagonal - y;
                let coef = coefs[y * w + x].abs();
                let step = steps[usize::from(x + y > 0)];
                let scaled = coef / step;
                if !has_levels && scaled < 0.5 {
                    continue;
                }
                let at = y * stride + x;
                let near = 2 * (levels[at + 1] + levels[at + stride])
                    + levels[at + stride + 1]
                    + levels[at + 2]
                    + levels[at + 2 * stride];
                let costs = LevelCosts::new(diagonal, near);
                let price = |level: f32, bits: f32| {
                    let error = (scaled - level) * step;
                    weight * (error * error - coef * coef) + self.lambda * bits
                };
                let floor = scaled.floor();
                let zero = price(0.0, costs.bits(0.0));
                let mut best = if has_levels { (zero, 0.0) } else { (f32::INFINITY, 0.0) };
                for level in [floor, floor + 1.0] {
                    if level > 0.0 && (level <= floor || scaled - floor > 0.3) {
                        let price = price(level, costs.bits(level));
                        if price < best.0 {
                            best = (price, level);
                        }
                    }
                }
                if best.1 == 0.0 {
                    cost += zero;
                    continue;
                }
                // This may be better as the last coefficient, with zeros behind it.
                let position = (diagonal as f32 + 1.0).log2();
                let [first, more] = POSITION_BITS[plane.min(1)];
                let level = LAST_BITS[0] + LAST_BITS[1] * (best.1 - 1.0).min(6.0);
                let alone = price(best.1, first + more * position + level);
                if !has_levels || alone < cost + best.0 {
                    levels.fill(0);
                    cost = alone;
                    has_levels = true;
                } else {
                    cost += best.0;
                }
                levels[at] = best.1 as i32;
            }
        }
        if !has_levels || cost >= 0.0 {
            return (f32::INFINITY, None);
        }
        let mut result = Vec::with_capacity(w * h);
        for (levels, coefs) in levels.chunks(stride).zip(coefs.chunks(w)) {
            let signed = |(&level, &coef): (&i32, &f32)| if coef < 0.0 { -level } else { level };
            result.extend(levels.iter().zip(coefs).map(signed));
        }
        let distortion = weight * (coefs.iter().map(|v| v * v).sum::<f32>() + lost);
        (distortion + cost + self.lambda * EMPTY_BITS, Some(result))
    }

    /// The cost of a block without coefficients.
    fn empty_cost(&self, plane: usize, residual: &[f32]) -> f32 {
        self.weights[plane] * residual.iter().map(|v| v * v).sum::<f32>() + self.lambda * EMPTY_BITS
    }

    /// The dequantization of section 7.14.4.
    fn dequantize(&self, plane: usize, size: TxSize, levels: &[i32]) -> Vec<i32> {
        let shift = Self::shift(size);
        let dequantize = |(pos, level): (usize, &i32)| {
            let step = self.steps[plane][usize::from(pos > 0)];
            let product = level.unsigned_abs().wrapping_mul(step) & 0xff_ffff;
            let value = ((product + 4) >> shift) as i32;
            (if *level < 0 { -value } else { value }).clamp(-self.max, self.max - 1)
        };
        levels.iter().enumerate().map(dequantize).collect()
    }
}

/// About how many bits the levels 0, 1 and 2 take, and each more, measured with streams of this
/// encoder. By the sum of the levels around with twice the weight for the nearest two: 0, 1,
/// 2, 3 to 4, 5 to 8, 9 to 16, 17 to 32 and more. First for the first four diagonals.
const LEVEL_BITS: [[[f32; 4]; 8]; 2] = [
    [
        [0.4, 3.2, 7.0, 2.7],
        [1.0, 2.5, 4.5, 2.3],
        [1.0, 2.45, 4.4, 2.3],
        [1.1, 2.47, 4.1, 1.8],
        [1.65, 2.56, 3.55, 1.15],
        [2.95, 3.1, 3.55, 0.6],
        [3.9, 3.9, 4.1, 0.2],
        [4.4, 4.6, 4.5, 0.3],
    ],
    [
        [0.16, 4.3, 9.0, 2.5],
        [0.65, 2.73, 5.4, 2.5],
        [0.66, 2.7, 5.2, 2.5],
        [0.82, 2.6, 4.8, 2.2],
        [1.43, 2.44, 3.7, 1.4],
        [2.6, 3.08, 3.5, 0.6],
        [3.0, 3.4, 3.6, 0.4],
        [3.5, 4.0, 4.0, 0.3],
    ],
];

struct LevelCosts(&'static [f32; 4]);

impl LevelCosts {
    fn new(diagonal: usize, near: i32) -> Self {
        let class = match near {
            0..=2 => near as usize,
            _ => ((near - 1).ilog2() as usize + 2).min(7),
        };
        Self(&LEVEL_BITS[usize::from(diagonal >= 4)][class])
    }

    fn bits(&self, level: f32) -> f32 {
        let [zero, one, two, more] = *self.0;
        match level {
            0.0 => zero,
            1.0 => one,
            _ => two + more * (level - 2.0).min(4.0) + (level - 5.0).max(1.0).log2() * 1.5,
        }
    }
}

/// What later blocks need to know, for each 8x8 luma samples
#[derive(Clone, Copy, Default)]
struct Coded {
    joint_mode: u8,
    y_smooth: bool,
    uv_smooth: bool,
    /// Of a block with inter prediction
    mv: Option<Mv>,
    /// Where the block starts
    x: usize,
}

/// Codes the superblocks of a tile in order.
pub struct Coder<'a> {
    source: &'a [Plane; 3],
    planes: [Plane; 3],
    bit_depth: u32,
    quant: &'a Quantizers,
    symbols: TileSymbols,
    coded: Vec<Coded>,
    /// For each 4x4 unit of the luma and the chroma planes
    is_coded: [Vec<bool>; 2],
    columns: usize,
    inter: Option<&'a Inter<'a>>,
    mv_precision: u8,
}

fn is_smooth(mode: u8) -> bool {
    matches!(mode, mode::SMOOTH | mode::SMOOTH_V | mode::SMOOTH_H)
}

/// IntraJointMode
fn joint_mode(modes: &Modes) -> u8 {
    const BASIC: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];
    const DIRECTIONAL: [u8; 8] =
        [mode::D45, mode::D67, mode::V, mode::D113, mode::D135, mode::D157, mode::H, mode::D203];
    let find = |list: &[u8]| list.iter().position(|&mode| mode == modes.y_mode);
    match find(&DIRECTIONAL) {
        Some(i) => 5 + 7 * i as u8 + (modes.angle_delta + 3) as u8,
        None => find(&BASIC).expect("a luma mode") as u8,
    }
}

impl<'a> Coder<'a> {
    pub fn new(
        source: &'a [Plane; 3],
        bit_depth: u32,
        quant: &'a Quantizers,
        inter: Option<&'a Inter<'a>>,
        header: &FrameHeader,
    ) -> Self {
        let mv_precision = header.inter.as_ref().map_or(0, |inter| inter.mv_precision);
        let planes = std::array::from_fn(|i| Plane::new(source[i].width, source[i].height));
        let (columns, rows) = (source[0].width / 8, source[0].height / 8);
        let coded = vec![Coded::default(); columns * rows];
        let is_coded = [0, 1].map(|i| vec![false; source[i].width / 4 * (source[i].height / 4)]);
        let symbols = TileSymbols::default();
        Self {
            source,
            planes,
            bit_depth,
            quant,
            symbols,
            coded,
            is_coded,
            columns,
            inter,
            mv_precision,
        }
    }

    pub fn finish(self) -> (TileSymbols, [Plane; 3]) {
        (self.symbols, self.planes)
    }

    pub fn superblock(&mut self, tree: &Tree) {
        match tree {
            Tree::Halves { size, partition, parts } => {
                self.symbols.partition(*size, *partition);
                parts.iter().for_each(|part| self.superblock(part));
            }
            &Tree::Block { at, size, choice } => {
                self.symbols.partition(size, BlockPartition::None);
                let coded = match (choice, self.inter) {
                    (Choice::Inter(mv), Some(inter)) => self.inter_block(inter, at, size, mv),
                    (Choice::Inter(_), None) => unreachable!("motion without a reference"),
                    (Choice::Intra(modes), inter) => {
                        if inter.is_some() {
                            self.symbols.is_inter(false);
                        }
                        self.intra_block(at, size, &modes)
                    }
                };
                self.finish_block(at, size, coded);
            }
        }
    }

    /// The block that covers a luma position, if it lies in the tile.
    fn coded_at(&self, x: Option<usize>, y: Option<usize>) -> Coded {
        match (x, y) {
            (Some(x), Some(y)) => self.coded[y / 8 * self.columns + x / 8],
            _ => Coded::default(),
        }
    }

    fn intra_block(&mut self, (x, y): (usize, usize), size: BlockSize, modes: &Modes) -> Coded {
        let (w, h) = (size.width(), size.height());
        let (left, above) = (x.checked_sub(1), y.checked_sub(1));
        let near = [self.coded_at(left, Some(y + h - 1)), self.coded_at(Some(x + w - 1), above)];
        let joint_mode = joint_mode(modes);
        self.symbols.y_mode(size, joint_mode, near.map(|coded| coded.joint_mode));
        // The chroma mode follows luma in the syntax, but one kind depends on decoded luma.
        let (above, left) = (self.coded_at(Some(x), above), self.coded_at(left, Some(y)));
        let is_coded = |ss: usize| {
            let (coded, columns) = (&self.is_coded[ss], self.source[ss].width / 4);
            move |(x, y): (usize, usize)| coded[y * columns + x]
        };
        let luma = site(&self.source[0], false, (x, y), (w, h), self.bit_depth, is_coded(0));
        let (at, half) = ((x / 2, y / 2), (w / 2, h / 2));
        let chroma = site(&self.source[1], true, at, half, self.bit_depth, is_coded(1));
        let smooth = (above.y_smooth, left.y_smooth);
        let luma_prediction = prediction(&luma, false, modes.y_mode, modes.angle_delta, smooth);
        intra::predict(&mut self.planes[0], &luma, &luma_prediction);
        let levels = self.reconstruct(0, &luma, Some((modes.y_mode, modes.angle_delta)));

        let smooth = (above.uv_smooth, left.uv_smooth);
        let mut choice = modes.chroma;
        if let Chroma::FromLuma(_) = choice {
            let planes = &mut self.planes;
            choice =
                Chroma::FromLuma(best_from_luma(self.source, planes, self.quant, size, &chroma).1);
        }
        match choice {
            Chroma::Mode(mode) => {
                self.symbols.uv_mode(mode, modes.y_mode);
                let delta = if mode == modes.y_mode { modes.angle_delta } else { 0 };
                let prediction = prediction(&chroma, true, mode, delta, smooth);
                for plane in &mut self.planes[1..] {
                    intra::predict(plane, &chroma, &prediction);
                }
            }
            Chroma::FromLuma(cfl) => {
                self.symbols.cfl(size, cfl);
                let [luma, planes @ ..] = &mut self.planes;
                for (i, plane) in planes.iter_mut().enumerate() {
                    predict_from_luma(luma, plane, i + 1, &chroma, cfl);
                }
            }
        }
        self.symbols_of(false, tx_size(&luma), &levels);
        for plane in 1..=2 {
            let levels = self.reconstruct(plane, &chroma, None);
            self.symbols_of(false, tx_size(&chroma), &levels);
        }

        Coded {
            joint_mode,
            y_smooth: is_smooth(modes.y_mode),
            uv_smooth: matches!(choice, Chroma::Mode(mode) if is_smooth(mode)),
            mv: None,
            x,
        }
    }

    /// Keeps what later blocks need to know about this one.
    fn finish_block(&mut self, (x, y): (usize, usize), size: BlockSize, coded: Coded) {
        let (w, h) = (size.width(), size.height());
        for row in self.coded.chunks_mut(self.columns).skip(y / 8).take(h / 8) {
            row[x / 8..][..w / 8].fill(coded);
        }
        for (ss, coded) in self.is_coded.iter_mut().enumerate() {
            let rows = coded.chunks_mut(self.source[ss].width / 4);
            for row in rows.skip((y >> ss) / 4).take((h >> ss) / 4) {
                row[(x >> ss) / 4..][..(w >> ss) / 4].fill(true);
            }
        }
    }

    /// The first two motion vectors of the stack of section 7.12.2, for a sequence with one
    /// reference frame and without the optional candidates.
    fn mv_candidates(&self, (x, y): (usize, usize), size: BlockSize) -> [Mv; 2] {
        // In 4x4 units
        let (row, col) = ((y / 4) as i32, (x / 4) as i32);
        let (w4, h4) = ((size.width() / 4) as i32, (size.height() / 4) as i32);
        let (rows, columns) = (self.source[0].height as i32 / 4, self.source[0].width as i32 / 4);
        let is_border = y.is_multiple_of(SUPERBLOCK);
        let border = i32::from(is_border);
        let at = |row: i32, col: i32| {
            let inside = (0..rows).contains(&row) && (0..columns).contains(&col);
            let (row, col) = (row as usize, col as usize);
            (inside && self.is_coded[0][row * columns as usize + col])
                .then(|| self.coded[row / 2 * self.columns + col / 2])
        };
        let mut found: Vec<Mv> = Vec::with_capacity(2);
        let mut scan = |row_offset: i32, col_offset: i32| {
            let mut col = col + col_offset;
            if row_offset < 0 && is_border {
                col &= !1;
            }
            let mv = at(row + row_offset, col).and_then(|coded| coded.mv);
            if let Some(mv) = mv.filter(|mv| found.len() < 2 && !found.contains(mv)) {
                found.push(mv);
            }
        };
        scan(h4 - 1, -1);
        scan(-1, w4 - 1 - border);
        scan(0, -1);
        if w4 >= 4 || !is_border {
            scan(-1, 0);
        }
        scan(h4, -1);
        scan(-1, w4);
        scan(-1, -1 - border);
        // Another block to the left, behind the one next to this
        for offset in [h4 - 1, 0] {
            if let (Some(far), Some(near)) = (at(row + offset, col - 3), at(row + offset, col - 1))
                && far.x != near.x
            {
                scan(offset, -3);
            }
        }
        if !found.contains(&[0; 2]) {
            found.push([0; 2]);
        }
        let limit = |v: i32, at: i32, size: i32, end: i32| {
            v.clamp(-(at + size) * 32 - 128, (end - at) * 32 + 128)
        };
        let candidate = |i: usize| {
            let [y, x] = found[i.min(found.len() - 1)];
            [limit(y, row, h4, rows), limit(x, col, w4, columns)]
        };
        [candidate(0), candidate(1)]
    }

    fn inter_block(&mut self, inter: &Inter, at: (usize, usize), size: BlockSize, mv: Mv) -> Coded {
        let area = (at, (size.width(), size.height()));
        let candidates = self.mv_candidates(at, size);
        let quant = self.quant;
        let code = |plane: usize, residual: &[f32]| match (plane, tx_of(area.1, plane > 0)) {
            (0, tx) => quant.code_luma(tx, None, residual),
            (_, tx) => quant.code(plane, tx, residual),
        };
        let cost = |mv: Mv| {
            let residuals = inter.residuals(self.source, self.bit_depth, area, mv);
            let cost = |(plane, residual): (usize, &Vec<f32>)| code(plane, residual).0;
            (residuals.iter().enumerate().map(cost).sum::<f32>(), residuals)
        };
        // The vectors of the blocks around take fewer bits.
        let difference = |i: usize| [0, 1].map(|c| mv[c] - candidates[i][c]);
        let bits = |i: usize| motion::NEW_BITS + motion::bits(difference(i));
        let new = if bits(1) < bits(0) { 1 } else { 0 };
        let mut best = (f32::INFINITY, Motion::Near { candidate: 0 }, mv, Default::default());
        if !candidates.contains(&mv) {
            let (cost, residuals) = cost(mv);
            let motion = Motion::New { candidate: new, difference: difference(new) };
            best = (cost + quant.lambda * bits(new), motion, mv, residuals);
        }
        for candidate in 0..if candidates[0] == candidates[1] { 1 } else { 2 } {
            let mv = candidates[candidate];
            let (cost, residuals) = cost(mv);
            let cost = cost + quant.lambda * motion::NEAR_BITS[candidate];
            if cost < best.0 {
                best = (cost, Motion::Near { candidate }, mv, residuals);
            }
        }
        let (_, motion, mv, residuals) = best;

        let levels: [_; 3] = std::array::from_fn(|plane| code(plane, &residuals[plane]).1);
        let skip = levels.iter().all(|levels| levels.is_none());
        self.symbols.is_inter(true);
        self.symbols.skip(skip);
        self.symbols.motion(motion, self.mv_precision);
        for (plane, levels) in levels.iter().enumerate() {
            let ss = usize::from(plane > 0);
            let ((x, y), (w, h)) = area;
            let area @ ((x, y), (w, h)) = ((x >> ss, y >> ss), (w >> ss, h >> ss));
            let target = &mut self.planes[plane];
            inter.with_prediction(plane, self.bit_depth, area, mv, |samples, stride| {
                for row in 0..h {
                    let samples = &samples[row * stride..][..w];
                    target.block_mut(x, y + row)[..w].copy_from_slice(samples);
                }
            });
            if !skip {
                let size = tx_of((size.width(), size.height()), plane > 0);
                self.symbols_of(true, size, levels);
                self.add_residual(plane, (x, y), size, levels);
            }
        }
        Coded { mv: Some(mv), x: at.0, ..Default::default() }
    }

    /// Codes the residual of a block whose prediction is in place. Returns the levels.
    fn reconstruct(
        &mut self,
        plane: usize,
        site: &Site,
        luma_mode: Option<(u8, i8)>,
    ) -> Option<Levels> {
        let size = tx_size(site);
        let residual = residual(&self.source[plane], &self.planes[plane], site);
        let (_, levels) = match luma_mode {
            Some(_) => self.quant.code_luma(size, luma_mode, &residual),
            None => self.quant.code(plane, size, &residual),
        };
        self.add_residual(plane, (site.x, site.y), size, &levels);
        levels
    }

    fn symbols_of(&mut self, is_inter: bool, size: TxSize, levels: &Option<Levels>) {
        match levels {
            Some(levels) => {
                self.symbols.coefs(is_inter, levels.luma, size, &levels.values);
            }
            None => self.symbols.no_coefs(),
        }
    }

    /// Adds the residual to the prediction.
    fn add_residual(
        &mut self,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        levels: &Option<Levels>,
    ) {
        let Some(levels) = levels else { return };
        let mut coefs = self.quant.dequantize(plane, size, &levels.values);
        if let Some(secondary) = &levels.secondary {
            secondary::inverse(size, secondary, self.bit_depth, &mut coefs);
        }
        let kind =
            TxKind::from_tx_type(levels.tx_type.into(), size, false).expect("was used before");
        let target = &mut self.planes[plane];
        let stride = target.stride;
        inverse_add(size, kind, self.bit_depth, &coefs, target.block_mut(x, y), stride);
    }
}
