//! Predicts blocks from decoded samples and quantizes the difference to the source.
use crate::SUPERBLOCK;
use crate::analysis::{Choice, Inter, Modes, Tree, prediction, residual, site, tx_of, tx_size};
use crate::motion::{self, Mv};
use crate::transform::{coefficient_scale, forward_dct};
use av2_bitstream::{BlockPartition, BlockSize, FrameHeader, Motion, TileSymbols};
use av2_dsp::intra::{self, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};

/// The quantizers of a frame.
pub struct Quantizers {
    /// The distance between levels, for the DC and AC coefficients of each plane, in units of
    /// the specification
    steps: [[u32; 2]; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    max: i32,
    rounding: f32,
}

/// Coefficients of the specification have 8 times the size of orthonormal ones, and quantizers
/// 8 times that of coefficients.
const STEP_SCALE: f32 = 64.0;

/// Levels are rounded up if the rest is at least one minus this. Residuals of inter prediction
/// have more small coefficients that are not worth their bits.
const INTRA_ROUNDING: f32 = 0.35;
const INTER_ROUNDING: f32 = 0.25;

impl Quantizers {
    pub fn new(header: &FrameHeader) -> Self {
        let quant = &header.quant;
        let q = |delta: i32| quant.quantizer(quant.base_q_idx, delta) as u32;
        let steps = std::array::from_fn(|i| [q(quant.dc_delta[i]), q(quant.ac_delta[i])]);
        let step = steps[0][1] as f32 / STEP_SCALE;
        let rounding = if header.inter.is_some() { INTER_ROUNDING } else { INTRA_ROUNDING };
        let bit_depth = if quant.max_q > 255 { 10 } else { 8 };
        Self { steps, lambda: 0.12 * step * step, max: 1 << (7 + bit_depth), rounding }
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

    /// The approximate cost of a residual with these coefficients: the squared errors and the
    /// bits, for which `lambda` is the exchange rate.
    pub fn cost(&self, plane: usize, size: TxSize, residual: &[f32], coefs: &[f32]) -> f32 {
        let steps = self.orthonormal_steps(plane, size);
        // What is left if everything is zero, with the frequencies that are not coded
        let mut distortion: f32 = residual.iter().map(|v| v * v).sum();
        let mut bits = 1.0;
        let w = size.coded_dims().0;
        let mut last = 0;
        for (pos, coef) in coefs.iter().enumerate() {
            let step = steps[usize::from(pos > 0)];
            let level = (coef.abs() / step + self.rounding).floor();
            if level > 0.0 {
                let error = coef.abs() - level * step;
                distortion += error * error - coef * coef;
                bits += 3.0 + 1.6 * level.log2();
                last = last.max(pos / w + pos % w + 1);
            }
        }
        // Zeros before the last coefficient
        let area = (last * last / 2).min(coefs.len());
        distortion.max(0.0) + self.lambda * (bits + 0.3 * area as f32)
    }

    /// [`Self::cost`], or that without coefficients if it is less, and whether it is.
    pub fn coded_cost(&self, plane: usize, size: TxSize, residual: &[f32]) -> (f32, bool) {
        let coded = self.cost(plane, size, residual, &forward_dct(size, residual));
        let empty = residual.iter().map(|v| v * v).sum::<f32>() + self.lambda;
        (coded.min(empty), empty <= coded)
    }

    fn quantize(&self, plane: usize, size: TxSize, coefs: &[f32]) -> Vec<i32> {
        let steps = self.orthonormal_steps(plane, size);
        let quantize = |(pos, coef): (usize, &f32)| {
            let level = (coef.abs() / steps[usize::from(pos > 0)] + self.rounding).floor() as i32;
            if *coef < 0.0 { -level } else { level }
        };
        coefs.iter().enumerate().map(quantize).collect()
    }

    /// The levels of a residual, unless zeros are better.
    fn levels(&self, plane: usize, size: TxSize, residual: &[f32]) -> Option<Vec<i32>> {
        let coefs = forward_dct(size, residual);
        let empty = residual.iter().map(|v| v * v).sum::<f32>() + self.lambda;
        if empty <= self.cost(plane, size, residual, &coefs) {
            return None;
        }
        let levels = self.quantize(plane, size, &coefs);
        levels.iter().any(|&level| level != 0).then_some(levels)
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
        self.symbols.uv_mode(modes.uv_mode, modes.y_mode);

        let (above, left) = (self.coded_at(Some(x), above), self.coded_at(left, Some(y)));
        let is_coded = |ss: usize| {
            let (coded, columns) = (&self.is_coded[ss], self.source[ss].width / 4);
            move |(x, y): (usize, usize)| coded[y * columns + x]
        };
        let luma = site(&self.source[0], false, (x, y), (w, h), self.bit_depth, is_coded(0));
        let (at, half) = ((x / 2, y / 2), (w / 2, h / 2));
        let chroma = site(&self.source[1], true, at, half, self.bit_depth, is_coded(1));
        let smooth = (above.y_smooth, left.y_smooth);
        self.transform_block(0, &luma, (modes.y_mode, modes.angle_delta), smooth);
        let delta = if modes.uv_mode == modes.y_mode { modes.angle_delta } else { 0 };
        let smooth = (above.uv_smooth, left.uv_smooth);
        for plane in 1..=2 {
            self.transform_block(plane, &chroma, (modes.uv_mode, delta), smooth);
        }

        Coded {
            joint_mode,
            y_smooth: is_smooth(modes.y_mode),
            uv_smooth: is_smooth(modes.uv_mode),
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
        let cost = |mv: Mv| {
            let residuals = inter.residuals(self.source, self.bit_depth, area, mv);
            let cost = |(plane, residual): (usize, &Vec<f32>)| {
                quant.coded_cost(plane, tx_of(area.1, plane > 0), residual).0
            };
            (residuals.iter().enumerate().map(cost).sum::<f32>(), residuals)
        };
        // The vectors of the blocks around take fewer bits.
        let difference = |i: usize| [0, 1].map(|c| mv[c] - candidates[i][c]);
        let bits = |i: usize| 1.0 + motion::bits(difference(i));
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
            let cost = cost + quant.lambda * (1.0 + candidate as f32 * 0.5);
            if cost < best.0 {
                best = (cost, Motion::Near { candidate }, mv, residuals);
            }
        }
        let (_, motion, mv, residuals) = best;

        let levels: [_; 3] = std::array::from_fn(|plane| {
            quant.levels(plane, tx_of(area.1, plane > 0), &residuals[plane])
        });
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
                self.coefs(
                    true,
                    plane,
                    (x, y),
                    tx_of((size.width(), size.height()), plane > 0),
                    levels,
                );
            }
        }
        Coded { mv: Some(mv), x: at.0, ..Default::default() }
    }

    fn transform_block(
        &mut self,
        plane: usize,
        site: &Site,
        (mode, delta): (u8, i8),
        smooth: (bool, bool),
    ) {
        let target = &mut self.planes[plane];
        intra::predict(target, site, &prediction(site, plane > 0, mode, delta, smooth));
        let size = tx_size(site);
        let levels = self.quant.levels(plane, size, &residual(&self.source[plane], target, site));
        self.coefs(false, plane, (site.x, site.y), size, &levels);
    }

    /// Codes the levels of a block and adds the residual to the prediction.
    fn coefs(
        &mut self,
        is_inter: bool,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        levels: &Option<Vec<i32>>,
    ) {
        let Some(levels) = levels else { return self.symbols.no_coefs() };
        self.symbols.coefs(is_inter, plane > 0, size, levels);
        let coefs = self.quant.dequantize(plane, size, levels);
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        let target = &mut self.planes[plane];
        let stride = target.stride;
        inverse_add(size, kind, self.bit_depth, &coefs, target.block_mut(x, y), stride);
    }
}
