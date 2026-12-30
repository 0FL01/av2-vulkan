//! Predicts blocks from decoded samples and quantizes the difference to the source.
use crate::analysis::{prediction, residual, site, tx_size, Modes, Tree};
use crate::transform::{coefficient_scale, forward_dct};
use av2_bitstream::{BlockPartition, BlockSize, FrameHeader, TileSymbols};
use av2_dsp::intra::{self, mode, Site};
use av2_dsp::plane::Plane;
use av2_dsp::transform::{inverse_add, Tx1d, TxKind, TxSize};

/// The quantizers of a frame.
pub struct Quantizers {
    /// The distance between levels, for the DC and AC coefficients of each plane, in units of
    /// the specification
    steps: [[u32; 2]; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    max: i32,
}

/// Levels are rounded down if the rest is less than this from the next one.
const ROUNDING: f32 = 0.35;

impl Quantizers {
    pub fn new(header: &FrameHeader) -> Self {
        let quant = &header.quant;
        let q = |delta: i32| quant.quantizer(quant.base_q_idx, delta) as u32;
        let steps = std::array::from_fn(|i| [q(quant.dc_delta[i]), q(quant.ac_delta[i])]);
        // Coefficients of the specification have 8 times the size of orthonormal ones, and
        // steps 8 times that of coefficients.
        let step = steps[0][1] as f32 / 64.0;
        let bit_depth = if quant.max_q > 255 { 10 } else { 8 };
        Self { steps, lambda: 0.12 * step * step, max: 1 << (7 + bit_depth) }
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
            let level = (coef.abs() / step + ROUNDING).floor();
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

    fn quantize(&self, plane: usize, size: TxSize, coefs: &[f32]) -> Vec<i32> {
        let steps = self.orthonormal_steps(plane, size);
        let quantize = |(pos, coef): (usize, &f32)| {
            let level = (coef.abs() / steps[usize::from(pos > 0)] + ROUNDING).floor() as i32;
            if *coef < 0.0 {
                -level
            } else {
                level
            }
        };
        coefs.iter().enumerate().map(quantize).collect()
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
    pub fn new(source: &'a [Plane; 3], bit_depth: u32, quant: &'a Quantizers) -> Self {
        let planes = std::array::from_fn(|i| Plane::new(source[i].width, source[i].height));
        let (columns, rows) = (source[0].width / 8, source[0].height / 8);
        let coded = vec![Coded::default(); columns * rows];
        let is_coded = [0, 1].map(|i| vec![false; source[i].width / 4 * (source[i].height / 4)]);
        let symbols = TileSymbols::default();
        Self { source, planes, bit_depth, quant, symbols, coded, is_coded, columns }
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
            &Tree::Block { at, size, modes } => {
                self.symbols.partition(size, BlockPartition::None);
                self.block(at, size, &modes);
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

    fn block(&mut self, (x, y): (usize, usize), size: BlockSize, modes: &Modes) {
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

        let coded = Coded {
            joint_mode,
            y_smooth: is_smooth(modes.y_mode),
            uv_smooth: is_smooth(modes.uv_mode),
        };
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
        let coefs = forward_dct(size, &residual(&self.source[plane], target, site));
        let levels = self.quant.quantize(plane, size, &coefs);
        self.symbols.coefs(plane > 0, size, &levels);
        if levels.iter().any(|&level| level != 0) {
            let coefs = self.quant.dequantize(plane, size, &levels);
            let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
            let stride = target.stride;
            inverse_add(
                size,
                kind,
                self.bit_depth,
                &coefs,
                target.block_mut(site.x, site.y),
                stride,
            );
        }
    }
}
