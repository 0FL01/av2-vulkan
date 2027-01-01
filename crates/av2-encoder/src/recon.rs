//! Quantizes the difference between a prediction and the source.
use crate::transform::{Residual, coefficient_scale, energy};
use av2_bitstream::{FrameHeader, LumaTransform, transform_types};
use av2_dsp::intra::mode;
use av2_dsp::plane::Plane;
use av2_dsp::secondary::{self, Secondary};
use av2_dsp::transform::{Tx1d, TxKind, TxSize, inverse_add};
use av2_gpu::PlanNumbers;
use std::sync::OnceLock;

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

/// The squared error that one bit is worth, for a quantizer step of one.
pub const LAMBDA: f32 = 0.085;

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
#[derive(Clone, Debug)]
pub struct Levels {
    pub values: Vec<i32>,
    tx_type: u8,
    secondary: Option<Secondary>,
    /// What says so in the stream, for luma
    pub luma: Option<LumaTransform>,
}

impl Quantizers {
    pub fn new(header: &FrameHeader, q_index: i32, lambda: f32) -> Self {
        let quant = &header.quant;
        let q = |delta: i32| quant.quantizer(q_index, delta) as u32;
        let steps = std::array::from_fn(|i| [q(quant.dc_delta[i]), q(quant.ac_delta[i])]);
        let step = steps[0][1] as f32 / STEP_SCALE;
        let bit_depth = if quant.max_q > 255 { 10 } else { 8 };
        let chroma = step * step / (steps[1][1] as f32 / STEP_SCALE).powi(2);
        let weights = [1.0, chroma, chroma];
        Self { steps, weights, lambda: lambda * step * step, max: 1 << (7 + bit_depth) }
    }

    /// The distance between levels of the AC coefficients of luma
    pub fn step(&self) -> f32 {
        self.steps[0][1] as f32 / STEP_SCALE
    }

    /// What the device needs to estimate costs. The references are missing.
    pub fn numbers(&self) -> PlanNumbers {
        let steps = std::array::from_fn(|w| {
            std::array::from_fn(|h| {
                let size = TxSize::all().find(|size| size.dims() == (4 << w, 4 << h));
                [0, 1, 2].map(|plane| size.map_or([1.0; 2], |s| self.orthonormal_steps(plane, s)))
            })
        });
        PlanNumbers {
            steps,
            weights: self.weights,
            lambda: self.lambda,
            lambda_root: self.lambda.sqrt(),
            single_bits: [0.0; 8],
            tip_bits: 0.0,
            pair_bits: [[0.0; 8]; 8],
            past: [0.0; 8],
            intra_bits: 0.0,
            intra_most: 0.0,
            divided_bits: 0.0,
            still_bits: 0.0,
            closest: [0; 2],
        }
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
        // One coefficient takes this many bits.
        let least = POSITION_BITS[plane.min(1)][0] + LAST_BITS[0] + EMPTY_BITS;
        if empty < least * self.lambda {
            return (empty, None);
        }
        let mut residual = Residual::new(size, residual);
        let coefs = residual.forward((Tx1d::Dct, Tx1d::Dct));
        let (cost, levels) = self.levels(plane, size, &coefs, residual.lost, empty);
        let levels =
            levels.map(|values| Levels { values, tx_type: DCT, secondary: None, luma: None });
        if cost < empty { (cost, levels) } else { (empty, None) }
    }

    /// [`Self::code`] for luma, with the best type of transform. `intra` are the mode and the
    /// angle of a block with intra prediction. If it `is_quick`, this only tries the DCT. From `limit`
    /// on, the cost does not matter, and may be anything above it.
    pub fn code_luma(
        &self,
        size: TxSize,
        intra: Option<(u8, i8)>,
        residual: &[f32],
        is_quick: bool,
        limit: f32,
    ) -> (f32, Option<Levels>) {
        let empty = self.empty_cost(0, residual);
        let mut best: (f32, Option<Levels>) = (empty.min(limit), None);
        // Coefficients would take more bits than this.
        // With rounding, `limit` itself might seem to be less.
        let without = if empty < limit { empty } else { f32::INFINITY };
        if empty < 6.0 * self.lambda {
            return (without, None);
        }
        let steps = self.orthonormal_steps(0, size);
        let mut residual = Residual::new(size, residual);
        let lost = residual.lost;
        // What is worth a try, with about what it costs
        let mut trials: Vec<(f32, Trial)> = Vec::with_capacity(16);
        // The types of a mode are ordered by how likely they are for it.
        let others = match intra {
            _ if is_quick => 0,
            Some(_) => MOST_INTRA_TYPES,
            None => usize::MAX,
        };
        let mut tried = 0;
        for (tx_type, symbols) in transform_types(size, intra) {
            if tx_type != DCT {
                tried += 1;
                if tried > others {
                    continue;
                }
            }
            let kind = TxKind::from_tx_type(tx_type.into(), size, false);
            let Some(TxKind::Lossy { row, col }) = kind.filter(|_| tx_type <= LAST_TX_TYPE) else {
                continue;
            };
            let coefs = residual.forward((row, col));
            let type_bits = if tx_type == DCT { 1.0 } else { 4.0 };
            let mut add = |coefs: Vec<f32>,
                           lost: f32,
                           secondary: Option<Secondary>,
                           has: Option<usize>| {
                let bits = type_bits + if secondary.is_some() { 4.0 } else { 0.5 };
                let bits = self.lambda * bits;
                let cost = self.about(&coefs, steps[1]) + lost + bits;
                trials.push((cost, Trial { tx_type, symbols, coefs, lost, secondary, has, bits }));
            };
            let adst = tx_type == ADST;
            let mode = intra.filter(|(mode, _)| *mode != mode::PAETH && (tx_type == DCT || adst));
            let Some((mode, delta)) = mode else {
                add(coefs, lost, None, None);
                continue;
            };
            let count = secondary::count(size, adst);
            let mode = mode::angle(mode, delta)
                .map_or(mode, |angle| mode::wide_angle(mode, size.dims(), angle).0);
            // The one that seems to keep most with few coefficients. Sets are ordered by how
            // likely they are for the mode.
            let mut found = Vec::new();
            for set in 0..if adst { 2 } else { 1 } {
                for kind in 1..=3 {
                    let secondary = Secondary { kind, set, adst, mode };
                    let coefs = secondary::coefficients(size, &secondary, &coefs);
                    let value = |v: &f32| (v * v - 5.0 * self.lambda).max(0.0);
                    let gain: f32 =
                        coefs.iter().filter(|v| v.abs() > 0.6 * steps[1]).map(value).sum();
                    found.push((gain, secondary));
                }
            }
            let best = found.iter().max_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, secondary)) = best {
                let (coefs, more) = secondary::forward(size, secondary, &coefs);
                add(coefs, lost + more, Some(*secondary), Some(count));
            }
            add(coefs, lost, None, Some(count));
        }
        trials.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, trial) in trials.into_iter().take(MOST_TRIALS) {
            let Trial { tx_type, symbols, coefs, lost, secondary, has, bits } = trial;
            let (cost, levels) = self.levels(0, size, &coefs, lost, best.0 - bits);
            let cost = cost + bits;
            let Some(values) = levels.filter(|_| cost < best.0) else { continue };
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
        }
        if best.1.is_some() { best } else { (without, None) }
    }

    /// About what coefficients of luma cost, to compare some: each either its square or the bits of a
    /// level, whose number grows with it.
    fn about(&self, coefs: &[f32], step: f32) -> f32 {
        let (scale, mut sums) = (1.0 / step, [0.0f32; 8]);
        for coefs in coefs.as_chunks::<8>().0 {
            for (sum, v) in sums.iter_mut().zip(coefs) {
                let more = (v.abs() * scale - 1.0).max(0.0);
                *sum += (v * v).min(self.lambda * (ABOUT_BITS[0] + ABOUT_BITS[1] * more));
            }
        }
        sums.iter().sum()
    }

    /// Chooses the levels of coefficients. Also returns the cost, which includes the squared errors
    /// `lost`. There are none if the cost is above `limit`.
    fn levels(
        &self,
        plane: usize,
        size: TxSize,
        coefs: &[f32],
        lost: f32,
        limit: f32,
    ) -> (f32, Option<Vec<i32>>) {
        let steps = self.orthonormal_steps(plane, size);
        let weight = self.weights[plane];
        let (w, h) = size.coded_dims();
        // Without coefficients, and how much those of each diagonal and the ones before it can save:
        // each costs at least its square or the bits of a level.
        let distortion = weight * (energy(coefs) + lost);
        let without = distortion + self.lambda * EMPTY_BITS;
        let most = LEAST_LEVEL_BITS * self.lambda;
        let mut savings = [0.0f32; 64];
        for (y, row) in coefs.chunks_exact(w).enumerate() {
            for (saving, v) in savings[y..][..w].iter_mut().zip(row) {
                *saving += (weight * v * v - most).max(0.0);
            }
        }
        let mut sum = 0.0;
        for saving in &mut savings {
            sum += *saving;
            *saving = sum;
        }
        let without_error = without - 1e-4 * distortion;
        if without_error - sum >= limit {
            return (f32::INFINITY, None);
        }
        // The last diagonal with a level
        let mut last = (coefs[0].abs() >= 0.5 * steps[0]).then_some(0);
        for (y, row) in coefs.chunks_exact(w).enumerate() {
            for (part, coefs) in row.as_chunks::<4>().0.iter().enumerate().rev() {
                let is_level = [0, 1, 2, 3].map(|i| coefs[i].abs() >= 0.5 * steps[1]);
                if is_level != [false; 4] {
                    let x = 4 * part + is_level.iter().rposition(|&v| v).unwrap_or(0);
                    if x + y > 0 {
                        last = last.max(Some(x + y));
                    }
                    break;
                }
            }
        }
        let Some(last) = last else { return (f32::INFINITY, None) };
        // Two more columns and rows make sure that there are neighbours.
        let stride = w + 2;
        // Most blocks are small, and zeros take time.
        let (mut small, mut large);
        let (levels, places): (&mut [i32], &mut [u16]) = if w.max(h) <= 16 {
            small = ([0; 18 * 18], [0; 16 * 16]);
            (&mut small.0, &mut small.1)
        } else {
            large = ([0; 34 * 34], [0; 32 * 32]);
            (&mut large.0, &mut large.1)
        };
        // Where there are levels: the first of these places
        let mut count = 0;
        let logarithms = logarithms();
        let [first, more] = POSITION_BITS[plane.min(1)];
        // Relative to a residual without coefficients
        let mut cost = 0.0f32;
        for diagonal in (0..=last).rev() {
            // The next one may be the last coefficient, and then the ones so far cost nothing.
            if without_error + cost.min(0.0) - savings[diagonal] >= limit {
                return (f32::INFINITY, None);
            }
            let step = steps[usize::from(diagonal > 0)];
            let classes = &LEVEL_BITS[usize::from(diagonal >= 4)];
            for y in (diagonal + 1).saturating_sub(w)..h.min(diagonal + 1) {
                let x = diagonal - y;
                let coef = coefs[y * w + x].abs();
                let is_small = coef < 0.5 * step;
                if count == 0 && is_small {
                    continue;
                }
                let at = y * stride + x;
                let near = &levels[at..at + 2 * stride + 1];
                let near =
                    2 * (near[1] + near[stride]) + near[stride + 1] + near[2] + near[2 * stride];
                let bits = &classes[usize::from(CLASSES[near.min(33) as usize])];
                // One is farther away, and takes more bits.
                if is_small {
                    cost += self.lambda * bits[0];
                    continue;
                }
                let scaled = coef / step;
                let price = |level: f32, bits: f32| {
                    let error = (scaled - level) * step;
                    weight * (error * error - coef * coef) + self.lambda * bits
                };
                let floor = scaled.floor();
                let zero = price(0.0, bits[0]);
                let mut best = if count > 0 { (zero, 0.0) } else { (f32::INFINITY, 0.0) };
                for level in [floor, floor + 1.0] {
                    if level > 0.0 && (level <= floor || scaled - floor > 0.3) {
                        let price = price(level, level_bits(bits, level, logarithms));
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
                let position = logarithms[diagonal + 1];
                let level = LAST_BITS[0] + LAST_BITS[1] * (best.1 - 1.0).min(6.0);
                let alone = price(best.1, first + more * position + level);
                if count == 0 || alone < cost + best.0 {
                    places[..count].iter().for_each(|&at| levels[usize::from(at)] = 0);
                    count = 0;
                    cost = alone;
                } else {
                    cost += best.0;
                }
                levels[at] = best.1 as i32;
                places[count] = at as u16;
                count += 1;
            }
        }
        if count == 0 || cost >= 0.0 {
            return (f32::INFINITY, None);
        }
        let mut result = Vec::with_capacity(w * h);
        for (levels, coefs) in levels.chunks(stride).zip(coefs.chunks(w)) {
            let signed = |(&level, &coef): (&i32, &f32)| if coef < 0.0 { -level } else { level };
            result.extend(levels.iter().zip(coefs).map(signed));
        }
        (distortion + cost + self.lambda * EMPTY_BITS, Some(result))
    }

    /// Adds the residual to the prediction.
    pub fn add_residual(
        &self,
        target: &mut Plane,
        plane: usize,
        (x, y): (usize, usize),
        size: TxSize,
        levels: &Option<Levels>,
    ) {
        let Some(levels) = levels else { return };
        let bit_depth = if self.max > 1 << 15 { 10 } else { 8 };
        let mut coefs = self.dequantize(plane, size, &levels.values);
        if let Some(secondary) = &levels.secondary {
            secondary::inverse(size, secondary, bit_depth, &mut coefs);
        }
        let kind =
            TxKind::from_tx_type(levels.tx_type.into(), size, false).expect("was used before");
        let stride = target.stride;
        inverse_add(size, kind, bit_depth, &coefs, target.block_mut(x, y), stride);
    }

    /// The cost of a frame by the squared errors of each plane.
    pub fn frame_cost(&self, errors: [u64; 3], bytes: usize) -> f32 {
        let errors = errors.iter().zip(self.weights).map(|(&error, weight)| error as f32 * weight);
        errors.sum::<f32>() + self.lambda * 8.0 * bytes as f32
    }

    /// The cost of a block without coefficients.
    fn empty_cost(&self, plane: usize, residual: &[f32]) -> f32 {
        self.weights[plane] * energy(residual) + self.lambda * EMPTY_BITS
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

/// How many types of transforms get levels, of those that seem best
const MOST_TRIALS: usize = 2;

/// How many types of transforms besides the DCT are tried for a block with intra prediction. Nearly
/// all blocks choose one of them, as the types of each mode are ordered by how likely they are.
const MOST_INTRA_TYPES: usize = 3;

/// About how many bits a level of 1 takes, and each more, for [`Quantizers::about`]
const ABOUT_BITS: [f32; 2] = [4.0, 1.5];

/// A transform of a block of luma
struct Trial {
    tx_type: u8,
    symbols: [Option<u8>; 2],
    coefs: Vec<f32>,
    /// The squared errors that it leaves without quantization
    lost: f32,
    secondary: Option<Secondary>,
    /// How many coefficients a secondary transform keeps, if there can be one
    has: Option<usize>,
    /// The cost of the bits that say so
    bits: f32,
}

/// The fewest bits of a level other than 0 in [`LEVEL_BITS`]
const LEAST_LEVEL_BITS: f32 = 2.44;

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

/// The second index of [`LEVEL_BITS`] by the sum of the levels near a coefficient. More than the
/// last one count like that.
const CLASSES: [u8; 34] = {
    let mut classes = [
        0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];
    let mut near = 3;
    while near < classes.len() {
        classes[near] = (near - 1).ilog2() as u8 + 2;
        near += 1;
    }
    classes
};

/// Logarithms to base 2 of the first numbers, and that of 1 for 0
fn logarithms() -> &'static [f32; 128] {
    static LOGARITHMS: OnceLock<[f32; 128]> = OnceLock::new();
    LOGARITHMS.get_or_init(|| std::array::from_fn(|i| (i as f32).max(1.0).log2()))
}

/// The bits of a level other than 0. `bits` are from [`LEVEL_BITS`].
fn level_bits([_, one, two, more]: &[f32; 4], level: f32, logarithms: &[f32; 128]) -> f32 {
    if level == 1.0 {
        return *one;
    }
    let far = (level - 5.0).max(1.0);
    let far = logarithms.get(far as usize).copied().unwrap_or_else(|| far.log2());
    two + more * (level - 2.0).min(4.0) + far * 1.5
}
