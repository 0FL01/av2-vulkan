//! The secondary transform process, section 7.15.3, and the cross component
//! transform, section 7.14.6.
use crate::intra::mode;
use crate::math::round2_signed;
use crate::scan::{TxClass, scan};
use crate::tables::secondary::*;
use crate::transform::TxSize;

/// Inv_Most_Probable_Stx_Mapping
const MAPPING: [[u8; 7]; 12] = [
    [6, 1, 0, 5, 4, 3, 2],
    [1, 6, 0, 4, 2, 5, 3],
    [1, 6, 0, 4, 2, 5, 3],
    [2, 6, 0, 5, 1, 4, 3],
    [3, 4, 6, 1, 0, 2, 5],
    [4, 1, 3, 6, 0, 5, 2],
    [4, 1, 3, 6, 0, 5, 2],
    [5, 0, 6, 2, 1, 4, 3],
    [5, 0, 6, 2, 1, 4, 3],
    [6, 1, 0, 5, 4, 3, 2],
    [1, 6, 0, 4, 2, 5, 3],
    [1, 6, 0, 4, 2, 5, 3],
];

/// Inv_Most_Probable_Stx_Mapping_Adst
const MAPPING_ADST: [[u8; 4]; 12] = [
    [3, 1, 0, 2],
    [1, 3, 0, 2],
    [1, 3, 0, 2],
    [1, 3, 0, 2],
    [0, 2, 3, 1],
    [2, 1, 0, 3],
    [2, 1, 0, 3],
    [1, 0, 3, 2],
    [1, 0, 3, 2],
    [3, 1, 0, 2],
    [1, 3, 0, 2],
    [1, 3, 0, 2],
];

const SCAN_4X4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

#[rustfmt::skip]
const SCAN_8X8: [u8; 64] = [
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Which secondary transform a block uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Secondary {
    /// sec_tx_type, 1 to 3.
    pub kind: u8,
    /// most_probable_stx_set
    pub set: u8,
    /// PlaneTxType is ADST_ADST and not DCT_DCT.
    pub adst: bool,
    /// YMode after the wide angle mapping.
    pub mode: u8,
}

impl Secondary {
    /// For inter blocks, which always use the first kernel.
    pub fn inter(kind: u8) -> Self {
        Self { kind, set: 2, adst: false, mode: mode::DC }
    }
}

/// How many coefficients the secondary transform of a block has.
pub fn count(size: TxSize, adst: bool) -> usize {
    match size.coded_dims() {
        (..8, _) | (_, ..8) => 8,
        (8, 8) => 20,
        _ if adst => 20,
        _ => 32,
    }
}

/// The counterpart of [`inverse`] for an encoder, without rounding: the coefficients, and the sum
/// of the squares of what is lost, because the secondary transform does not cover everything.
pub fn forward(size: TxSize, secondary: &Secondary, coefs: &[f32]) -> (Vec<f32>, f32) {
    let (w, h) = size.coded_dims();
    let kernel = Kernel::new(size, secondary);
    let count = count(size, secondary.adst);
    let mut rest = kernel.gather(w, coefs);
    let outside = energy(coefs) - energy(&rest);
    let found = kernel.forward(count, &mut rest);
    let mut result = vec![0.0; w * h];
    for (&pos, value) in scan(w.ilog2(), h.ilog2(), TxClass::TwoD).iter().zip(&found[..count]) {
        result[usize::from(pos)] = *value;
    }
    (result, outside.max(0.0) + energy(&rest))
}

/// The coefficients of [`forward`] in the order of the kernel, and then zeros.
pub fn coefficients(size: TxSize, secondary: &Secondary, coefs: &[f32]) -> [f32; 32] {
    let kernel = Kernel::new(size, secondary);
    let mut rest = kernel.gather(size.coded_dims().0, coefs);
    kernel.forward(count(size, secondary.adst), &mut rest)
}

fn energy(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum()
}

struct Kernel {
    large: bool,
    index: usize,
    kind: usize,
    transpose: bool,
}

impl Kernel {
    fn new(size: TxSize, secondary: &Secondary) -> Self {
        let (w, h) = size.coded_dims();
        let large = w >= 8 && h >= 8;
        let (mode, set) = (usize::from(secondary.mode), usize::from(secondary.set));
        debug_assert!(secondary.kind > 0 && mode < MAPPING.len());
        let mut index =
            if secondary.adst && large { MAPPING_ADST[mode][set] } else { MAPPING[mode][set] };
        if secondary.adst {
            index += 7;
        }
        let transpose = matches!(secondary.mode, mode::H | mode::D157 | mode::D67 | mode::SMOOTH_H);
        Self { large, index: index.into(), kind: usize::from(secondary.kind) - 1, transpose }
    }

    /// How many coefficients of the primary transform there are
    fn outputs(&self) -> usize {
        if self.large { 48 } else { 16 }
    }

    /// The coefficients of the primary transform that the secondary one covers, and then zeros
    fn gather(&self, width: usize, coefs: &[f32]) -> [f32; 48] {
        let mut values = [0.0; 48];
        for (i, value) in values[..self.outputs()].iter_mut().enumerate() {
            let (row, col) = self.position(i);
            *value = coefs[row * width + col];
        }
        values
    }

    /// The first `count` coefficients of the secondary transform. Subtracts from `rest` what they
    /// stand for.
    fn forward(&self, count: usize, rest: &mut [f32; 48]) -> [f32; 32] {
        // The weights are rounded, so the second time finds what the first one missed.
        let mut found = [0.0; 32];
        for _ in 0..2 {
            let sums = self.apply(count, rest);
            for (j, sum) in sums[..count].iter().enumerate() {
                found[j] += sum;
                for (value, &weight) in rest.iter_mut().zip(self.weights(j)) {
                    *value -= sum * f32::from(weight) / 128.0;
                }
            }
        }
        found
    }

    /// The products of values with the first `count` rows of weights
    fn apply(&self, count: usize, values: &[f32; 48]) -> [f32; 32] {
        const LANES: usize = 8;
        let mut result = [0.0; 32];
        for (j, result) in result[..count].iter_mut().enumerate() {
            let mut sums = [0.0f32; LANES];
            let weights = self.weights(j).as_chunks::<LANES>().0;
            for (values, weights) in values.as_chunks::<LANES>().0.iter().zip(weights) {
                for i in 0..LANES {
                    sums[i] += values[i] * f32::from(weights[i]);
                }
            }
            *result = sums.iter().sum::<f32>() / 128.0;
        }
        result
    }

    /// The weights of a coefficient of the secondary transform
    fn weights(&self, j: usize) -> &'static [i8] {
        if self.large {
            &IST_8X8_KERNEL[self.index][self.kind][j]
        } else {
            &IST_4X4_KERNEL[self.index][self.kind][j]
        }
    }

    /// Row and column of a coefficient of the primary transform
    fn position(&self, i: usize) -> (usize, usize) {
        let (row, col) = if self.large {
            let pos = SCAN_8X8[usize::from(STX_SCAN_MAP[self.index][self.kind][i])];
            (usize::from(pos >> 3), usize::from(pos & 7))
        } else {
            (usize::from(SCAN_4X4[i] >> 2), usize::from(SCAN_4X4[i] & 3))
        };
        if self.transpose { (col, row) } else { (row, col) }
    }
}

/// Applies the secondary transform to coefficients in coded_dims().
pub fn inverse(size: TxSize, secondary: &Secondary, bit_depth: u32, coefs: &mut [i32]) {
    let (w, h) = size.coded_dims();
    let (count, kernel) = (count(size, secondary.adst), Kernel::new(size, secondary));

    let mut input = [0; 32];
    let positions = scan(w.ilog2(), h.ilog2(), TxClass::TwoD);
    for (value, &pos) in input.iter_mut().zip(positions).take(count) {
        *value = std::mem::take(&mut coefs[usize::from(pos)]);
    }
    let limit = 1i64 << (bit_depth + 7);
    for i in 0..kernel.outputs() {
        let sum = (0..count).map(|j| i64::from(input[j]) * i64::from(kernel.weights(j)[i])).sum();
        let value = round2_signed(sum, 7).clamp(-limit, limit - 1) as i32;
        let (row, col) = kernel.position(i);
        coefs[row * w + col] = value;
    }
}

/// Coefficients of U (`plane` 1) or V (2) after undoing the rotation `cctx_type`.
pub fn inverse_cctx(
    cctx_type: u8,
    plane: usize,
    u: Option<&[i32]>,
    v: Option<&[i32]>,
    bit_depth: u32,
    out: &mut [i32],
) {
    /// Cctx_Mtx: cosine and sine.
    const MATRIX: [[i64; 2]; 6] =
        [[181, 181], [222, 128], [128, 222], [181, -181], [222, -128], [128, -222]];
    debug_assert!((1..=6).contains(&cctx_type));
    let [cos, sin] = MATRIX[usize::from(cctx_type) - 1];
    let (from_u, from_v) = if plane == 1 { (cos, -sin) } else { (sin, cos) };
    let limit = 1i64 << (bit_depth + 7);
    let at =
        |coefs: Option<&[i32]>, i: usize| coefs.and_then(|c| c.get(i)).map_or(0, |&c| i64::from(c));
    for (i, value) in out.iter_mut().enumerate() {
        let sum = at(u, i) * from_u + at(v, i) * from_v;
        *value = round2_signed(sum, 8).clamp(-limit, limit - 1) as i32;
    }
}
