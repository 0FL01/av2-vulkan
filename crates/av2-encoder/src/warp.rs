//! Fits affine models to blocks: zoom, rotation and translation.
use crate::analysis::Inter;
use crate::motion::{self, Mv, Vectors};
use crate::transform::satd;
use av2_bitstream::{BlockSize, WarpParams, warp_with};
use av2_dsp::plane::Plane;

/// The differences of the parameters are at most this many units.
const MAX_DELTA: f32 = 14.0;

/// How many units of the differences are 1
const UNITS: f32 = 64.0;

const ONE: f32 = 65536.0;

/// How often the model is improved
const ROUNDS: usize = 3;

/// A block of the luma plane
pub struct Target<'a> {
    pub inter: &'a Inter<'a>,
    pub source: &'a Plane,
    pub bit_depth: u32,
    pub at: (usize, usize),
    pub size: BlockSize,
    pub reference: usize,
    /// How many transformed differences a bit is worth
    pub lambda: f32,
}

/// A way to code a model
pub struct Fitted {
    /// What is added to the zoom and the rotation of the first candidate
    pub delta: [i32; 2],
    /// Which candidate vector is used, what is added to it, and the result
    pub candidate: usize,
    pub difference: Mv,
    pub vectors: Vectors,
    pub bits: f32,
}

/// About how many bits the differences of the parameters take
fn delta_bits(delta: [i32; 2]) -> f32 {
    let bits = |v: i32| if v == 0 { 1.0 } else { 2.5 + 1.5 * (v.abs() as f32).log2() };
    1.0 + delta.into_iter().map(bits).sum::<f32>()
}

impl Target<'_> {
    /// Finds a model that predicts the block better than its movement by `mv`. `base` is the first
    /// candidate for the model, and `near` are those for the vector.
    pub fn fit(&self, base: &WarpParams, near: &[[Mv; 2]], mv: Mv) -> Option<Fitted> {
        let (w, h) = (self.size.width(), self.size.height());
        let base_of = [(base[2] as f32 - ONE) / ONE, base[3] as f32 / ONE];
        let center = [(w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0];
        let mut model = [0.0, 0.0];
        let mut moved = mv.map(|v| v as f32 / 8.0);
        let mut best: Option<(f32, Fitted)> = None;
        for round in 0..=ROUNDS {
            let delta = [0, 1].map(|i| {
                ((model[i] - base_of[i]) * UNITS).round().clamp(-MAX_DELTA, MAX_DELTA) as i32
            });
            let (candidate, difference, bits) = nearest(near, moved)?;
            let mv = [0, 1].map(|c| near[candidate][0][c] + difference[c]);
            let params = warp_with(base, Some(delta), self.at, self.size, mv);
            let refs = [self.reference as i8, -1];
            let vectors = Vectors { refs, mvs: [mv, [0; 2]], warp: Some(params) };
            let predicted = self.inter.prediction(0, self.bit_depth, (self.at, (w, h)), &vectors);
            let mut residual = Vec::with_capacity(w * h);
            for (y, row) in predicted.chunks(w).enumerate() {
                let source = &self.source.row(self.at.1 + y)[self.at.0..][..w];
                residual.extend(source.iter().zip(row).map(|(&a, &b)| f32::from(a) - f32::from(b)));
            }
            let bits = bits + delta_bits(delta);
            let cost = satd(&residual, w) + self.lambda * bits;
            let is_better = best.as_ref().is_none_or(|(known, _)| cost < *known);
            if is_better {
                best = Some((cost, Fitted { delta, candidate, difference, vectors, bits }));
            } else if round > 1 {
                break;
            }
            if round == ROUNDS {
                break;
            }
            // Go on from what can be coded.
            model = [0, 1].map(|i| base_of[i] + delta[i] as f32 / UNITS);
            moved = mv.map(|v| v as f32 / 8.0);
            let [zoom, rotation, x, y] = improvement(&predicted, &residual, w, center)?;
            model = [model[0] + zoom, model[1] + rotation];
            moved = [moved[0] + y, moved[1] + x];
        }
        best.map(|(_, fitted)| fitted)
    }
}

/// The candidate from which a vector in samples takes the fewest bits, with the difference
fn nearest(near: &[[Mv; 2]], moved: [f32; 2]) -> Option<(usize, Mv, f32)> {
    let step = motion::STEP as f32;
    let ways = near.iter().enumerate().map(|(i, [near, _])| {
        let difference = [0, 1]
            .map(|c| ((moved[c] * 8.0 - near[c] as f32) / step).round() as i32 * motion::STEP);
        (i, difference, motion::NEAR_BITS[i] + motion::bits(difference))
    });
    ways.min_by(|a, b| a.2.total_cmp(&b.2))
}

/// The change of zoom, rotation and translation (x and y) that would remove most of the
/// residual, if the samples were a plane around each position
fn improvement(
    predicted: &[u16],
    residual: &[f32],
    w: usize,
    center: [f32; 2],
) -> Option<[f32; 4]> {
    let h = predicted.len() / w;
    let mut matrix = [[0.0f32; 5]; 4];
    let value = |x: usize, y: usize| f32::from(predicted[y * w + x]);
    for y in 0..h {
        let (up, down) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let (left, right) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gx = (value(right, y) - value(left, y)) / (right - left) as f32;
            let gy = (value(x, down) - value(x, up)) / (down - up) as f32;
            let (dx, dy) = (x as f32 - center[0], y as f32 - center[1]);
            let terms = [gx * dx + gy * dy, gx * dy - gy * dx, gx, gy];
            let difference = residual[y * w + x];
            for (row, a) in matrix.iter_mut().zip(terms) {
                for (sum, b) in row.iter_mut().zip(terms) {
                    *sum += a * b;
                }
                row[4] += a * difference;
            }
        }
    }
    // A little of the diagonal keeps flat blocks from large changes.
    let area = (w * h) as f32;
    let radius = (center[0] * center[0] + center[1] * center[1]) / 3.0 + 1.0;
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = row[i] * 1.001 + area * if i < 2 { radius } else { 1.0 };
    }
    for i in 0..4 {
        let pivot = matrix[i];
        if pivot[i] <= 0.0 {
            return None;
        }
        for (j, row) in matrix.iter_mut().enumerate() {
            if j != i {
                let factor = row[i] / pivot[i];
                row.iter_mut().zip(pivot).for_each(|(v, p)| *v -= factor * p);
            }
        }
    }
    let result = [0, 1, 2, 3].map(|i| matrix[i][4] / matrix[i][i]);
    result.iter().all(|v| v.is_finite()).then_some(result)
}
