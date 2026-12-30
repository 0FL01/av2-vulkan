//! Forward transforms. Their coefficients have the scale of an orthonormal transform, so that
//! sums of squares are the same as for the samples.
use av2_dsp::transform::{Tx1d, TxSize};
use std::sync::OnceLock;

/// The DCT of the decoder as an orthonormal matrix, one row for each frequency.
fn dct(n: usize) -> &'static [f32] {
    static MATRICES: [OnceLock<Vec<f32>>; 4] = [const { OnceLock::new() }; 4];
    MATRICES[n.ilog2() as usize - 2].get_or_init(|| {
        let kernel = Tx1d::Dct.kernel(n).expect("4 to 32");
        let scale = 1.0 / (64.0 * (n as f32).sqrt());
        kernel.iter().map(|&v| f32::from(v) * scale).collect()
    })
}

/// How much larger the coefficients of the decoder are than orthonormal ones.
pub fn coefficient_scale(size: TxSize) -> f32 {
    let ((w, h), (row_shift, col_shift)) = (size.coded_dims(), size.shifts());
    let gain = 64.0 * 64.0 * ((w * h) as f32).sqrt() / ((1u32 << (row_shift + col_shift)) as f32);
    let (w_log2, h_log2) = size.log2_dims();
    let gain = if (w_log2 + h_log2) % 2 == 1 { gain * 2896.0 / 4096.0 } else { gain };
    // The decoder repeats the samples of large blocks.
    let (full_w, full_h) = size.dims();
    1.0 / (gain * ((full_w * full_h / (w * h)) as f32).sqrt())
}

/// Transforms a residual of `size.dims()`. The result has `size.coded_dims()`.
pub fn forward_dct(size: TxSize, residual: &[f32]) -> Vec<f32> {
    let ((full_w, full_h), (w, h)) = (size.dims(), size.coded_dims());
    debug_assert_eq!(residual.len(), full_w * full_h);
    let (step_x, step_y) = (full_w / w, full_h / h);
    let mut input = vec![0.0; w * h];
    let scale = 1.0 / ((step_x * step_y) as f32).sqrt();
    for (y, row) in residual.chunks_exact(full_w).enumerate() {
        for (x, value) in row.iter().enumerate() {
            input[y / step_y * w + x / step_x] += value * scale;
        }
    }
    let mut rows = vec![0.0; w * h];
    let matrix = dct(w);
    for (row, out) in input.chunks_exact(w).zip(rows.chunks_exact_mut(w)) {
        for (out, basis) in out.iter_mut().zip(matrix.chunks_exact(w)) {
            *out = row.iter().zip(basis).map(|(a, b)| a * b).sum();
        }
    }
    let mut result = vec![0.0; w * h];
    for (out, basis) in result.chunks_exact_mut(w).zip(dct(h).chunks_exact(h)) {
        for (row, factor) in rows.chunks_exact(w).zip(basis) {
            for (out, value) in out.iter_mut().zip(row) {
                *out += value * factor;
            }
        }
    }
    result
}

/// The sum of the absolute coefficients of 4x4 Hadamard transforms, about in the scale of a sum
/// of absolute orthonormal coefficients.
pub fn satd(residual: &[f32], w: usize) -> f32 {
    let mut sum = 0.0;
    for rows in residual.chunks_exact(4 * w) {
        for x in (0..w).step_by(4) {
            let mut m = [[0.0f32; 4]; 4];
            for (y, m) in m.iter_mut().enumerate() {
                let r = &rows[y * w + x..][..4];
                let (a, b, c, d) = (r[0] + r[1], r[0] - r[1], r[2] + r[3], r[2] - r[3]);
                *m = [a + c, b + d, a - c, b - d];
            }
            for x in 0..4 {
                let (a, b) = (m[0][x] + m[1][x], m[0][x] - m[1][x]);
                let (c, d) = (m[2][x] + m[3][x], m[2][x] - m[3][x]);
                sum += (a + c).abs() + (b + d).abs() + (a - c).abs() + (b - d).abs();
            }
        }
    }
    sum / 4.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::transform::{TxKind, inverse_add};

    #[test]
    fn the_decoder_undoes_the_transform() {
        for size in TxSize::all() {
            let (w, h) = size.dims();
            // Smooth, because large blocks lose the high frequencies.
            let value = |x: usize, y: usize| {
                let (x, y) = (x as f32 / w as f32, y as f32 / h as f32);
                (90.0 * (x * 3.0).cos() * (y * 2.0).sin() + 20.0 * x).round()
            };
            let residual: Vec<f32> = (0..w * h).map(|i| value(i % w, i / w)).collect();
            let scale = coefficient_scale(size);
            let coefs = forward_dct(size, &residual);
            let coefs: Vec<i32> = coefs.iter().map(|c| (c * scale).round() as i32).collect();
            let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
            let mut samples = vec![500; w * h];
            inverse_add(size, kind, 10, &coefs, &mut samples, w);
            let limit = if w.max(h) > 32 { 8.0 } else { 1.5 };
            for (sample, expected) in samples.iter().zip(&residual) {
                let actual = f32::from(*sample) - 500.0;
                assert!((actual - expected).abs() <= limit, "{size:?}: {actual} for {expected}");
            }
        }
    }
}
