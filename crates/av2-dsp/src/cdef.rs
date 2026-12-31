//! The constrained directional enhancement filter, section 7.18.
use crate::plane::Plane;
use std::ops::Range;

/// CDEF direction process for the 8x8 luma block at (`x0`, `y0`): the direction
/// and the variance.
pub fn direction(luma: &Plane, x0: usize, y0: usize, bit_depth: u32) -> (usize, i32) {
    const DIV_TABLE: [i32; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8 {
        for j in 0..8 {
            let x = (luma.at(x0 + j, y0 + i) >> (bit_depth - 8)) - 128;
            partial[0][i + j] += x;
            partial[1][i + j / 2] += x;
            partial[2][i] += x;
            partial[3][3 + i - j / 2] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - i / 2 + j] += x;
            partial[6][j] += x;
            partial[7][i / 2 + j] += x;
        }
    }
    let square = |i: usize, j: usize| partial[i][j] * partial[i][j];
    let cost: [i32; 8] = std::array::from_fn(|i| match i {
        2 | 6 => (0..8).map(|j| square(i, j)).sum::<i32>() * DIV_TABLE[8],
        0 | 4 => {
            let pairs = (0..7).map(|j| (square(i, j) + square(i, 14 - j)) * DIV_TABLE[j + 1]);
            pairs.sum::<i32>() + square(i, 7) * DIV_TABLE[8]
        }
        _ => {
            let center = (3..8).map(|j| square(i, j)).sum::<i32>() * DIV_TABLE[8];
            let pairs = (0..3).map(|j| (square(i, j) + square(i, 10 - j)) * DIV_TABLE[2 * j + 2]);
            center + pairs.sum::<i32>()
        }
    });
    let mut best = 0;
    for i in 1..8 {
        if cost[i] > cost[best] {
            best = i;
        }
    }
    (best, (cost[best] - cost[(best + 4) & 7]) >> 10)
}

/// Strengths are scaled to the bit depth.
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub primary: i32,
    pub secondary: i32,
    pub damping: i32,
    pub direction: usize,
    pub bit_depth: u32,
}

/// The CDEF filter process for a block. Samples outside `columns` and `rows`
/// are not available.
pub fn filter(
    source: &Plane,
    out: &mut Plane,
    (x0, y0): (usize, usize),
    (w, h): (usize, usize),
    (columns, rows): (&Range<usize>, &Range<usize>),
    params: &Params,
) {
    /// (row, column) of the two taps in each direction.
    const DIRECTIONS: [[(isize, isize); 2]; 8] = [
        [(-1, 1), (-2, 2)],
        [(0, 1), (-1, 2)],
        [(0, 1), (0, 2)],
        [(0, 1), (1, 2)],
        [(1, 1), (2, 2)],
        [(1, 0), (2, 1)],
        [(1, 0), (2, 0)],
        [(1, 0), (2, -1)],
    ];
    const PRIMARY_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
    const SECONDARY_TAPS: [i32; 2] = [2, 1];
    let primary_taps = PRIMARY_TAPS[(params.primary >> (params.bit_depth - 8) & 1) as usize];
    let constrain = |diff: i32, threshold: i32| {
        if threshold == 0 {
            return 0;
        }
        let shift = (params.damping - threshold.ilog2() as i32).max(0);
        (threshold - (diff.abs() >> shift)).clamp(0, diff.abs()) * diff.signum()
    };
    let taps = [0, 1].map(|k| {
        [
            (DIRECTIONS[params.direction & 7][k], primary_taps[k], params.primary),
            (DIRECTIONS[(params.direction + 6) & 7][k], SECONDARY_TAPS[k], params.secondary),
            (DIRECTIONS[(params.direction + 2) & 7][k], SECONDARY_TAPS[k], params.secondary),
        ]
    });
    for y in y0..y0 + h {
        // A row of up to 8 samples at a time
        let center: [i32; 8] =
            std::array::from_fn(|i| if i < w { source.at(x0 + i, y) } else { 0 });
        let (mut sum, mut low, mut high) = ([0; 8], center, center);
        for &((dy, dx), weight, strength) in taps.iter().flatten() {
            for sign in [-1, 1] {
                let row = y.wrapping_add_signed(sign * dy);
                if !rows.contains(&row) {
                    continue;
                }
                let first = x0 as isize + sign * dx;
                let inside = |i: isize| columns.contains(&(first.wrapping_add(i) as usize));
                // Samples that are not available count like the center.
                let samples: [i32; 8] = if inside(0) && inside(7) {
                    let start = row * source.stride + first as usize;
                    let samples = &source.data[start..start + 8];
                    std::array::from_fn(|i| samples[i].into())
                } else {
                    std::array::from_fn(|i| match i < w && inside(i as isize) {
                        true => source.at((first + i as isize) as usize, row),
                        false => center[i],
                    })
                };
                for i in 0..8 {
                    sum[i] += weight * constrain(samples[i] - center[i], strength);
                    low[i] = low[i].min(samples[i]);
                    high[i] = high[i].max(samples[i]);
                }
            }
        }
        let out = &mut out.data[y * out.stride + x0..][..w];
        for (i, out) in out.iter_mut().enumerate() {
            let value = center[i] + ((8 + sum[i] - i32::from(sum[i] < 0)) >> 4);
            *out = value.clamp(low[i], high[i]) as u16;
        }
    }
}
