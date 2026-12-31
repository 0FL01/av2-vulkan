//! Averages a picture with the same content in the pictures around it, without noise that these do
//! not share. References without noise are smaller, and give better predictions.
use crate::Error;
use crate::motion::{Mv, Reference, Search};
use av2_bitstream::UNSCALED;
use av2_dsp::inter::{self, Bounds, Position, Precision};
use av2_dsp::plane::Plane;
use av2_gpu::MotionPass;
use rayon::prelude::*;

const BLOCK: usize = 16;

/// The weight of another picture where it differs only by noise. More than 1 makes up for the noise
/// that is estimated too low.
const SHARE: f32 = 1.5;

/// How many times the noise a difference has to exceed it to lower the weight to 1/e
const TOLERANCE: f32 = 3.0;

/// The share of the samples whose differences count as noise alone
const QUIET: f32 = 0.4;

/// Filters one of `pictures` with those up to `range` before and after it. `step` is the distance
/// between levels. `pass` searches on the device.
pub fn filter(
    pictures: &[&[Plane; 3]],
    index: usize,
    range: usize,
    bit_depth: u32,
    step: f32,
    mut pass: Option<&mut MotionPass>,
) -> Result<[Plane; 3], Error> {
    let source = pictures[index];
    let columns = source[0].width / BLOCK;
    let blocks = columns * (source[0].height / BLOCK);
    let around = index.saturating_sub(range)..(index + range + 1).min(pictures.len());
    let mut sums: [Vec<[f32; 2]>; 3] = std::array::from_fn(|i| {
        let rows = (0..source[i].height).flat_map(|y| &source[i].row(y)[..source[i].width]);
        rows.map(|&v| [f32::from(v), 1.0]).collect()
    });
    // The variance of the noise in both pictures
    let mut noise: Option<[f32; 3]> = None;
    let mut others: Vec<usize> = around.filter(|&other| other != index).collect();
    others.sort_by_key(|other| other.abs_diff(index));
    for other in others {
        let reference = Reference::new(&pictures[other][0], bit_depth);
        let search = Search::new(&reference, &source[0], 0.3 * step, 1, pass.as_deref_mut())?;
        let vectors: Vec<Mv> = (0..blocks)
            .into_par_iter()
            .map(|i| {
                let at = (i % columns * BLOCK, i / columns * BLOCK);
                let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
                search.block(at, (BLOCK, BLOCK), &starts).1
            })
            .collect();
        let predicted: Vec<Vec<f32>> = (0..3)
            .into_par_iter()
            .map(|plane| moved(&pictures[other][plane], plane, &vectors, columns, bit_depth))
            .collect();
        let differences: Vec<Vec<f32>> =
            (0..3).into_par_iter().map(|i| around_each(&source[i], &predicted[i])).collect();
        let noise = *noise.get_or_insert_with(|| {
            std::array::from_fn(|i| {
                let mut sorted: Vec<f32> = differences[i].iter().step_by(7).copied().collect();
                sorted.sort_by(f32::total_cmp);
                sorted[(sorted.len() as f32 * QUIET) as usize].max(0.1)
            })
        });
        for (i, sums) in sums.iter_mut().enumerate() {
            let scale = 1.0 / noise[i];
            for ((sum, value), difference) in
                sums.iter_mut().zip(&predicted[i]).zip(&differences[i])
            {
                // Differences like those of noise do not matter.
                let excess = (difference * scale - 1.0).max(0.0);
                let weight = SHARE * (-excess / TOLERANCE).exp();
                sum[0] += weight * value;
                sum[1] += weight;
            }
        }
    }
    Ok(std::array::from_fn(|i| {
        let mut plane = source[i].clone();
        let (width, height) = (plane.width, plane.height);
        for y in 0..height {
            let row = &sums[i][y * width..][..width];
            for (out, [sum, weight]) in plane.block_mut(0, y)[..width].iter_mut().zip(row) {
                *out = (sum / weight + 0.5) as u16;
            }
        }
        plane
    }))
}

/// A picture with its blocks moved to where another one has them
fn moved(plane: &Plane, index: usize, vectors: &[Mv], columns: usize, bit_depth: u32) -> Vec<f32> {
    let ss = u32::from(index > 0);
    let size = BLOCK >> ss;
    let max = (1 << bit_depth) - 1;
    let mut result = vec![0.0; plane.width * plane.height];
    for (i, mv) in vectors.iter().enumerate() {
        let at = (i % columns * size, i / columns * size);
        let position = Position::new(at, inter::displacement(*mv, (ss, ss)), [UNSCALED; 2]);
        let dims = (size, size);
        let block =
            inter::translate(plane, &Bounds::of(plane), &position, dims, 0, Precision::Single);
        for (row, samples) in block.chunks(size).enumerate() {
            let out = &mut result[(at.1 + row) * plane.width + at.0..][..size];
            for (out, value) in out.iter_mut().zip(samples) {
                *out = (*value).clamp(0, max) as f32;
            }
        }
    }
    result
}

/// The mean squared difference in the 5x5 samples around each one
fn around_each(source: &Plane, predicted: &[f32]) -> Vec<f32> {
    const RADIUS: usize = 2;
    let (width, height) = (source.width, source.height);
    let mut rows = Vec::with_capacity(width * height);
    let mut line = Vec::with_capacity(width);
    for (y, predicted) in predicted.chunks(width).enumerate() {
        line.clear();
        let pairs = source.row(y)[..width].iter().zip(predicted);
        line.extend(pairs.map(|(&a, b)| (f32::from(a) - b).powi(2)));
        rows.extend((0..width).map(|x| {
            let near = &line[x.saturating_sub(RADIUS)..(x + RADIUS + 1).min(width)];
            near.iter().sum::<f32>() / near.len() as f32
        }));
    }
    let mut result = vec![0.0f32; width * height];
    for (y, out) in result.chunks_mut(width).enumerate() {
        let near = y.saturating_sub(RADIUS)..(y + RADIUS + 1).min(height);
        let count = near.len() as f32;
        for row in near {
            for (out, value) in out.iter_mut().zip(&rows[row * width..][..width]) {
                *out += value / count;
            }
        }
    }
    result
}
