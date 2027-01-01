//! Averages a picture with the same content in the pictures around it, without noise that these do
//! not share. References without noise are smaller, and give better predictions.
use crate::motion::{Mv, Reference, Search};
use crate::{Error, Original, Passes, plan};
use av2_bitstream::UNSCALED;
use av2_dsp::inter::{self, Bounds, Position, Precision};
use av2_dsp::plane::Plane;
use av2_gpu::PlanGoal;
use rayon::prelude::*;

const BLOCK: usize = 16;

/// The weight of another picture where it differs only by noise. More than 1 makes up for the noise
/// that is estimated too low.
const SHARE: f32 = 1.5;

/// How many times the noise a difference has to exceed it to lower the weight to 1/e
const TOLERANCE: f32 = 3.0;

/// The share of the samples whose differences count as noise alone
const QUIET: f32 = 0.4;

/// Pictures of 8 bits whose noise seems to have more than this variance are from another scene. Grain
/// of films has up to 11, and the pictures around a cut more than 1000.
const MOST_NOISE: f32 = 30.0;
/// The same for those that seem to have this many times the noise of the best one
const MOST_TIMES: f32 = 8.0;

/// How far away the samples are whose differences count for one, and how many that are in a row
const RADIUS: usize = 2;
const SIDE: usize = 2 * RADIUS + 1;

/// How many rows are filtered together
const BAND: usize = 32;

/// How many blocks can move together
const MOST_BLOCKS: usize = 128 / BLOCK;

/// Filters one of `pictures` with those up to `range` before and after it. `step` is the distance
/// between levels. A device does about the same (see shaders/plan_denoise.comp).
pub fn filter(
    pictures: &[&Original],
    index: usize,
    range: usize,
    bit_depth: u32,
    step: f32,
    device: Option<&Passes>,
) -> Result<[Plane; 3], Error> {
    let source: &[Plane; 3] = pictures[index];
    let columns = source[0].width / BLOCK;
    let blocks = columns * (source[0].height / BLOCK);
    let around = index.saturating_sub(range)..(index + range + 1).min(pictures.len());
    let mut others: Vec<usize> = around.filter(|&other| other != index).collect();
    others.sort_by_key(|other| other.abs_diff(index));
    let lambda = 0.3 * step;
    if let Some(device) = device {
        let others: Vec<&Original> = others.iter().map(|&other| pictures[other]).collect();
        let (source, goal) = (pictures[index], PlanGoal::Denoise);
        let found = plan::small_blocks(device, source, &others, (lambda, 1), bit_depth, goal)?;
        return Ok(found.0.filtered.unwrap_or_else(|| source.planes.clone()));
    }
    let reference = |&other: &usize| Reference::of_few_blocks(&pictures[other][0], bit_depth);
    let references: Vec<Reference> = others.par_iter().map(reference).collect();
    let search = |reference| Search::new(reference, &source[0], lambda, 1);
    let searches: Vec<Search> = references.iter().map(search).collect();
    let vector = |search: &Search, i: usize| {
        let at = (i % columns * BLOCK, i / columns * BLOCK);
        let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
        search.block(at, (BLOCK, BLOCK), &starts).1
    };
    let blocks = |search| (0..blocks).into_par_iter().map(move |i| vector(search, i));
    let vectors: Vec<Vec<Mv>> = searches.iter().map(|search| blocks(search).collect()).collect();

    // What each picture has for this one
    let moved = |(&other, vectors): (&usize, &Vec<Mv>)| {
        let planes = (0..3).into_par_iter();
        planes.map(|i| moved(&pictures[other][i], i, vectors, columns, bit_depth)).collect()
    };
    let moved: Vec<Vec<Vec<u16>>> = others.par_iter().zip(&vectors).map(moved).collect();

    // Blocks of another scene would look like noise.
    let noises: Vec<f32> = moved.iter().map(|planes| noise(&source[0], &planes[0])).collect();
    let unit = (1 << (2 * (bit_depth - 8))) as f32;
    let least = noises.iter().copied().fold(f32::INFINITY, f32::min);
    let most = (MOST_NOISE * unit).min(MOST_TIMES * least.max(unit));
    let moved = moved.into_iter().zip(noises).filter(|(_, noise)| *noise <= most);
    let moved: Vec<Vec<Vec<u16>>> = moved.map(|(planes, _)| planes).collect();

    Ok(std::array::from_fn(|i| {
        let mut plane = source[i].clone();
        if moved.is_empty() {
            return plane;
        }
        // The variance of the noise in both pictures
        let noises = moved.iter().map(|planes| noise(&source[i], &planes[i]));
        let scale = 1.0 / noises.fold(f32::INFINITY, f32::min).max(0.1);
        let (width, height, stride) = (plane.width, plane.height, plane.stride);
        let bands = plane.block_mut(0, 0)[..height * stride].par_chunks_mut(BAND * stride);
        bands.enumerate().for_each(|(band, rows)| {
            let first = band * BAND;
            let differences =
                moved.iter().map(|planes| Differences::new(&source[i], first, &planes[i]));
            let mut differences: Vec<Differences> = differences.collect();
            let (mut sums, mut weights) = (vec![0.0f32; width], vec![0.0f32; width]);
            for (y, row) in (first..).zip(rows.chunks_mut(stride)) {
                let row = &mut row[..width];
                sums.iter_mut().zip(&*row).for_each(|(sum, &value)| *sum = value.into());
                weights.fill(1.0);
                for differences in &mut differences {
                    differences.advance(y + RADIUS);
                    let values = &differences.predicted[y * width..][..width];
                    let sums = sums.iter_mut().zip(&mut weights);
                    for ((sum, &value), &difference) in sums.zip(values).zip(&differences.sums) {
                        // Differences like those of noise do not matter.
                        let excess = (mean(difference) * scale - 1.0).max(0.0);
                        let weight = SHARE * decay(excess / TOLERANCE);
                        *sum.0 += weight * f32::from(value);
                        *sum.1 += weight;
                    }
                }
                for ((out, sum), weight) in row.iter_mut().zip(&sums).zip(&weights) {
                    *out = (sum / weight + 0.5) as u16;
                }
            }
        });
        plane
    }))
}

/// About e to the power of `-x`, for `x` from 0 on. This is much faster than an exact one.
#[inline(always)]
fn decay(x: f32) -> f32 {
    let x = (1.0 - x.min(16.0) / 32.0).max(0.0);
    let x = x * x;
    let x = x * x;
    let x = x * x;
    let x = x * x;
    x * x
}

/// A picture with its blocks moved to where another one has them
fn moved(plane: &Plane, index: usize, vectors: &[Mv], columns: usize, bit_depth: u32) -> Vec<u16> {
    let ss = u32::from(index > 0);
    let size = BLOCK >> ss;
    let max = (1 << bit_depth) - 1;
    let mut result = vec![0; plane.width * plane.height];
    let rows = result.par_chunks_mut(plane.width * size).zip(vectors.par_chunks(columns));
    rows.enumerate().for_each(|(row, (out, vectors))| {
        let mut x = 0;
        // Neighbours often move together.
        for run in vectors.chunk_by(|a, b| a == b).flat_map(|run| run.chunks(MOST_BLOCKS)) {
            let moved = inter::displacement(run[0], (ss, ss));
            let position = Position::new((x, row * size), moved, [UNSCALED; 2]);
            let (dims, bounds) = ((run.len() * size, size), Bounds::of(plane));
            let block = inter::translate(plane, &bounds, &position, dims, 0, Precision::Single);
            for (out, samples) in out.chunks_mut(plane.width).zip(block.chunks(dims.0)) {
                let out = out[x..][..dims.0].iter_mut();
                out.zip(samples).for_each(|(out, value)| *out = (*value).clamp(0, max) as u16);
            }
            x += dims.0;
        }
    });
    result
}

/// The sums of the squared differences in the 5x5 samples around each one in a row. At the edges
/// samples count several times.
struct Differences<'a> {
    source: &'a Plane,
    predicted: &'a [u16],
    sums: Vec<u32>,
    /// The sums of 5 samples in each of the last 5 rows
    rows: [Vec<u32>; SIDE],
    line: Vec<u32>,
}

impl<'a> Differences<'a> {
    /// `advance` has to follow for the last row that matters for the row `first`, and so on.
    fn new(source: &'a Plane, first: usize, predicted: &'a [u16]) -> Self {
        let zeros = || vec![0; source.width];
        let mut differences = Self {
            source,
            predicted,
            sums: zeros(),
            rows: std::array::from_fn(|_| zeros()),
            line: vec![0; source.width + 2 * RADIUS],
        };
        for row in 0..SIDE - 1 {
            let y = (first + row).saturating_sub(RADIUS).min(source.height - 1);
            differences.add(y, (first + row + SIDE - RADIUS) % SIDE);
        }
        differences
    }

    /// Replaces the first row by the row `y`, or the last of the picture.
    fn advance(&mut self, y: usize) {
        self.add(y.min(self.source.height - 1), y % SIDE);
    }

    fn add(&mut self, y: usize, slot: usize) {
        let width = self.source.width;
        let pairs = self.source.row(y)[..width].iter().zip(&self.predicted[y * width..][..width]);
        for (out, (&a, &b)) in self.line[RADIUS..].iter_mut().zip(pairs) {
            *out = (i32::from(a) - i32::from(b)).pow(2) as u32;
        }
        let (first, last) = (self.line[RADIUS], self.line[RADIUS + width - 1]);
        self.line[..RADIUS].fill(first);
        self.line[RADIUS + width..].fill(last);
        let [a, b, c, d, e]: [_; SIDE] = std::array::from_fn(|i| &self.line[i..][..width]);
        let (sums, row) = (&mut self.sums[..width], &mut self.rows[slot][..width]);
        for i in 0..width {
            let sum = a[i] + b[i] + c[i] + d[i] + e[i];
            sums[i] = sums[i] + sum - row[i];
            row[i] = sum;
        }
    }
}

/// The mean of the squared differences from their sum
fn mean(sum: u32) -> f32 {
    sum as i32 as f32 * (1.0 / (SIDE * SIDE) as f32)
}

/// The mean squared difference that the share `QUIET` of the samples stays below
fn noise(source: &Plane, predicted: &[u16]) -> f32 {
    let of_row = |y: usize| {
        let mut differences = Differences::new(source, y, predicted);
        differences.advance(y + RADIUS);
        differences.sums.into_iter().step_by(3).collect::<Vec<_>>()
    };
    let mut sums: Vec<u32> =
        (0..source.height).into_par_iter().step_by(17).flat_map_iter(of_row).collect();
    let middle = (sums.len() as f32 * QUIET) as usize;
    mean(*sums.select_nth_unstable(middle).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Scenes with other content, and each picture with noise of its own
    fn picture(scene: u32, number: u32) -> [Plane; 3] {
        let mut state = 1 + 7 * scene + 1000 * number;
        [64, 32, 32].map(|size| {
            let mut plane = Plane::new(size, size);
            for y in 0..size {
                for (x, out) in plane.block_mut(0, y)[..size].iter_mut().enumerate() {
                    state = state.wrapping_mul(1_103_515_245).wrapping_add(12345);
                    let cell = (x / 5 + 100 * (y / 7)) as u32 + 10_000 * scene;
                    let value = (cell ^ cell >> 7).wrapping_mul(2_654_435_761);
                    let value = (value ^ value >> 15).wrapping_mul(739_982_445) >> 16;
                    *out = (25 + value % 200 + (state >> 16) % 5) as u16;
                }
            }
            plane
        })
    }

    #[test]
    fn other_scenes_do_not_matter() {
        let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
        let device = Passes::new(&context, 4).unwrap();
        // The first picture after a cut, the last one before it, and one alone between two scenes
        for (scenes, index) in [([0, 0, 1, 1, 1], 2), ([0, 0, 0, 1, 1], 2), ([0, 0, 1, 2, 2], 2)] {
            let pictures: Vec<_> = (0..).zip(scenes).map(|(i, scene)| picture(scene, i)).collect();
            let pictures: Vec<Original> = pictures.into_iter().map(Original::new).collect();
            let all: Vec<&Original> = pictures.iter().collect();
            let on_device = filter(&all, index, 4, 8, 20.0, Some(&device)).unwrap();
            let filtered = filter(&all, index, 4, 8, 20.0, None).unwrap();
            let difference = |a: &Plane, b: &Plane| {
                let rows = (0..a.height).flat_map(|y| a.row(y)[..a.width].iter().zip(b.row(y)));
                rows.map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
            };
            for (i, source) in all[index].planes.iter().enumerate() {
                assert!(difference(&filtered[i], source) <= 4, "{scenes:?}");
                // The weights are not rounded in the same way.
                assert!(difference(&on_device[i], &filtered[i]) <= 1, "{scenes:?}");
            }
        }
    }
}
