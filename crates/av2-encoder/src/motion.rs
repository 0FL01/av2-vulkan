//! Motion vectors: the reference frame between its samples, and the search in it. All vectors
//! are rows and columns in units of 1/8 sample, and multiples of [`STEP`].
use crate::{Error, SUPERBLOCK};
use av2_dsp::inter::SUBPEL_FILTERS;
use av2_dsp::plane::Plane;
use av2_gpu::{MeBlock, MotionPass, RADIUS};
use rayon::prelude::*;

pub type Mv = [i32; 2];

/// Vectors are in units of 1/4 sample.
const STEP: i32 = 2;
/// Blocks can start this far outside of the picture.
const MARGIN: i32 = 8;
/// How many samples around the picture are stored
const BORDER: usize = 80;
/// Size of the blocks of the picture with a quarter of the width and height, and how far they
/// are moved
const COARSE_BLOCK: usize = SUPERBLOCK / 4;
const COARSE_RADIUS: i32 = 16;

/// Samples with a border of copies
struct Extended {
    stride: usize,
    data: Vec<u16>,
}

impl Extended {
    fn new((width, height): (usize, usize)) -> Self {
        let stride = width + 2 * BORDER;
        Self { stride, data: vec![0; stride * (height + 2 * BORDER)] }
    }

    fn index(&self, x: i32, y: i32) -> usize {
        let at = |v: i32| (v + BORDER as i32) as usize;
        at(y) * self.stride + at(x)
    }
}

fn sad(a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (w, h): (usize, usize)) -> u32 {
    let rows = a.chunks(a_stride).zip(b.chunks(b_stride)).take(h);
    rows.map(|(a, b)| {
        a[..w].iter().zip(&b[..w]).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>()
    })
    .sum()
}

/// A luma plane at all positions that motion vectors can have.
pub struct Reference {
    size: (usize, usize),
    /// By the fraction of the row and of the column in units of 1/4
    phases: Vec<Extended>,
}

impl Reference {
    /// Block inter prediction of section 7.13.3.18 for every position. Blocks with more than
    /// four rows and columns all have the same filters.
    pub fn new(plane: &Plane, bit_depth: u32) -> Self {
        let size @ (width, height) = (plane.width, plane.height);
        let max = (1 << bit_depth) - 1;
        let filter = |phase: usize| SUBPEL_FILTERS[0][4 * phase].map(i32::from);
        let rows: Vec<Vec<i16>> = (0..4)
            .into_par_iter()
            .map(|phase| {
                let taps = filter(phase);
                let mut rows = Vec::with_capacity((width + 2 * BORDER) * height);
                let mut line = vec![0; width + 2 * BORDER + 7];
                for y in 0..height {
                    let row = plane.row(y);
                    let (left, rest) = line.split_at_mut(BORDER + 3);
                    left.fill(row[0]);
                    rest[..width].copy_from_slice(row);
                    rest[width..].fill(row[width - 1]);
                    rows.extend(line.windows(8).map(|v| {
                        let sum: i32 = v.iter().zip(&taps).map(|(&v, t)| i32::from(v) * t).sum();
                        ((sum + 4) >> 3) as i16
                    }));
                }
                rows
            })
            .collect();
        let phases = (0..16)
            .into_par_iter()
            .map(|phase| {
                let (taps, rows) = (filter(phase / 4), &rows[phase % 4]);
                let mut result = Extended::new(size);
                let stride = result.stride;
                let row =
                    |y: i32| &rows[y.clamp(0, height as i32 - 1) as usize * stride..][..stride];
                let mut sums = vec![0i32; stride];
                for (y, out) in result.data.chunks_exact_mut(stride).enumerate() {
                    sums.fill(1 << 10);
                    for (t, tap) in taps.iter().enumerate().filter(|(_, tap)| **tap != 0) {
                        let source = row(y as i32 - BORDER as i32 + t as i32 - 3);
                        for (sum, value) in sums.iter_mut().zip(source) {
                            *sum += tap * i32::from(*value);
                        }
                    }
                    for (out, sum) in out.iter_mut().zip(&sums) {
                        *out = (sum >> 11).clamp(0, max) as u16;
                    }
                }
                result
            })
            .collect();
        Self { size, phases }
    }

    /// The prediction of a luma block that starts at (`x`, `y`), and its stride.
    pub fn block(&self, (x, y): (usize, usize), mv: Mv) -> (&[u16], usize) {
        let phase = |v: i32| (v & 7) / STEP;
        let plane = &self.phases[(4 * phase(mv[0]) + phase(mv[1])) as usize];
        let start = plane.index(x as i32 + (mv[1] >> 3), y as i32 + (mv[0] >> 3));
        (&plane.data[start..], plane.stride)
    }

    /// The nearest vector that does not leave the stored samples.
    fn limited(&self, (x, y): (usize, usize), (w, h): (usize, usize), mv: Mv) -> Mv {
        let limit = |v: i32, at: usize, size: usize, end: usize| {
            let (at, size, end) = (at as i32, size as i32, end as i32);
            v.clamp((-size - MARGIN - at) * 8, (end + MARGIN - at) * 8)
        };
        [limit(mv[0], y, h, self.size.1), limit(mv[1], x, w, self.size.0)]
    }
}

/// How many bits it takes to say that a vector is new, or which candidate it is
pub const NEW_BITS: f32 = 2.1;
pub const NEAR_BITS: [f32; 2] = [1.4, 2.2];

/// About how many bits a difference of motion vectors takes.
pub fn bits(difference: Mv) -> f32 {
    match difference.map(|v| (v / STEP).abs()).iter().sum::<i32>() {
        0 => 1.0,
        sum => 4.0 + 2.5 * (sum as f32).log2(),
    }
}

/// What the search of a frame knows before it looks at blocks.
pub struct Search<'a> {
    pub reference: &'a Reference,
    source: &'a Plane,
    /// Good vectors for each superblock
    starts: Vec<[Mv; 2]>,
    columns: usize,
    /// How many absolute differences a bit is worth
    lambda: f32,
}

impl<'a> Search<'a> {
    /// `pass` searches on the device, with the same result.
    pub fn new(
        reference: &'a Reference,
        source: &'a Plane,
        lambda: f32,
        pass: Option<&mut MotionPass>,
    ) -> Result<Self, Error> {
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let count = columns * rows;
        let near = match pass {
            Some(pass) => near_on_device(pass, reference, source)?,
            None => (0..count)
                .into_par_iter()
                .map(|i| {
                    let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
                    near(reference, source, at)
                })
                .collect(),
        };
        let far = far(&reference.phases[0], source);
        let starts = near.into_iter().zip(far).map(|(near, far)| [near, far]).collect();
        Ok(Self { reference, source, starts, columns, lambda })
    }

    /// The vectors to begin with in a superblock
    pub fn starts(&self, (x, y): (usize, usize)) -> [Mv; 2] {
        self.starts[y / SUPERBLOCK * self.columns + x / SUPERBLOCK]
    }

    /// Finds a vector near one of `starts` for a block. The first of them is what the difference
    /// will be coded to.
    pub fn block(&self, at: (usize, usize), size: (usize, usize), starts: &[Mv]) -> Mv {
        let source = &self.source.data[at.1 * self.source.stride + at.0..];
        let predicted = starts[0];
        let cost = |mv: Mv| {
            let (reference, stride) = self.reference.block(at, mv);
            let difference = [mv[0] - predicted[0], mv[1] - predicted[1]];
            sad(source, self.source.stride, reference, stride, size) as f32
                + self.lambda * bits(difference)
        };
        let mut best = (f32::INFINITY, [0; 2]);
        let consider = |best: &mut (f32, Mv), mv: Mv| {
            let mv = self.reference.limited(at, size, mv);
            if mv != best.1 || best.0.is_infinite() {
                let cost = cost(mv);
                if cost < best.0 {
                    *best = (cost, mv);
                    return true;
                }
            }
            false
        };
        for &start in starts {
            consider(&mut best, start);
        }
        consider(&mut best, [0; 2]);
        for (step, rounds) in [(16, 4), (8, 8), (4, 2), (2, 2)] {
            for _ in 0..rounds {
                let [row, col] = best.1;
                let mut found = false;
                for [y, x] in [[0, -1], [0, 1], [-1, 0], [1, 0]] {
                    found |= consider(&mut best, [row + y * step, col + x * step]);
                }
                if step < 8 {
                    for [y, x] in [[-1, -1], [-1, 1], [1, -1], [1, 1]] {
                        found |= consider(&mut best, [row + y * step, col + x * step]);
                    }
                }
                if !found {
                    break;
                }
            }
        }
        best.1
    }
}

/// The best vector of a superblock among those of an even number of samples up to [`RADIUS`].
fn near(reference: &Reference, source: &Plane, at: (usize, usize)) -> Mv {
    let block = &source.data[at.1 * source.stride + at.0..];
    let radius = RADIUS as i32;
    let mut best = (u32::MAX, [0; 2]);
    for row in (-radius..=radius).step_by(2) {
        for col in (-radius..=radius).step_by(2) {
            let mv = [row * 8, col * 8];
            let (samples, stride) = reference.block(at, mv);
            let sad = sad(block, source.stride, samples, stride, (SUPERBLOCK, SUPERBLOCK));
            if sad < best.0 {
                best = (sad, mv);
            }
        }
    }
    best.1
}

/// [`near`] for all superblocks
fn near_on_device(
    pass: &mut MotionPass,
    reference: &Reference,
    source: &Plane,
) -> Result<Vec<Mv>, Error> {
    let samples = &reference.phases[0];
    let planes = [&source.data[..], &samples.data[..]].concat();
    let mut blocks = Vec::new();
    for by in (0..source.height).step_by(SUPERBLOCK) {
        for bx in (0..source.width).step_by(SUPERBLOCK) {
            blocks.push(MeBlock {
                cur_base: 0,
                ref_base: (source.data.len() + samples.index(0, 0)) as u32,
                bx: bx as u32,
                by: by as u32,
                cur_stride: source.stride as u32,
                ref_stride: samples.stride as u32,
                dst: 3 * blocks.len() as u32,
            });
        }
    }
    let mut results = vec![0; 3 * blocks.len()];
    pass.run(&planes, &blocks, &mut results)?;
    Ok(results.as_chunks::<3>().0.iter().map(|&[row, col, _]| [row * 8, col * 8]).collect())
}

/// The best vector of each superblock in a wider area, from smaller pictures.
fn far(reference: &Extended, source: &Plane) -> Vec<Mv> {
    let small = |data: &[u16], stride: usize, (width, height): (usize, usize)| -> Vec<u16> {
        let mut small = Vec::with_capacity(width * height);
        for rows in data.chunks(4 * stride).take(height) {
            small.extend((0..width).map(|x| {
                let sum =
                    |row: &[u16]| row[4 * x..][..4].iter().map(|&v| u32::from(v)).sum::<u32>();
                (rows.chunks(stride).map(sum).sum::<u32>() >> 4) as u16
            }));
        }
        small
    };
    const SMALL_BORDER: usize = BORDER / 4;
    let (width, height) = (source.width / 4, source.height / 4);
    let source = small(&source.data, source.stride, (width, height));
    let stride = width + 2 * SMALL_BORDER;
    let reference = small(&reference.data, reference.stride, (stride, height + 2 * SMALL_BORDER));
    let (columns, rows) = (width / COARSE_BLOCK, height / COARSE_BLOCK);
    (0..columns * rows)
        .into_par_iter()
        .map(|i| {
            let (x, y) = (i % columns * COARSE_BLOCK, i / columns * COARSE_BLOCK);
            let block = &source[y * width + x..];
            let mut best = (u32::MAX, [0; 2]);
            for row in -COARSE_RADIUS..=COARSE_RADIUS {
                for col in -COARSE_RADIUS..=COARSE_RADIUS {
                    let at =
                        |at: usize, v: i32| (at + SMALL_BORDER).wrapping_add_signed(v as isize);
                    let samples = &reference[at(y, row) * stride + at(x, col)..];
                    let size = (COARSE_BLOCK, COARSE_BLOCK);
                    // Small movements are better if nothing else differs.
                    let sad = 16 * sad(block, width, samples, stride, size)
                        + (row.abs() + col.abs()) as u32;
                    if sad < best.0 {
                        best = (sad, [row * 32, col * 32]);
                    }
                }
            }
            best.1
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::inter::{Bounds, Position, Precision, translate};

    fn noise(width: usize, height: usize) -> Plane {
        let mut plane = Plane::new(width, height);
        let mut state = 1u32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                plane.block_mut(x, y)[0] = (state >> 24) as u16;
            }
        }
        plane
    }

    #[test]
    fn has_the_predictions_of_the_decoder() {
        let plane = noise(128, 64);
        let reference = Reference::new(&plane, 8);
        for (at, mv) in [((0, 0), [0, 0]), ((64, 32), [-30, 14]), ((112, 48), [70, 190])] {
            for fraction in 0..16 {
                let mv = [mv[0] + fraction / 4 * 2, mv[1] + fraction % 4 * 2];
                let position = Position::new(at, mv.map(|v| 2 * v), [1 << 14; 2]);
                let bounds = Bounds::of(&plane);
                let expected =
                    translate(&plane, &bounds, &position, (16, 16), 0, Precision::Single);
                let (block, stride) = reference.block(at, mv);
                for (y, row) in expected.chunks(16).enumerate() {
                    for (x, value) in row.iter().enumerate() {
                        assert_eq!(i32::from(block[y * stride + x]), (*value).clamp(0, 255));
                    }
                }
            }
        }
    }

    #[test]
    fn finds_a_movement() {
        let source = noise(192, 128);
        // The reference has the samples 40 columns to the right and 24 rows up.
        let mut moved = Plane::new(192, 128);
        for y in 0..128usize {
            for x in 0..192usize {
                let from = (x.saturating_sub(40), (y + 24).min(127));
                moved.block_mut(x, y)[0] = source.at(from.0, from.1) as u16;
            }
        }
        let reference = Reference::new(&moved, 8);
        let search = Search::new(&reference, &source, 1.0, None).unwrap();
        let starts = search.starts((64, 64));
        assert_eq!(search.block((64, 64), (32, 32), &starts), [-24 * 8, 40 * 8]);
    }
}
