//! Finds out how much the pictures of a group depend on each area of the others.
use crate::motion::{Mv, Reference, Scratch, Search};
use crate::transform::satd_of_samples;
use crate::{Error, Original, Passes, plan, schedule::Step};
use av2_dsp::plane::Plane;
use av2_gpu::PlanGoal;
use rayon::prelude::*;

/// Size of the blocks that are looked at
const BLOCK: usize = 16;
const AREA: usize = BLOCK * BLOCK;

/// The difference of a sample, in steps between levels, that is too small to be coded
const FLOOR: f32 = 0.01;

/// For how many groups the last picture of one counts at most
const LONGEST_CHAIN: f32 = 8.0;

/// Where a block comes from
#[derive(Clone)]
struct Origin {
    /// About how many bits it takes without other pictures
    intra: f32,
    /// The part of it that other pictures save
    known: f32,
    /// These pictures, and the vectors to them
    from: Vec<(usize, Mv)>,
}

impl Origin {
    fn new(intra: f32) -> Self {
        Self { intra, known: 0.0, from: Vec::new() }
    }

    /// Takes a prediction from other pictures if it is better. `floor` of its `cost` is not coded.
    fn consider(&mut self, cost: f32, floor: f32, from: impl FnOnce() -> Vec<(usize, Mv)>) {
        let known = 1.0 - (cost - floor).max(0.0) / self.intra;
        if known > self.known {
            (self.known, self.from) = (known, from());
        }
    }
}

/// How much more the squared errors of each picture count than those of one that no other picture
/// needs: the average of the logarithms to base 2 of all blocks. The first picture is the reference
/// before the group. A device compares the blocks if there is one.
pub fn weights(
    pictures: &[&Original],
    steps: &[Step],
    bit_depth: u32,
    step: f32,
    device: Option<&Passes>,
) -> Result<Vec<f32>, Error> {
    let lambda = 0.3 * step;
    let floor = AREA as f32 * step * FLOOR;
    let (columns, rows) = (pictures[0][0].width / BLOCK, pictures[0][0].height / BLOCK);
    let is_reference =
        |offset: usize| offset == 0 || steps.iter().any(|s| s.offset == offset && s.is_reference);
    let references: Vec<Option<Reference>> = pictures
        .iter()
        .enumerate()
        .map(|(i, picture)| {
            (device.is_none() && is_reference(i))
                .then(|| Reference::of_few_blocks(&picture[0], bit_depth))
        })
        .collect();
    let origins = |(i, step): (usize, &Step)| {
        // The nearest pictures before and after this one that are coded earlier
        let coded = || steps[..i].iter().filter(|s| s.is_reference).map(|s| s.offset).chain([0]);
        let past = coded().filter(|&offset| offset < step.offset).max();
        let future = coded().filter(|&offset| offset > step.offset).min();
        let near: Vec<usize> = past.into_iter().chain(future).collect();
        let source = pictures[step.offset];
        if let Some(device) = device {
            let others: Vec<&Original> = near.iter().map(|&i| pictures[i]).collect();
            let goal = PlanGoal::Origins;
            let (output, blocks) =
                plan::small_blocks(device, source, &others, (lambda, 2), bit_depth, goal)?;
            let count = near.len();
            let origin = |&block: &usize| {
                let [intra, a, b, both, ..] = output.costs[block];
                let found = &output.found[block * count..][..count];
                let from = |k: usize| (near[k], found[k].mv());
                let mut best = Origin::new(intra + 1.0);
                best.consider(a, floor, || vec![from(0)]);
                if count > 1 {
                    best.consider(b, floor, || vec![from(1)]);
                    best.consider(both, floor, || vec![from(0), from(1)]);
                }
                best
            };
            return Ok(blocks.iter().map(origin).collect());
        }
        let source = &source[0];
        let references = near.iter().filter_map(|&i| references[i].as_ref());
        let search = |reference| Search::new(reference, source, lambda, 2);
        let searches: Vec<Search> = references.map(search).collect();
        let block = |i: usize| {
            let at = (i % columns * BLOCK, i / columns * BLOCK);
            let vector = |search: &Search| {
                let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
                search.block(at, (BLOCK, BLOCK), &starts).1
            };
            let found: Vec<(usize, &Search, Mv)> = near
                .iter()
                .zip(&searches)
                .map(|(&picture, search)| (picture, search, vector(search)))
                .collect();
            origin(source, &found, at, floor)
        };
        Ok((0..rows * columns).into_par_iter().map(block).collect())
    };
    let origins: Vec<Vec<Origin>> =
        steps.iter().enumerate().map(origins).collect::<Result<_, Error>>()?;

    // What the blocks save for others
    let mut saved = vec![vec![0.0f32; rows * columns]; pictures.len()];
    for (step, origins) in steps.iter().zip(&origins).rev() {
        for (i, origin) in origins.iter().enumerate() {
            let mut own = saved[step.offset][i];
            if step.level == 0 {
                // The next groups go on like this one.
                let chain = origin.known / (1.0 - origin.known).max(0.05);
                own += origin.intra * chain.min(LONGEST_CHAIN);
                saved[step.offset][i] = own;
            }
            let amount = (origin.intra + own) * origin.known / origin.from.len().max(1) as f32;
            let at = [i / columns * BLOCK, i % columns * BLOCK];
            for &(picture, mv) in &origin.from {
                let [y, x] = [0, 1].map(|c| at[c] as i32 + (mv[c] >> 3));
                let size = BLOCK as i32;
                for row in [y.div_euclid(size), y.div_euclid(size) + 1] {
                    for col in [x.div_euclid(size), x.div_euclid(size) + 1] {
                        let inside =
                            (0..rows as i32).contains(&row) && (0..columns as i32).contains(&col);
                        let overlap = (size - (y - row * size).abs()).max(0)
                            * (size - (x - col * size).abs()).max(0);
                        if inside {
                            saved[picture][row as usize * columns + col as usize] +=
                                amount * overlap as f32 / AREA as f32;
                        }
                    }
                }
            }
        }
    }

    let intra = |picture: usize, i: usize| match steps.iter().position(|s| s.offset == picture) {
        Some(step) => origins[step][i].intra,
        None => {
            let at = (i % columns * BLOCK, i / columns * BLOCK);
            intra_cost(&pictures[picture][0], at) + 1.0
        }
    };
    let weights = saved.iter().enumerate().map(|(picture, saved)| {
        let log = |(i, saved): (usize, &f32)| (1.0 + saved / intra(picture, i)).log2();
        saved.iter().enumerate().map(log).sum::<f32>() / saved.len() as f32
    });
    Ok(weights.collect())
}

/// The sum of transformed differences to a prediction with its stride
fn difference_to(source: &Plane, (x, y): (usize, usize), samples: (&[u16], usize)) -> f32 {
    let source = (&source.data[y * source.stride + x..], source.stride);
    satd_of_samples(source, samples, (BLOCK, BLOCK))
}

/// The least sum of transformed differences to simple intra predictions
fn intra_cost(source: &Plane, at @ (x, y): (usize, usize)) -> f32 {
    let above = (y > 0).then(|| &source.row(y - 1)[x..][..BLOCK]);
    let left: Option<[u16; BLOCK]> =
        (x > 0).then(|| std::array::from_fn(|i| source.row(y + i)[x - 1]));
    let edges = above.into_iter().flatten().chain(left.iter().flatten());
    let (count, sum) = edges.fold((0, 0), |(count, sum), &v| (count + 1, sum + u32::from(v)));
    let dc = (sum + count / 2).checked_div(count).unwrap_or(128);
    let mut best = difference_to(source, at, (&[dc as u16; BLOCK], 0));
    if let Some(above) = above {
        best = best.min(difference_to(source, at, (above, 0)));
    }
    if let Some(left) = left {
        let left: [u16; AREA] = std::array::from_fn(|i| left[i / BLOCK]);
        best = best.min(difference_to(source, at, (&left, BLOCK)));
    }
    best
}

fn origin(
    source: &Plane,
    vectors: &[(usize, &Search, Mv)],
    at: (usize, usize),
    floor: f32,
) -> Origin {
    let mut best = Origin::new(intra_cost(source, at) + 1.0);
    let mut found = Vec::new();
    let mut scratches = vec![Scratch::default(); vectors.len()];
    for (&(picture, search, mv), scratch) in vectors.iter().zip(&mut scratches) {
        let (samples, stride) = search.reference.block(at, mv, (BLOCK, BLOCK), scratch);
        let cost = difference_to(source, at, (samples, stride));
        best.consider(cost, floor, || vec![(picture, mv)]);
        found.push((picture, mv, samples, stride));
    }
    if let [(a, a_mv, first, a_stride), (b, b_mv, second, b_stride)] = found[..] {
        let mut average = [0u16; AREA];
        for (row, out) in average.chunks_exact_mut(BLOCK).enumerate() {
            let rows = first[row * a_stride..][..BLOCK].iter().zip(&second[row * b_stride..]);
            out.iter_mut().zip(rows).for_each(|(out, (a, b))| *out = (a + b).div_ceil(2));
        }
        let cost = difference_to(source, at, (&average, BLOCK));
        best.consider(cost, floor, || vec![(a, a_mv), (b, b_mv)]);
    }
    best
}
