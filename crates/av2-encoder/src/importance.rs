//! Finds out how much the pictures of a group depend on each area of the others.
use crate::motion::{Mv, Reference, Search};
use crate::transform::satd;
use crate::{Error, Step};
use av2_dsp::plane::Plane;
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

/// The weights of each picture. The first one is the reference before the group.
pub fn weights(
    pictures: &[&Plane],
    steps: &[Step],
    bit_depth: u32,
    step: f32,
) -> Result<Vec<Weights>, Error> {
    let lambda = 0.3 * step;
    let floor = AREA as f32 * step * FLOOR;
    let (columns, rows) = (pictures[0].width / BLOCK, pictures[0].height / BLOCK);
    let is_reference =
        |offset: usize| offset == 0 || steps.iter().any(|s| s.offset == offset && s.is_reference);
    let references: Vec<Option<Reference>> = pictures
        .iter()
        .enumerate()
        .map(|(i, plane)| is_reference(i).then(|| Reference::new(plane, bit_depth)))
        .collect();
    let origins = |(i, step): (usize, &Step)| {
        // The nearest pictures before and after this one that are coded earlier
        let coded = || steps[..i].iter().filter(|s| s.is_reference).map(|s| s.offset).chain([0]);
        let past = coded().filter(|&offset| offset < step.offset).max();
        let future = coded().filter(|&offset| offset > step.offset).min();
        let near: Vec<usize> = past.into_iter().chain(future).collect();
        let source = pictures[step.offset];
        let searches = near.iter().filter_map(|&i| Some((i, references[i].as_ref()?)));
        let searches = searches
            .map(|(i, reference)| Ok((i, Search::new(reference, source, lambda, None)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let block =
            |i: usize| origin(source, &searches, (i % columns * BLOCK, i / columns * BLOCK), floor);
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
            intra_cost(pictures[picture], at) + 1.0
        }
    };
    let weights = saved.iter().enumerate().map(|(picture, saved)| {
        let log = |(i, saved): (usize, &f32)| (1.0 + saved / intra(picture, i)).log2();
        Weights { columns, logs: saved.iter().enumerate().map(log).collect() }
    });
    Ok(weights.collect())
}

/// How much more the squared errors of each block count than those of one that no other picture
/// needs: the logarithms to base 2
pub struct Weights {
    columns: usize,
    logs: Vec<f32>,
}

impl Weights {
    /// The average in the whole picture
    pub fn mean(&self) -> f32 {
        self.logs.iter().sum::<f32>() / self.logs.len() as f32
    }

    /// The average in an area of luma samples
    pub fn log(&self, (x, y): (usize, usize), (w, h): (usize, usize)) -> f32 {
        let (first, last) = ((x / BLOCK, y / BLOCK), ((x + w - 1) / BLOCK, (y + h - 1) / BLOCK));
        let rows = self.logs.chunks(self.columns).take(last.1 + 1).skip(first.1);
        let sum: f32 = rows.flat_map(|row| &row[first.0..=last.0]).sum();
        sum / ((last.0 - first.0 + 1) * (last.1 - first.1 + 1)) as f32
    }
}

fn difference(source: &Plane, (x, y): (usize, usize), f: impl Fn(usize, usize) -> f32) -> f32 {
    let mut residual = Vec::with_capacity(AREA);
    for row in 0..BLOCK {
        let line = &source.row(y + row)[x..][..BLOCK];
        residual.extend(line.iter().enumerate().map(|(col, &v)| f32::from(v) - f(row, col)));
    }
    satd(&residual, BLOCK)
}

/// The least sum of transformed differences to simple intra predictions
fn intra_cost(source: &Plane, at @ (x, y): (usize, usize)) -> f32 {
    let value = |x: usize, y: usize| f32::from(source.row(y)[x]);
    let above: Option<[f32; BLOCK]> = (y > 0).then(|| std::array::from_fn(|i| value(x + i, y - 1)));
    let left: Option<[f32; BLOCK]> = (x > 0).then(|| std::array::from_fn(|i| value(x - 1, y + i)));
    let edges = above.iter().chain(&left).flatten();
    let count = edges.clone().count();
    let dc = if count > 0 { edges.sum::<f32>() / count as f32 } else { 128.0 };
    let mut best = difference(source, at, |_, _| dc);
    if let Some(above) = above {
        best = best.min(difference(source, at, |_, col| above[col]));
    }
    if let Some(left) = left {
        best = best.min(difference(source, at, |row, _| left[row]));
    }
    best
}

fn origin(source: &Plane, searches: &[(usize, Search)], at: (usize, usize), floor: f32) -> Origin {
    let intra = intra_cost(source, at) + 1.0;
    let mut best = Origin { intra, known: 0.0, from: Vec::new() };
    let mut least = intra;
    let mut consider = |cost: f32, from: &[(usize, Mv)]| {
        let cost = (cost - floor).max(0.0);
        if cost < least {
            least = cost;
            best.from = from.to_vec();
        }
    };
    let mut found = Vec::new();
    for (picture, search) in searches {
        let starts: Vec<Mv> = [[0; 2]].into_iter().chain(search.starts(at)).collect();
        let (_, mv) = search.block(at, (BLOCK, BLOCK), &starts);
        let (samples, stride) = search.reference.block(at, mv);
        let cost = difference(source, at, |row, col| f32::from(samples[row * stride + col]));
        consider(cost, &[(*picture, mv)]);
        found.push((*picture, mv, samples, stride));
    }
    if let [(a, a_mv, first, stride), (b, b_mv, second, _)] = found[..] {
        let average = |row: usize, col: usize| {
            let i = row * stride + col;
            (f32::from(first[i]) + f32::from(second[i])) / 2.0
        };
        consider(difference(source, at, average), &[(a, a_mv), (b, b_mv)]);
    }
    best.known = (1.0 - least / intra).max(0.0);
    best
}
