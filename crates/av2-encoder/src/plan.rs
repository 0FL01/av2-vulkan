//! Lets a device look at all blocks that a frame can have, before it is known what is around them.
//! What it finds leaves few choices to [`crate::analysis`].
use crate::analysis::{Area, Inter, Known, PARTITIONS, parts};
use crate::motion::{Mv, ReferenceBits, Vectors};
use crate::recon::Quantizers;
use crate::{Error, SUPERBLOCK};
use av2_bitstream::{BlockSize, Partition};
use av2_dsp::plane::Plane;
use av2_gpu::{PlanArea, PlanInput, PlanOutput, PlanPass};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Ways to divide an area whose costs exceed the least by up to this part of it are tried, because
/// the costs are only estimates.
const MARGIN: f32 = 0.05;

/// All areas that a superblock can be divided into
struct Areas {
    list: Vec<Area>,
    /// The area that each is a part of
    parents: Vec<usize>,
    /// The ways to divide each one, with the bits and the parts
    ways: Vec<Vec<(Partition, f32, Vec<usize>)>>,
    /// From small areas to large ones
    order: Vec<usize>,
}

impl Areas {
    fn get() -> &'static Self {
        static AREAS: OnceLock<Areas> = OnceLock::new();
        AREAS.get_or_init(Self::new)
    }

    fn new() -> Self {
        let (mut list, mut parents) = (vec![((0, 0), BlockSize::B64X64)], vec![0]);
        let mut ways = Vec::new();
        while ways.len() < list.len() {
            let parent = ways.len();
            let ((x, y), size) = list[parent];
            let mut index_of = |(offset, size): ((usize, usize), BlockSize)| {
                let area = ((x + offset.0, y + offset.1), size);
                list.iter().position(|known| *known == area).unwrap_or_else(|| {
                    list.push(area);
                    parents.push(parent);
                    list.len() - 1
                })
            };
            let ways_of_area = PARTITIONS.into_iter().filter_map(|(partition, bits)| {
                let parts = parts(size, partition)?;
                Some((partition, bits, parts.into_iter().map(&mut index_of).collect()))
            });
            ways.push(ways_of_area.collect());
        }
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by_key(|&i| list[i].1.width() * list[i].1.height());
        Self { list, parents, ways, order }
    }
}

/// What a device finds out about each superblock. `tip` is the interpolation of the frame.
pub fn superblocks(
    pass: &mut PlanPass,
    inter: &Inter,
    source: &[Plane; 3],
    bit_depth: u32,
    quant: &Quantizers,
    tip: Option<&[Plane; 3]>,
) -> Result<Vec<Known>, Error> {
    let areas = Areas::get();
    let list = areas.list.iter().zip(&areas.parents);
    let list = list.map(|(&(at, size), &parent)| PlanArea {
        at,
        size: (size.width(), size.height()),
        parent,
    });
    let list: Vec<_> = list.collect();
    let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
    let position = |i: usize| (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
    let planes = inter.sources.iter().map(|source| source.planes);
    let pictures = [&source[..]].into_iter().chain(planes).chain(tip.map(|tip| &tip[..]));
    let pictures: Vec<&[Plane]> = pictures.collect();
    let searches = || inter.sources.iter().map(|source| &source.search).chain(&inter.tip);
    let starts = (0..rows * columns).flat_map(|i| searches().map(move |s| s.starts(position(i))));
    let starts: Vec<[Mv; 2]> = starts.collect();

    let count = inter.sources.len();
    let is_past = |reference: usize| inter.sources[reference].distance > 0;
    let has_both = (1..count).any(|reference| is_past(reference) != is_past(0));
    let bits = ReferenceBits::new([[0, -1]; 2], count, has_both, inter.has_tip);
    let mut numbers = quant.numbers();
    for i in 0..count {
        numbers.single_bits[i] = bits.single(i);
        numbers.past[i] = if is_past(i) { 1.0 } else { 0.0 };
        for j in i + 1..count {
            numbers.pair_bits[i][j] = bits.pair([i, j]);
        }
    }
    numbers.tip_bits = bits.tip();
    let output = pass.run(&PlanInput {
        pictures: &pictures,
        has_tip: tip.is_some(),
        bit_depth,
        areas: &list,
        starts: &starts,
        numbers: &numbers,
        step: inter.step,
    })?;
    let single_costs: Vec<f32> = (0..count).map(|i| numbers.lambda_root * bits.single(i)).collect();
    let known = |i| known(areas, &output, i, position(i), &single_costs, quant.lambda);
    Ok((0..rows * columns).into_par_iter().map(known).collect())
}

/// What is known about a superblock. `single_costs` are those of each reference.
fn known(
    areas: &Areas,
    output: &PlanOutput,
    superblock: usize,
    (x, y): (usize, usize),
    single_costs: &[f32],
    lambda: f32,
) -> Known {
    let count = areas.list.len();
    let references = output.found.len() / output.pairs.len();
    let area = |i: usize| {
        let (at, size) = areas.list[i];
        ((x + at.0, y + at.1), size)
    };
    let mut known = Known::default();
    for i in 0..count {
        let (area, at) = (area(i), superblock * count + i);
        let found = &output.found[at * references..][..references];
        let with_bits = found.iter().zip(single_costs).map(|(f, bits)| (f.cost + bits, f.mv()));
        known.searches.insert(area, with_bits.collect());
        if let Some(tip) = found.get(single_costs.len()) {
            known.tips.insert(area, tip.mv());
        }
        if let Some((references, mvs)) = output.pairs[at].get() {
            let refs = references.map(|reference| reference as i8);
            known.pairs.insert((area, refs), Vectors { refs, mvs, warp: None });
        }
    }
    let costs = &output.costs[superblock * count..][..count];
    let least = |costs: &[f32; _]| costs.iter().copied().fold(f32::INFINITY, f32::min) + lambda;
    let mut costs: Vec<f32> = costs.iter().map(least).collect();
    for &i in &areas.order {
        let whole = (costs[i], Partition::None, 0.0);
        let divided = areas.ways[i].iter().map(|(partition, bits, parts)| {
            let cost = parts.iter().map(|&part| costs[part]).sum::<f32>() + lambda * bits;
            (cost, *partition, *bits)
        });
        let ways: Vec<_> = [whole].into_iter().chain(divided).collect();
        let best = *ways.iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("there is one");
        costs[i] = best.0;
        let good = ways.iter().filter(|way| way.0 <= best.0 * (1.0 + MARGIN));
        let good: Vec<Partition> = good.map(|way| way.1).collect();
        if good.len() == 1 {
            known.plans.insert(area(i), (best.1, best.2));
        } else {
            known.allowed.insert(area(i), good);
        }
    }
    known
}
