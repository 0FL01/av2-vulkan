//! Lets a device look at all blocks that a frame can have, before it is known what is around them.
//! What it finds leaves few choices to [`crate::analysis`].
use crate::analysis::{Area, Inter, Known, PARTITIONS, parts};
use crate::motion::{Mv, ReferenceBits, Search, Vectors};
use crate::recon::Quantizers;
use crate::stages::stage;
use crate::trial::{Schedule, Shape};
use crate::{Error, Passes, SUPERBLOCK, lock};
use av2_bitstream::{BlockSize, Partition};
use av2_dsp::plane::Plane;
use av2_gpu::{
    INTRA_MODES, PLAN_PARTS, PlanArea, PlanInput, PlanNumbers, PlanOutput, TrialInput, UNKNOWN,
};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Ways to divide an area whose costs exceed the least by up to this part of it are tried, if intra
/// modes are good in it: their estimates are less exact because they do not know the decoded samples
/// around an area. For motion alone, the best way saves a third of the work for 0.2% more data.
const MARGIN: f32 = 0.05;
/// Areas are not divided if their squared error is worth fewer bits than this, because motion of
/// parts removes only a part of the error.
const DIVIDED_BITS: f32 = 160.0;
/// How many ways to divide an area are tried at most
const DIVISIONS: usize = 2;
/// Intra modes are good in an area if they cost less than this times the cost of motion. Then motion
/// is not tried in it, because nine of ten such areas have intra modes at the end.
const NEAR_INTRA: f32 = 1.1;
/// Intra modes are tried in inter frames if their cost exceeds that of motion by up to this part of
/// it.
const INTRA_MARGIN: f32 = 0.6;

/// Squares up to this size can be divided into three parts, and none into four. In inter frames the
/// device needs a third less time for the remaining areas, for 0.6% more data. Key frames need no more
/// data, because they can compare the remaining ways better.
const LARGEST_THREE: usize = 32;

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
            let is_worth_it = |partition: Partition| match partition {
                Partition::Horz | Partition::Vert => true,
                Partition::Horz3 | Partition::Vert3 => {
                    size.width().max(size.height()) <= LARGEST_THREE
                }
                _ => false,
            };
            let ways_of_area = PARTITIONS.into_iter().filter_map(|(partition, bits)| {
                let parts = parts(size, partition).filter(|_| is_worth_it(partition))?;
                Some((partition, bits, parts.into_iter().map(&mut index_of).collect()))
            });
            ways.push(ways_of_area.collect());
        }
        let mut order: Vec<usize> = (0..list.len()).collect();
        order.sort_by_key(|&i| list[i].1.width() * list[i].1.height());
        Self { list, parents, ways, order }
    }
}

/// About how many bits the modes of an intra block take
const INTRA_BITS: f32 = 14.0;

/// The areas for a device
fn list(areas: &Areas) -> Vec<PlanArea> {
    let list = areas.list.iter().zip(&areas.parents);
    let area = |(&(at, size), &parent): (&Area, &usize)| {
        let size: BlockSize = size;
        PlanArea { at, size: (size.width(), size.height()), parent }
    };
    list.map(area).collect()
}

/// A vector for each block of 16x16 samples, for each search. `references` are the pictures of these.
pub fn vectors(
    device: &Passes,
    source: &Plane,
    searches: &[Search],
    references: &[&Plane],
    bit_depth: u32,
) -> Result<Vec<Vec<Mv>>, Error> {
    const BLOCK: usize = 16;
    const IN_ROW: usize = SUPERBLOCK / BLOCK;
    let Some(search) = searches.first() else { return Ok(Vec::new()) };
    let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
    let parts = (0..IN_ROW * IN_ROW).map(|i| PlanArea {
        at: (i % IN_ROW * BLOCK, i / IN_ROW * BLOCK),
        size: (BLOCK, BLOCK),
        parent: 0,
    });
    let whole = PlanArea { at: (0, 0), size: (SUPERBLOCK, SUPERBLOCK), parent: 0 };
    let areas: Vec<PlanArea> = std::iter::once(whole).chain(parts).collect();
    let starts = |i: usize| {
        let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
        searches.iter().map(move |search| search.starts(at))
    };
    let pictures = [source].into_iter().chain(references.iter().copied());
    let output = device.plan().run(&PlanInput {
        pictures: &pictures.map(std::slice::from_ref).collect::<Vec<_>>(),
        decoded: None,
        has_tip: false,
        bit_depth,
        areas: &areas,
        starts: &(0..rows * columns).flat_map(starts).collect::<Vec<_>>(),
        numbers: &PlanNumbers { lambda_root: search.lambda, ..Default::default() },
        step: search.step,
        only_vectors: true,
    })?;
    let vectors = |reference: usize| {
        let blocks = (0..rows * IN_ROW).flat_map(|y| (0..columns * IN_ROW).map(move |x| (x, y)));
        let vector = |(x, y): (usize, usize)| {
            let superblock = y / IN_ROW * columns + x / IN_ROW;
            let area = 1 + y % IN_ROW * IN_ROW + x % IN_ROW;
            output.found[(superblock * areas.len() + area) * searches.len() + reference].mv()
        };
        blocks.map(vector).collect()
    };
    Ok((0..searches.len()).map(vectors).collect())
}

/// The least of each. This is much faster than one after the other.
fn least<const N: usize>(a: [f32; N], b: &[f32; N]) -> [f32; N] {
    std::array::from_fn(|i| if b[i] < a[i] { b[i] } else { a[i] })
}

/// The least cost of an area with intra modes
fn intra_cost(costs: &[[f32; 2]; INTRA_MODES], lambda: f32) -> f32 {
    let [luma, chroma] = costs.iter().fold([f32::INFINITY; 2], least);
    luma + chroma + INTRA_BITS * lambda
}

/// How many ways to divide a square are tried on the device for key frames, by its size: 16, 32 and
/// 64 samples
const WAYS: [usize; 3] = [2, 3, 3];

/// Ways that seem to cost more than this times the best are not tried.
const MOST_LOSS: f32 = 1.03;

/// Chooses the modes and the division of all superblocks of a key frame on a device.
pub fn key_superblocks(
    device: &Passes,
    source: &[Plane; 3],
    bit_depth: u32,
    quant: &Quantizers,
) -> Result<Vec<Known>, Error> {
    let areas = Areas::get();
    let list = list(areas);
    let numbers = quant.numbers();
    let mut decoded: Option<[Plane; 3]> = None;
    // The estimates are much better with decoded samples around the areas. The first ones find an
    // approximation of these.
    loop {
        let input = PlanInput {
            pictures: &[source],
            decoded: decoded.as_ref().map(|planes| &planes[..]),
            has_tip: false,
            bit_depth,
            areas: &list,
            starts: &[],
            numbers: &numbers,
            step: 1,
            only_vectors: false,
        };
        let output = stage("3k key: intra costs", || device.plan().run(&input))?;
        let ways = if decoded.is_some() { WAYS } else { [1; 3] };
        let shape = |costs: &[[[f32; 2]; INTRA_MODES]]| {
            let only = |costs| decoded.is_none().then(|| basic_mode(costs));
            let modes: Vec<Option<u8>> = costs.iter().map(only).collect();
            let costs = costs.iter().map(|costs| intra_cost(costs, quant.lambda)).collect();
            shape(areas, costs, &modes, quant.lambda, ways)
        };
        let shapes: Vec<Shape> =
            output.intra_costs.par_chunks(areas.list.len()).map(shape).collect();
        let schedule = stage("3k key: schedule", || Schedule::new(source, &shapes));
        let input = TrialInput {
            source,
            bit_depth,
            numbers: &numbers,
            blocks: &schedule.blocks,
            nodes: &schedule.nodes,
            ways: &schedule.ways,
            items: &schedule.items,
            pairs: &schedule.pairs,
            steps: &schedule.steps,
            places: schedule.places,
        };
        let output = stage("3k key: trials", || lock(&device.trial).run(&input))?;
        if decoded.is_some() {
            return Ok(schedule
                .planned(&output, quant.lambda)
                .into_iter()
                .map(Known::planned)
                .collect());
        }
        decoded = Some(output.decoded);
    }
}

/// The best mode of those without an angle, as IntraJointMode
fn basic_mode(costs: &[[f32; 2]; INTRA_MODES]) -> u8 {
    const MODES: [usize; 5] = [0, 9, 10, 11, 12];
    let order = (0..).zip(MODES).min_by(|a, b| costs[a.1][0].total_cmp(&costs[b.1][0]));
    order.map_or(0, |(joint_mode, _)| joint_mode)
}

/// A way to divide an area by its estimated cost, with the number of the way for each part
struct Division {
    cost: f32,
    partition: Partition,
    bits: f32,
    parts: Vec<(usize, usize)>,
}

/// The best ways to divide a superblock by the estimated costs of its areas. Squares of 16, 32 and
/// 64 samples have as many as `ways` says.
fn shape(
    areas: &Areas,
    costs: Vec<f32>,
    modes: &[Option<u8>],
    lambda: f32,
    ways: [usize; 3],
) -> Shape {
    let ways_of = |i: usize| match areas.list[i].1 {
        BlockSize::B16X16 => Some(ways[0]),
        BlockSize::B32X32 => Some(ways[1]),
        BlockSize::B64X64 => Some(ways[2]),
        _ => None,
    };
    let most = ways.into_iter().max().unwrap_or(1);
    let mut lists: Vec<Vec<Division>> = costs.iter().map(|_| Vec::new()).collect();
    for &i in &areas.order {
        let whole =
            Division { cost: costs[i], partition: Partition::None, bits: 0.0, parts: Vec::new() };
        let mut list = vec![whole];
        for (partition, bits, parts) in &areas.ways[i] {
            // The best combinations of the ways of its parts
            let mut sums = vec![(lambda * bits, Vec::new())];
            for &part in parts {
                // Those of squares are compared for each square.
                let count = if ways_of(part).is_some() { 1 } else { most };
                let choices = || lists[part].iter().take(count).enumerate();
                let with_part = |(cost, chosen): &(f32, Vec<(usize, usize)>)| {
                    let (cost, chosen) = (*cost, chosen.clone());
                    choices().map(move |(way, division)| {
                        let mut chosen = chosen.clone();
                        chosen.push((part, way));
                        (cost + division.cost, chosen)
                    })
                };
                let mut next: Vec<_> = sums.iter().flat_map(with_part).collect();
                next.sort_by(|a, b| a.0.total_cmp(&b.0));
                next.truncate(most);
                sums = next;
            }
            let division =
                |(cost, parts)| Division { cost, partition: *partition, bits: *bits, parts };
            list.extend(sums.into_iter().map(division));
        }
        list.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        let limit = MOST_LOSS * list[0].cost;
        list.retain(|division| division.cost <= limit);
        list.truncate(ways_of(i).unwrap_or(most));
        lists[i] = list;
    }
    fn best(
        lists: &[Vec<Division>],
        modes: &[Option<u8>],
        is_square: &impl Fn(usize) -> bool,
        i: usize,
    ) -> Shape {
        Shape::Best((0..lists[i].len()).map(|way| one(lists, modes, is_square, i, way)).collect())
    }
    fn one(
        lists: &[Vec<Division>],
        modes: &[Option<u8>],
        is_square: &impl Fn(usize) -> bool,
        i: usize,
        way: usize,
    ) -> Shape {
        let Division { partition, bits, parts, .. } = &lists[i][way];
        let part = |&(part, way): &(usize, usize)| {
            if is_square(part) {
                best(lists, modes, is_square, part)
            } else {
                one(lists, modes, is_square, part, way)
            }
        };
        match partition {
            Partition::None => Shape::Block(modes[i]),
            partition => Shape::Parts(*partition, *bits, parts.iter().map(part).collect()),
        }
    }
    best(&lists, modes, &|i| ways_of(i).is_some(), 0)
}

/// What a device finds out about each superblock. `tip` is the interpolation of the frame.
pub fn superblocks(
    device: &Passes,
    inter: &Inter,
    source: &[Plane; 3],
    bit_depth: u32,
    quant: &Quantizers,
    tip: Option<&[Plane; 3]>,
) -> Result<Vec<Known>, Error> {
    let areas = Areas::get();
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
    (numbers.intra_bits, numbers.intra_most) = (INTRA_BITS, 1.0 + INTRA_MARGIN);
    numbers.divided_bits = DIVIDED_BITS;
    let output = stage("3a plan inter: device", || {
        device.plan().run(&PlanInput {
            pictures: &pictures,
            decoded: None,
            has_tip: tip.is_some(),
            bit_depth,
            areas: &list(areas),
            starts: &starts,
            numbers: &numbers,
            step: inter.step,
            only_vectors: false,
        })
    })?;
    for (name, time) in PLAN_PARTS.into_iter().zip(output.times.into_iter().flatten()) {
        crate::stages::add(name, time);
    }
    crate::stages::add("3c host: prepare", output.host_time);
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
    known.has_plan = true;
    let costs = &output.costs[superblock * count..][..count];
    let intra = &output.intra_costs[superblock * count..][..count];
    let least_motion = |&[a, b, c, d, e, f]: &[f32; 6]| {
        let [a, b, c] = least([a, b, c], &[d, e, f]);
        a.min(b).min(c)
    };
    let of_areas = costs.iter().zip(intra).map(|(costs, intra)| {
        let (motion, intra) = (least_motion(costs), intra_cost(intra, lambda));
        // Source samples around a block predict it better than decoded ones, which makes up for the
        // modes that the device does not know.
        ((motion + lambda).min(intra), intra < NEAR_INTRA * motion)
    });
    let costs_of_ways = best_costs(areas, of_areas.collect(), lambda);
    // The areas that these ways lead to
    let mut is_known = vec![false; count];
    let mut waiting = vec![0];
    while let Some(i) = waiting.pop() {
        if std::mem::replace(&mut is_known[i], true) {
            continue;
        }
        let ways = good_ways(areas, &costs_of_ways, i, lambda);
        let parts = |(partition, _): &(Partition, f32)| {
            let way = areas.ways[i].iter().find(|way| way.0 == *partition);
            way.map_or(&[][..], |(_, _, parts)| parts)
        };
        waiting.extend(ways.iter().flat_map(parts));
        let (area, at) = (area(i), superblock * count + i);
        match ways[..] {
            [way] => drop(known.plans.insert(area, way)),
            _ => drop(known.allowed.insert(area, ways.iter().map(|way| way.0).collect())),
        }
        let motion = least_motion(&costs[i]);
        let intra = intra_cost(&intra[i], lambda);
        if intra > motion * (1.0 + INTRA_MARGIN) {
            known.never_intra.insert(area);
        } else if intra < motion * NEAR_INTRA {
            known.only_intra.insert(area);
        }
        if motion < UNKNOWN {
            known.kinds.insert(area, costs[i].map(|cost| cost <= motion));
        }
        let found = &output.found[at * references..][..references];
        if found.iter().all(|found| found.cost >= UNKNOWN) {
            continue;
        }
        let with_bits = found.iter().zip(single_costs).map(|(f, bits)| (f.cost + bits, f.mv()));
        known.searches.insert(area, with_bits.collect());
        if let Some(tip) = found.get(single_costs.len()) {
            known.tips.insert(area, tip.mv());
        }
        for warp in &output.warps[at] {
            if warp.reference >= 0 {
                let [x, y] = warp.moved;
                known.warps.insert((area, warp.reference as usize), (warp.model, [y, x]));
            }
        }
        if let Some((references, mvs)) = output.pairs[at].get() {
            let refs = references.map(|reference| reference as i8);
            known.pairs.insert((area, refs), Vectors { refs, mvs, warp: None });
        }
    }
    known
}

/// What a whole area costs, the least cost if it can be divided, and whether intra modes are good in
/// it or in one of its parts
struct AreaCost {
    whole: f32,
    best: f32,
    near_intra: bool,
}

/// The cost of each way to divide an area, from the best costs of the parts
fn costs_of_ways<'a>(
    areas: &'a Areas,
    costs: &'a [AreaCost],
    i: usize,
    lambda: f32,
) -> impl Iterator<Item = (f32, Partition, f32)> + 'a {
    areas.ways[i].iter().map(move |(partition, bits, parts)| {
        let cost = parts.iter().map(|&part| costs[part].best).sum::<f32>() + lambda * bits;
        (cost, *partition, *bits)
    })
}

/// Finds the least costs of all areas from those of whole areas and whether intra modes are good in
/// them.
fn best_costs(areas: &Areas, wholes: Vec<(f32, bool)>, lambda: f32) -> Vec<AreaCost> {
    let cost = |(whole, near_intra)| AreaCost { whole, best: whole, near_intra };
    let mut costs: Vec<AreaCost> = wholes.into_iter().map(cost).collect();
    for &i in &areas.order {
        let divided = costs_of_ways(areas, &costs, i, lambda).map(|way| way.0);
        let best = divided.fold(costs[i].whole, f32::min);
        let mut parts = areas.ways[i].iter().flat_map(|(_, _, parts)| parts);
        let near_intra = costs[i].near_intra || parts.any(|&part| costs[part].near_intra);
        (costs[i].best, costs[i].near_intra) = (best, near_intra);
    }
    costs
}

/// Good ways to divide an area, with their bits. The best comes first, then others that divide the
/// area, and at last the whole if it is good.
fn good_ways(areas: &Areas, costs: &[AreaCost], i: usize, lambda: f32) -> Vec<(Partition, f32)> {
    let whole = (costs[i].whole, Partition::None, 0.0);
    let most = costs[i].best * if costs[i].near_intra { 1.0 + MARGIN } else { 1.0 };
    let ways = [whole].into_iter().chain(costs_of_ways(areas, costs, i, lambda));
    let mut ways: Vec<_> = ways.filter(|way| way.0 <= most).collect();
    ways.sort_by(|a, b| a.0.total_cmp(&b.0));
    let good = ways.iter().map(|way| (way.1, way.2));
    let (whole, divided): (Vec<_>, Vec<_>) = good.partition(|way| way.0 == Partition::None);
    divided.into_iter().take(DIVISIONS).chain(whole).collect()
}
