//! Lets a device look at all blocks that a frame can have, before it is known what is around them.
//! What it finds leaves few choices to [`crate::analysis`].
use crate::analysis::{Area, Inter, Known, PARTITIONS, parts};
use crate::motion::{Mv, ReferenceBits, Vectors};
use crate::recon::Quantizers;
use crate::stages::stage;
use crate::trial::{Estimate, Planned, Shape, Trials};
use crate::{Error, Original, Passes, SUPERBLOCK, lock};
use av2_bitstream::ref_frame::TIP;
use av2_bitstream::{BlockSize, Partition};
use av2_dsp::plane::Plane;
use av2_gpu::{
    INTRA_MODES, NO_MOTION, PLAN_PARTS, PlanArea, PlanGoal, PlanInput, PlanNumbers, PlanOutput,
    PlanPicture, PlanTip, UNKNOWN,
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
/// A superblock is still if its error without movement is worth fewer bits than this.
const STILL_BITS: f32 = 160.0;
/// Intra modes are good in an area if they cost less than this times the cost of motion.
const NEAR_INTRA: f32 = 1.1;
/// Intra modes are tried in inter frames if their cost exceeds that of motion by up to this part of
/// it.
const INTRA_MARGIN: f32 = 0.35;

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

/// The side of the blocks of [`small_blocks`]
pub const SMALL: usize = 16;

/// Searches each block of 16x16 samples in other pictures. Returns what the device found, and the
/// index of each block in [`PlanOutput::pairs`] and the like. New vectors are multiples of `step`.
pub fn small_blocks(
    device: &Passes,
    source: &Original,
    references: &[&Original],
    (lambda_root, step): (f32, i32),
    bit_depth: u32,
    goal: PlanGoal,
) -> Result<(PlanOutput, Vec<usize>), Error> {
    const IN_ROW: usize = SUPERBLOCK / SMALL;
    let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
    let parts = (0..IN_ROW * IN_ROW).map(|i| PlanArea {
        at: (i % IN_ROW * SMALL, i / IN_ROW * SMALL),
        size: (SMALL, SMALL),
        parent: 0,
    });
    let whole = PlanArea { at: (0, 0), size: (SUPERBLOCK, SUPERBLOCK), parent: 0 };
    let areas: Vec<PlanArea> = std::iter::once(whole).chain(parts).collect();
    let pictures = [source].into_iter().chain(references.iter().copied());
    let pictures = pictures.map(|picture| PlanPicture { planes: &picture.planes, id: picture.id });
    let others: Vec<&Plane> = references.iter().map(|reference| &reference[0]).collect();
    let fixed = fixed_cells(&source[0], &others);
    let output = lock(&device.prepare).run(&PlanInput {
        pictures: &pictures.collect::<Vec<_>>(),
        decoded: None,
        tip: None,
        bit_depth,
        areas: &areas,
        numbers: &PlanNumbers { lambda_root, ..Default::default() },
        step,
        goal,
        fixed: Some(&fixed),
    })?;
    let name = match goal {
        PlanGoal::Denoise => "0b device: denoise",
        _ => "0b device: importance",
    };
    if let Some(times) = &output.times {
        crate::stages::add(name, times.iter().sum());
    }
    let blocks = (0..rows * IN_ROW).flat_map(|y| (0..columns * IN_ROW).map(move |x| (x, y)));
    let index = |(x, y): (usize, usize)| {
        let superblock = y / IN_ROW * columns + x / IN_ROW;
        superblock * areas.len() + 1 + y % IN_ROW * IN_ROW + x % IN_ROW
    };
    Ok((output, blocks.map(index).collect()))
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

/// How many ways to divide a square are tried on the device, by its size: 16, 32 and 64 samples
const WAYS: [usize; 3] = [2, 3, 3];

/// Ways that seem to cost more than this times the best are not tried.
const MOST_LOSS: f32 = 1.03;

/// The modes of a key frame on a device: the estimates are much better next to samples that are about
/// like decoded ones. So this first decodes blocks of 32x32 samples with DC prediction, which is as
/// good as a better plan for this.
pub fn about_decoded(
    device: &Passes,
    source: &[Plane; 3],
    bit_depth: u32,
    numbers: &PlanNumbers,
) -> Result<[Plane; 3], Error> {
    let areas = &Areas::get().list;
    let trials = Trials { pass: &device.modes, source, around: source, bit_depth, numbers, areas };
    let is_square = |&i: &usize| {
        let ((x, y), size) = areas[i];
        size == BlockSize::B32X32 && x % 32 == 0 && y % 32 == 0
    };
    let squares: Vec<usize> = (0..areas.len()).filter(is_square).collect();
    stage("3k decode roughly", || trials.decode(&squares, DC))
}

/// IntraJointMode of DC
const DC: u8 = 0;

/// Chooses the modes and the division of all superblocks of a key frame on a device.
pub fn key_superblocks(
    device: &Passes,
    source: &[Plane; 3],
    bit_depth: u32,
    quant: &Quantizers,
) -> Result<Vec<Known>, Error> {
    let (areas, lambda) = (Areas::get(), quant.lambda);
    let numbers = quant.numbers();
    let decoded = about_decoded(device, source, bit_depth, &numbers)?;
    let input = PlanInput {
        pictures: &[PlanPicture { planes: source, id: 0 }],
        decoded: Some(&decoded),
        tip: None,
        bit_depth,
        areas: &list(areas),
        numbers: &numbers,
        step: 1,
        goal: PlanGoal::Frame,
        fixed: None,
    };
    let output = stage("3k key: intra costs", || device.plan().run(&input))?;
    let count = areas.list.len();
    let limits = vec![MOST_LOSS; count];
    let shape = |costs: &[[[f32; 2]; INTRA_MODES]]| {
        let costs = costs.iter().map(|costs| intra_cost(costs, lambda)).collect();
        shape(areas, costs, &limits, lambda, WAYS)
    };
    let shapes: Vec<Shape> = output.intra_costs.par_chunks(count).map(shape).collect();
    let trials = Trials {
        pass: &device.modes,
        source,
        around: &decoded,
        bit_depth,
        numbers: &numbers,
        areas: &areas.list,
    };
    let estimates = vec![Estimate { motion: NO_MOTION, chroma: Some(0.0) }; count * shapes.len()];
    let planned = stage("3k key: trials", || trials.plan(&shapes, &estimates, lambda))?;
    Ok(planned.into_iter().map(Known::planned).collect())
}

/// The most ways to divide an area that are kept
const MOST_KEPT: usize = 3;

/// A way to divide an area by its estimated cost
#[derive(Clone, Copy, Default)]
struct Division {
    cost: f32,
    /// 0 for the whole area, or 1 and more for those of [`Areas::ways`]
    way: u8,
    /// The number of the way for each part
    parts: [u8; 4],
}

/// The best ways so far, the best first
#[derive(Clone, Copy, Default)]
struct Divisions {
    list: [Division; MOST_KEPT],
    count: usize,
}

impl Divisions {
    fn get(&self) -> &[Division] {
        &self.list[..self.count]
    }

    /// Adds a way if it is one of the best `most`.
    fn add(&mut self, division: Division, most: usize) {
        let at = self.get().partition_point(|known| known.cost <= division.cost);
        if at < most {
            self.count = most.min(self.count + 1);
            self.list[at..self.count].rotate_right(1);
            self.list[at] = division;
        }
    }
}

/// The best ways to divide a superblock by the estimated costs of its areas. Squares of 16, 32 and
/// 64 samples have as many as `ways` says, if their costs are not above `limits` times the least.
fn shape(areas: &Areas, costs: Vec<f32>, limits: &[f32], lambda: f32, ways: [usize; 3]) -> Shape {
    let ways_of = |i: usize| match areas.list[i].1 {
        BlockSize::B16X16 => Some(ways[0]),
        BlockSize::B32X32 => Some(ways[1]),
        BlockSize::B64X64 => Some(ways[2]),
        _ => None,
    };
    let most = ways.into_iter().max().unwrap_or(1).min(MOST_KEPT);
    let mut lists = vec![Divisions::default(); costs.len()];
    for &i in &areas.order {
        // Where only the best way is allowed, its parts have only their best ones.
        let most = if limits[i] > 1.0 { most } else { 1 };
        let mut list = Divisions::default();
        list.add(Division { cost: costs[i], ..Division::default() }, MOST_KEPT);
        for (way, (_, bits, parts)) in (1..).zip(&areas.ways[i]) {
            // Most are worse even with the best way for each part.
            let least = parts.iter().map(|&part| lists[part].list[0].cost);
            if least.fold(lambda * bits, |sum, cost| sum + cost) > limits[i] * list.list[0].cost {
                continue;
            }
            // The best combinations of the ways of its parts
            let mut sums = Divisions::default();
            sums.add(Division { cost: lambda * bits, way, parts: [0; 4] }, 1);
            for (k, &part) in parts.iter().enumerate() {
                // Those of squares are compared for each square.
                let count = if ways_of(part).is_some() { 1 } else { most };
                let mut next = Divisions::default();
                for sum in sums.get() {
                    for (number, division) in (0..).zip(lists[part].get()).take(count) {
                        let mut sum = *sum;
                        sum.cost += division.cost;
                        sum.parts[k] = number;
                        next.add(sum, most);
                    }
                }
                sums = next;
            }
            sums.get().iter().for_each(|sum| list.add(*sum, MOST_KEPT));
        }
        let limit = limits[i] * list.list[0].cost;
        let good = list.get().iter().take_while(|division| division.cost <= limit).count();
        list.count = good.clamp(1, ways_of(i).unwrap_or(most).min(most));
        lists[i] = list;
    }
    shape_of(areas, &lists, &|i| ways_of(i).is_some(), 0, None)
}

/// The shape of an area with one of its ways, or with all of them if it is a square
fn shape_of(
    areas: &Areas,
    lists: &[Divisions],
    is_square: &impl Fn(usize) -> bool,
    i: usize,
    way: Option<usize>,
) -> Shape {
    let Some(way) = way.filter(|_| !is_square(i)) else {
        let ways = 0..lists[i].count;
        let mut ways: Vec<Shape> =
            ways.map(|way| one_shape(areas, lists, is_square, i, way)).collect();
        return if ways.len() == 1 { ways.remove(0) } else { Shape::Best(ways) };
    };
    one_shape(areas, lists, is_square, i, way)
}

fn one_shape(
    areas: &Areas,
    lists: &[Divisions],
    is_square: &impl Fn(usize) -> bool,
    i: usize,
    way: usize,
) -> Shape {
    let division = &lists[i].list[way];
    let Some(way) = usize::from(division.way).checked_sub(1) else { return Shape::Block(i) };
    let (partition, bits, parts) = &areas.ways[i][way];
    let part =
        |(&part, &way): (&usize, &u8)| shape_of(areas, lists, is_square, part, Some(way.into()));
    Shape::Parts(*partition, *bits, parts.iter().zip(&division.parts).map(part).collect())
}

/// The squared error of 8x8 samples of two sources, up to which they are the same
const FIXED: i32 = 128;

/// Where nothing moves between the source and those of the references, as in [`PlanInput::fixed`]
fn fixed_cells(source: &Plane, others: &[&Plane]) -> Vec<u64> {
    let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
    let count = others.len();
    let mut cells = vec![0u64; rows * columns * count];
    // In this form compilers find the instructions that multiply and add.
    let squares = |a: &[u16; 8], b: &[u16; 8]| -> i32 {
        let difference = |i: usize| i32::from(a[i].wrapping_sub(b[i]) as i16);
        (0..8).map(|i| difference(i) * difference(i)).sum()
    };
    cells.par_chunks_mut(columns * count).enumerate().for_each(|(row, cells)| {
        for (reference, other) in others.iter().enumerate() {
            for y in 0..SUPERBLOCK / 8 {
                let a: [&[[u16; 8]]; 8] =
                    std::array::from_fn(|i| source.row(row * SUPERBLOCK + 8 * y + i).as_chunks().0);
                let b: [&[[u16; 8]]; 8] =
                    std::array::from_fn(|i| other.row(row * SUPERBLOCK + 8 * y + i).as_chunks().0);
                for x in 0..columns * 8 {
                    let error = |lines: std::ops::Range<usize>| -> i32 {
                        lines.map(|i| squares(&a[i][x], &b[i][x])).sum()
                    };
                    // Most of those that differ do so at once.
                    let first = error(0..2);
                    let is_fixed = first <= FIXED && first + error(2..8) <= FIXED;
                    cells[x / 8 * count + reference] |= u64::from(is_fixed) << (8 * y + x % 8);
                }
            }
        }
    });
    cells
}

/// What a device finds out about each superblock. Also returns about the squared errors of luma if the
/// frame was only an interpolation, if it has one.
pub fn superblocks(
    device: &Passes,
    inter: &Inter,
    source: &[Plane; 3],
    bit_depth: u32,
    quant: &Quantizers,
) -> Result<(Vec<Known>, Option<f32>), Error> {
    let areas = Areas::get();
    let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
    let references =
        inter.sources.iter().map(|source| PlanPicture { planes: source.planes, id: source.id });
    let own = PlanPicture { planes: source, id: 0 };
    let pictures: Vec<PlanPicture> = [own].into_iter().chain(references).collect();
    let tip_vectors: Vec<[Mv; 2]> = if inter.has_tip {
        let (columns, rows) = (source[0].width / 8, source[0].height / 8);
        let blocks = (0..rows * columns).map(|i| (i / columns * 2, i % columns * 2));
        blocks.map(|at| inter.candidates.tip_mvs(at, [0; 2])).collect()
    } else {
        Vec::new()
    };
    let tip = PlanTip { references: inter.closest, vectors: &tip_vectors };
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
    numbers.still_bits = STILL_BITS;
    numbers.closest = inter.closest.map(|reference| reference as i32);
    let others: Vec<&Plane> = inter.sources.iter().map(|other| &other.source[0]).collect();
    let fixed = stage("3 fixed", || fixed_cells(&source[0], &others));
    let output = stage("3a plan inter: device", || {
        device.plan().run(&PlanInput {
            pictures: &pictures,
            decoded: None,
            tip: inter.has_tip.then_some(tip),
            bit_depth,
            areas: &list(areas),
            numbers: &numbers,
            step: inter.step,
            goal: PlanGoal::Frame,
            fixed: Some(&fixed),
        })
    })?;
    for (name, time) in PLAN_PARTS.into_iter().zip(output.times.into_iter().flatten()) {
        crate::stages::add(name, time);
    }
    crate::stages::add("3c host: prepare", output.host_time);
    let single_costs: Vec<f32> = (0..count).map(|i| numbers.lambda_root * bits.single(i)).collect();
    let lambda = quant.lambda;
    let count = areas.list.len();
    let still = |i: usize| {
        let zero = [0; 2];
        output.still(i).map(|reference| match reference < inter.sources.len() {
            true => Vectors::single(reference, zero),
            false => Vectors { refs: [TIP, -1], mvs: [zero; 2], warp: None },
        })
    };
    let estimate = |(motion, intra): (&[f32; 6], &[[f32; 2]; INTRA_MODES])| {
        let (motion, intra_cost) = (least_motion(motion), intra_cost(intra, lambda));
        let chroma = intra.iter().map(|costs| costs[1]).fold(f32::INFINITY, f32::min);
        let is_worth_it = intra_cost <= motion * (1.0 + INTRA_MARGIN);
        let motion = if motion < UNKNOWN { motion + lambda } else { NO_MOTION };
        (intra_cost, Estimate { motion, chroma: is_worth_it.then_some(chroma) })
    };
    let mut estimates = vec![Estimate { motion: 0.0, chroma: None }; rows * columns * count];
    let shape = |(i, estimates): (usize, &mut [Estimate])| {
        if output.still(i).is_some() {
            return Shape::Block(0);
        }
        let range = i * count..(i + 1) * count;
        let costs = output.costs[range.clone()].iter().zip(&output.intra_costs[range]);
        let intra = estimates.iter_mut().zip(costs).map(|(out, costs)| {
            let (intra, estimate) = estimate(costs);
            *out = estimate;
            intra
        });
        let intra: Vec<f32> = intra.collect();
        inter_shape(areas, estimates, &intra, lambda)
    };
    let shapes: Vec<Shape> = estimates.par_chunks_mut(count).enumerate().map(shape).collect();
    let trials = Trials {
        pass: &device.modes,
        source,
        around: source,
        bit_depth,
        numbers: &numbers,
        areas: &areas.list,
    };
    let planned = stage("3d trials", || trials.plan(&shapes, &estimates, lambda))?;
    let position = |i: usize| (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
    let known = |(i, planned)| match still(i) {
        Some(still) => Known::still(still, planned),
        None => known(areas, &output, i, position(i), &single_costs, planned),
    };
    let known = planned.into_par_iter().enumerate().map(known).collect();
    let references = output.found.len() / output.pairs.len();
    // The interpolation is the last reference, and the whole superblock the first area.
    let errors = output.found[..].iter().skip(references - 1).step_by(references * count);
    let tip_error = errors.map(|found| found.error).sum();
    Ok((known, inter.has_tip.then_some(tip_error)))
}

/// The ways to divide a superblock of an inter frame that are worth a trial. `intra` are the
/// estimated costs with intra modes.
fn inter_shape(areas: &Areas, estimates: &[Estimate], intra: &[f32], lambda: f32) -> Shape {
    let least = estimates.iter().zip(intra).map(|(estimate, intra)| estimate.motion.min(*intra));
    let near = estimates.iter().zip(intra).map(|(e, intra)| *intra < NEAR_INTRA * e.motion);
    let mut near: Vec<bool> = near.collect();
    for &i in &areas.order {
        let mut parts = areas.ways[i].iter().flat_map(|(_, _, parts)| parts);
        near[i] = near[i] || parts.any(|&part| near[part]);
    }
    let limit = |near| if near { 1.0 + MARGIN } else { 1.0 };
    let limits: Vec<f32> = near.into_iter().map(limit).collect();
    shape(areas, least.collect(), &limits, lambda, WAYS)
}

fn least_motion(&[a, b, c, d, e, f]: &[f32; 6]) -> f32 {
    let [a, b, c] = least([a, b, c], &[d, e, f]);
    a.min(b).min(c)
}

/// What is known about a superblock. `single_costs` are those of each reference.
fn known(
    areas: &Areas,
    output: &PlanOutput,
    superblock: usize,
    (x, y): (usize, usize),
    single_costs: &[f32],
    planned: Planned,
) -> Known {
    let count = areas.list.len();
    let references = output.found.len() / output.pairs.len();
    let costs = &output.costs[superblock * count..][..count];
    let mut known = Known::planned(planned.clone());
    known.has_plan = true;
    let mut waiting = vec![&planned];
    while let Some(planned) = waiting.pop() {
        let area = match planned {
            Planned::Parts(_, _, _, parts) | Planned::Best(_, parts) => {
                waiting.extend(parts);
                continue;
            }
            Planned::Block(area, _, _, true) => *area,
            Planned::Block(..) => continue,
        };
        let inside = ((area.0.0 - x, area.0.1 - y), area.1);
        let i = areas.list.iter().position(|area| *area == inside).expect("one of them");
        let at = superblock * count + i;
        let motion = least_motion(&costs[i]);
        known.kinds.insert(area, costs[i].map(|cost| cost <= motion));
        let found = &output.found[at * references..][..references];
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
