//! Lets a device compare intra modes for the ways to divide superblocks that seem good, next to a
//! picture that is about like the decoded one. This leaves few modes and ways to compare exactly.
use crate::analysis::{Area, Chroma, mode_and_angle, site};
use crate::{Error, SUPERBLOCK, lock};
use av2_bitstream::{BlockSize, Cfl, Partition};
use av2_dsp::{intra::Site, plane::Plane};
use av2_gpu::{ModeBlock, ModeChoice, ModeInput, ModePass, NEAR_MOTION, NO_MOTION, PlanNumbers};
use std::sync::Mutex;

/// How many of the ways to divide a square are compared exactly, and how much they may cost compared
/// to the best by the estimates of the device
const MOST_WAYS: usize = 3;
const MOST_LOSS: f32 = 1.05;

/// Motion is compared exactly with intra modes if it costs less than this times their estimate.
const NEAR_INTRA: f32 = 1.1;

/// How many bits more an intra block takes in an inter frame
const INTRA_BITS: f32 = 2.0;

/// How an area of a superblock may be divided
#[derive(Clone, Debug)]
pub enum Shape {
    /// The number of the area
    Block(usize),
    /// With the bits that this takes
    Parts(Partition, f32, Vec<Shape>),
    /// A square of 16, 32 or 64 samples for which the best of some ways is to be found
    Best(Vec<Shape>),
}

/// A superblock or a part of it with what is left to compare
#[derive(Clone, Debug)]
pub enum Planned {
    /// With the intra modes that are worth a trial, the most likely first, and whether motion is
    Block(Area, Vec<(u8, i8)>, Vec<Option<Chroma>>, bool),
    /// With the bits that the division takes
    Parts(BlockSize, Partition, f32, Vec<Planned>),
    /// Ways that cost about the same by the estimates of the device
    Best(Area, Vec<Planned>),
}

/// What is known about an area before
#[derive(Clone, Copy, Debug)]
pub struct Estimate {
    /// What the best motion costs, or [`NO_MOTION`]
    pub motion: f32,
    /// About what the chroma of an intra block costs, if intra modes are worth a trial
    pub chroma: Option<f32>,
}

/// The pictures and numbers of a frame for the device
pub struct Trials<'a> {
    pub pass: &'a Mutex<ModePass>,
    pub source: &'a [Plane; 3],
    pub around: &'a [Plane; 3],
    pub bit_depth: u32,
    pub numbers: &'a PlanNumbers,
    /// Those of a superblock
    pub areas: &'a [Area],
}

/// Whether the 4x4 unit `at` of a superblock is coded before the area at `own`: about in the order of
/// quarters
fn is_before(at: (usize, usize), own: (usize, usize)) -> bool {
    let differs = (at.0 ^ own.0, at.1 ^ own.1);
    // The row counts more if both differ in the same bit.
    if differs.1.checked_ilog2() >= differs.0.checked_ilog2() { at.1 < own.1 } else { at.0 < own.0 }
}

/// The area of a picture that one of a superblock is
fn in_picture(superblock: usize, columns: usize, ((x, y), size): Area) -> Area {
    let at = (superblock % columns * SUPERBLOCK, superblock / columns * SUPERBLOCK);
    ((at.0 + x, at.1 + y), size)
}

/// The different modes in a word, which has the best one more often
fn modes(word: u32) -> impl Iterator<Item = u8> {
    let modes = word.to_le_bytes();
    (0..4).filter(move |&i| i == 0 || modes[i] != modes[0]).map(move |i| modes[i])
}

impl Planned {
    /// Whether it has ways that are left to compare
    pub fn has_choice(&self) -> bool {
        match self {
            Self::Block(..) => false,
            Self::Parts(_, _, _, parts) => parts.iter().any(Self::has_choice),
            Self::Best(..) => true,
        }
    }
}

impl Trials<'_> {
    fn block(&self, superblock: usize, area: usize, estimate: Estimate, mode: u8) -> ModeBlock {
        let columns = self.source[0].width / SUPERBLOCK;
        let ((x, y), size) = in_picture(superblock, columns, self.areas[area]);
        let (w, h) = (size.width(), size.height());
        let sites = [0, 1].map(|ss| {
            let units = (SUPERBLOCK / 4) >> ss;
            let own = ((x >> ss) / 4 % units, (y >> ss) / 4 % units);
            let is_coded = |at: (usize, usize)| is_before((at.0 % units, at.1 % units), own);
            site(
                &self.source[ss],
                ss > 0,
                (x >> ss, y >> ss),
                (w >> ss, h >> ss),
                self.bit_depth,
                is_coded,
            )
        });
        ModeBlock {
            position: (x | y << 16) as u32,
            size: w.ilog2() | h.ilog2() << 8 | u32::from(mode) << 16,
            beyond: sites.map(|site: Site| (site.above_right | site.below_left << 16) as u32),
            motion: estimate.motion,
            chroma_cost: estimate.chroma.unwrap_or(0.0),
        }
    }

    fn input<'a>(&'a self, blocks: &'a [ModeBlock]) -> ModeInput<'a> {
        ModeInput {
            source: self.source,
            around: self.around,
            bit_depth: self.bit_depth,
            numbers: self.numbers,
            blocks,
        }
    }

    /// The picture, if each superblock was divided into `areas`, which all have the same mode
    /// (IntraJointMode).
    pub fn decode(&self, areas: &[usize], mode: u8) -> Result<[Plane; 3], Error> {
        let superblocks = self.source[0].width * self.source[0].height / SUPERBLOCK.pow(2);
        let estimate = Estimate { motion: NO_MOTION, chroma: None };
        let blocks = |i| areas.iter().map(move |&area| self.block(i, area, estimate, mode));
        let blocks: Vec<ModeBlock> = (0..superblocks).flat_map(blocks).collect();
        Ok(lock(self.pass).decode(&self.input(&blocks))?)
    }

    /// The modes and ways of each superblock that are left to compare. `estimates` are those of all
    /// areas of all superblocks, and `lambda` is what a bit costs.
    pub fn plan(
        &self,
        shapes: &[Shape],
        estimates: &[Estimate],
        lambda: f32,
    ) -> Result<Vec<Planned>, Error> {
        // Different ways have the same blocks. These are the numbers of those that are tried.
        let mut numbers: Vec<Option<u32>> = vec![None; estimates.len()];
        let mut blocks = Vec::new();
        for (superblock, shape) in shapes.iter().enumerate() {
            let mut waiting = vec![shape];
            while let Some(shape) = waiting.pop() {
                match shape {
                    Shape::Best(shapes) | Shape::Parts(_, _, shapes) => waiting.extend(shapes),
                    Shape::Block(area) => {
                        let i = superblock * self.areas.len() + area;
                        if estimates[i].chroma.is_some() && numbers[i].is_none() {
                            numbers[i] = Some(blocks.len() as u32);
                            blocks.push(self.block(superblock, *area, estimates[i], 0));
                        }
                    }
                }
            }
        }
        let choices = lock(self.pass).run(&self.input(&blocks))?;
        let columns = self.source[0].width / SUPERBLOCK;
        let planned = |(superblock, shape): (usize, &Shape)| {
            let first = superblock * self.areas.len();
            let of_area = |area: usize| {
                let choice = numbers[first + area].map(|i| choices[i as usize]);
                (estimates[first + area].motion, choice)
            };
            let area = |area: Area| in_picture(superblock, columns, area);
            self.planned(shape, ((0, 0), BlockSize::B64X64), &of_area, &area, lambda).1
        };
        Ok(shapes.iter().enumerate().map(planned).collect())
    }

    /// What is left to compare for an area, and about what the best costs
    fn planned(
        &self,
        shape: &Shape,
        ((x, y), size): Area,
        of_area: &impl Fn(usize) -> (f32, Option<ModeChoice>),
        in_picture: &impl Fn(Area) -> Area,
        lambda: f32,
    ) -> (f32, Planned) {
        let area = in_picture(((x, y), size));
        match shape {
            Shape::Block(number) => {
                let (motion, choice) = of_area(*number);
                let has_motion = motion < NO_MOTION;
                let more = if has_motion { INTRA_BITS * lambda } else { 0.0 };
                let intra =
                    choice.map_or(NO_MOTION, |choice| choice.costs[0] + choice.costs[1]) + more;
                let choice = choice.filter(|_| !has_motion || intra <= NEAR_MOTION * motion);
                let Some(choice) = choice else {
                    return (motion, Planned::Block(area, Vec::new(), Vec::new(), true));
                };
                let luma = modes(choice.luma).map(mode_and_angle).collect();
                // `None` is the mode of luma.
                let from_luma = Some(Chroma::FromLuma(Cfl::Derived));
                let chroma = if choice.chroma == 1 { [from_luma, None] } else { [None, from_luma] };
                let tries_motion = has_motion && motion < NEAR_INTRA * intra;
                let planned = Planned::Block(area, luma, chroma.to_vec(), tries_motion);
                (intra.min(motion), planned)
            }
            Shape::Parts(partition, bits, parts) => {
                let areas = crate::analysis::parts(size, *partition).expect("can be divided");
                let mut cost = bits * lambda;
                let part = |(shape, (offset, size)): (&Shape, ((usize, usize), BlockSize))| {
                    let area = ((x + offset.0, y + offset.1), size);
                    let (more, planned) = self.planned(shape, area, of_area, in_picture, lambda);
                    cost += more;
                    planned
                };
                let parts = parts.iter().zip(areas).map(part).collect();
                (cost, Planned::Parts(size, *partition, *bits, parts))
            }
            Shape::Best(ways) => {
                let way = |way| self.planned(way, ((x, y), size), of_area, in_picture, lambda);
                let mut ways: Vec<_> = ways.iter().map(way).collect();
                ways.sort_by(|a, b| a.0.total_cmp(&b.0));
                let best = ways[0].0;
                ways.retain(|way| way.0 <= MOST_LOSS * best);
                ways.truncate(MOST_WAYS);
                if ways.len() == 1 {
                    return ways.remove(0);
                }
                (best, Planned::Best(area, ways.into_iter().map(|way| way.1).collect()))
            }
        }
    }
}
