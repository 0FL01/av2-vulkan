//! Chooses the blocks of a superblock and their modes, with predictions from the source.
use crate::SUPERBLOCK;
use crate::motion::{self, Mv, Search};
use crate::recon::Quantizers;
use crate::transform::{forward_dct, satd};
use av2_bitstream::{BlockPartition, BlockSize, UNSCALED};
use av2_dsp::inter::{self, Bounds, Position, Precision};
use av2_dsp::intra::{self, Directional, Prediction, Site, mode};
use av2_dsp::plane::Plane;
use av2_dsp::transform::TxSize;
use std::collections::HashMap;

/// The modes of a block.
#[derive(Clone, Copy, Debug)]
pub struct Modes {
    pub y_mode: u8,
    /// -3 to 3
    pub angle_delta: i8,
    pub uv_mode: u8,
}

/// How a block is predicted.
#[derive(Clone, Copy, Debug)]
pub enum Choice {
    Intra(Modes),
    /// From the last frame
    Inter(Mv),
}

/// A part of a superblock. Positions are in luma samples.
#[derive(Clone, Debug)]
pub enum Tree {
    Block {
        at: (usize, usize),
        size: BlockSize,
        choice: Choice,
    },
    /// An upper and a lower half, or a left and a right half
    Halves {
        size: BlockSize,
        partition: BlockPartition,
        parts: Box<[Tree; 2]>,
    },
}

/// Modes without an angle
const BASIC_MODES: [u8; 5] = [mode::DC, mode::SMOOTH, mode::SMOOTH_V, mode::SMOOTH_H, mode::PAETH];
const DIRECTIONAL_MODES: [u8; 8] =
    [mode::V, mode::H, mode::D45, mode::D135, mode::D113, mode::D157, mode::D203, mode::D67];

/// The smallest width and height. The chroma blocks have at least 4x4 samples.
const MIN_BLOCK: usize = 8;

pub fn tx_size(site: &Site) -> TxSize {
    TxSize::all().find(|tx| tx.dims() == (site.w, site.h)).expect("4 to 64")
}

/// The transform size of a plane, for a block of this size in luma samples
pub fn tx_of((w, h): (usize, usize), chroma: bool) -> TxSize {
    let ss = usize::from(chroma);
    TxSize::all().find(|tx| tx.dims() == (w >> ss, h >> ss)).expect("4 to 64")
}

/// Whether the blocks of a superblock that are coded in z order reach the 4x4 unit `a`
/// before `b`.
pub fn is_before(a: (usize, usize), b: (usize, usize)) -> bool {
    let z = |(x, y): (usize, usize)| {
        (0..4).map(|bit| (x >> bit & 1) << (2 * bit) | (y >> bit & 1) << (2 * bit + 1)).sum()
    };
    let (a, b): (usize, usize) = (z(a), z(b));
    a < b
}

/// The position and the available surroundings of a block, in samples of the plane.
/// `is_coded` tells whether a 4x4 unit above or to the left, in the same superblock, comes
/// before the block.
pub fn site(
    plane: &Plane,
    chroma: bool,
    (x, y): (usize, usize),
    (w, h): (usize, usize),
    bit_depth: u32,
    is_coded: impl Fn((usize, usize)) -> bool,
) -> Site {
    // In 4x4 units
    let sb = (SUPERBLOCK / 4) >> usize::from(chroma);
    let (x4, y4, w4, h4) = (x / 4, y / 4, w / 4, h / 4);
    let (in_x, in_y) = (x4 % sb, y4 % sb);
    let above_right = |i: &usize| {
        let column = x4 + w4 + i;
        column < plane.width / 4 && (in_y == 0 || in_x + w4 + i < sb && is_coded((column, y4 - 1)))
    };
    let below_left = |i: &usize| {
        let row = y4 + h4 + i;
        in_y + h4 + i < sb && (in_x == 0 || is_coded((x4 - 1, row)))
    };
    Site {
        x,
        y,
        w,
        h,
        have_above: y > 0,
        have_left: x > 0,
        above_right: 4 * (0..w4).take_while(above_right).count(),
        below_left: 4 * (0..h4).take_while(below_left).count(),
        bit_depth,
    }
}

/// `smooth` tells whether the blocks above and to the left use a smooth mode.
pub fn prediction(
    site: &Site,
    chroma: bool,
    mode: u8,
    delta: i8,
    smooth: (bool, bool),
) -> Prediction {
    if !mode::is_directional(mode) {
        return Prediction::Basic { mode, ibp: true };
    }
    // Also for chroma, whose superblocks have only half of the rows
    let superblock_boundary = site.y.is_multiple_of(SUPERBLOCK);
    Prediction::Directional(Directional {
        mode,
        angle_delta: delta,
        luma: !chroma,
        mrl_index: 0,
        mrl_sec: false,
        superblock_boundary,
        ibp: true,
        edge_filter: true,
        smooth_above: smooth.0,
        smooth_left: smooth.1,
    })
}

/// The difference between the source and a prediction in `plane`.
pub fn residual(source: &Plane, plane: &Plane, site: &Site) -> Vec<f32> {
    let mut residual = Vec::with_capacity(site.w * site.h);
    for y in site.y..site.y + site.h {
        let row = |plane: &Plane| y * plane.stride + site.x;
        let source = &source.data[row(source)..][..site.w];
        let predicted = &plane.data[row(plane)..][..site.w];
        residual.extend(source.iter().zip(predicted).map(|(&a, &b)| f32::from(a) - f32::from(b)));
    }
    residual
}

/// The size of each half, and the position of the second one
fn halves(size: BlockSize, partition: BlockPartition) -> Option<(BlockSize, (usize, usize))> {
    let (w, h) = (size.width(), size.height());
    if (w / h).max(h / w) == 8 {
        return None;
    }
    let (half, offset) = match partition {
        BlockPartition::None => return None,
        BlockPartition::Horz => ((w, h / 2), (0, h / 2)),
        BlockPartition::Vert => ((w / 2, h), (w / 2, 0)),
    };
    let half = BlockSize::from_dims(half).filter(|_| half.0.min(half.1) >= MIN_BLOCK)?;
    Some((half, offset))
}

/// How many bits more an intra block takes in an inter frame
const INTRA_BITS: f32 = 2.0;

/// A block with inter prediction
struct Block {
    cost: f32,
    mv: Mv,
    /// Whether there are no coefficients
    skip: bool,
}

/// The best way to code each area: its cost, how it is divided, and the prediction if it is a block.
type Known = HashMap<(usize, usize, usize), (f32, BlockPartition, Choice)>;

fn extract(known: &Known, at: (usize, usize), size: BlockSize) -> Tree {
    let (_, partition, choice) = known[&(at.0, at.1, size.index())];
    match halves(size, partition) {
        None => Tree::Block { at, size, choice },
        Some((half, offset)) => {
            let second = (at.0 + offset.0, at.1 + offset.1);
            let parts = Box::new([at, second].map(|at| extract(known, at, half)));
            Tree::Halves { size, partition, parts }
        }
    }
}

pub struct Analysis<'a> {
    source: &'a [Plane; 3],
    bit_depth: u32,
    quant: &'a Quantizers,
    /// For inter frames
    inter: Option<&'a Inter<'a>>,
}

/// What inter prediction needs.
pub struct Inter<'a> {
    pub search: Search<'a>,
    /// The planes of the last frame
    pub planes: &'a [Plane],
}

impl Inter<'_> {
    /// The difference between the source and the prediction of each plane, with the transform
    /// sizes.
    pub fn residuals(
        &self,
        source: &[Plane; 3],
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        mv: Mv,
    ) -> [Vec<f32>; 3] {
        std::array::from_fn(|plane| {
            let ss = usize::from(plane > 0);
            let ((x, y), (w, h)) = ((at.0 >> ss, at.1 >> ss), (size.0 >> ss, size.1 >> ss));
            let source = &source[plane];
            let rows = source.data[y * source.stride + x..].chunks(source.stride).take(h);
            let mut residual = Vec::with_capacity(w * h);
            self.with_prediction(plane, bit_depth, ((x, y), (w, h)), mv, |samples, stride| {
                for (a, b) in rows.zip(samples.chunks(stride)) {
                    let pairs = a[..w].iter().zip(&b[..w]);
                    residual.extend(pairs.map(|(&a, &b)| f32::from(a) - f32::from(b)));
                }
            });
            residual
        })
    }

    /// Calls `f` with the predicted samples and their stride. The position and the size are in
    /// samples of the plane.
    pub fn with_prediction(
        &self,
        plane: usize,
        bit_depth: u32,
        (at, size): ((usize, usize), (usize, usize)),
        mv: Mv,
        f: impl FnOnce(&[u16], usize),
    ) {
        if plane == 0 {
            let (samples, stride) = self.search.reference.block(at, mv);
            return f(samples, stride);
        }
        let plane = &self.planes[plane];
        let position = Position::new(at, inter::displacement(mv, (1, 1)), [UNSCALED; 2]);
        let bounds = Bounds::of(plane);
        let samples = inter::translate(plane, &bounds, &position, size, 0, Precision::Single);
        let max = (1 << bit_depth) - 1;
        let samples: Vec<u16> = samples.into_iter().map(|v| v.clamp(0, max) as u16).collect();
        f(&samples, size.0);
    }
}

impl<'a> Analysis<'a> {
    pub fn new(
        source: &'a [Plane; 3],
        bit_depth: u32,
        quant: &'a Quantizers,
        inter: Option<&'a Inter<'a>>,
    ) -> Self {
        Self { source, bit_depth, quant, inter }
    }

    /// `scratch` is a copy of the source, which stays the same.
    pub fn superblock(&self, scratch: &mut [Plane; 3], at: (usize, usize)) -> Tree {
        let mut known = HashMap::new();
        let starts = self.inter.map_or(Vec::new(), |inter| inter.search.starts(at).to_vec());
        self.tree(scratch, &mut known, at, BlockSize::B64X64, &starts);
        extract(&known, at, BlockSize::B64X64)
    }

    /// Finds the best way to code an area, and returns its cost.
    fn tree(
        &self,
        scratch: &mut [Plane; 3],
        known: &mut Known,
        (x, y): (usize, usize),
        size: BlockSize,
        starts: &[Mv],
    ) -> f32 {
        if let Some((cost, ..)) = known.get(&(x, y, size.index())) {
            return *cost;
        }
        let lambda = self.quant.lambda;
        let inter = self.inter.map(|inter| self.inter_block(inter, (x, y), size, starts));
        let (whole, choice, mv) = match inter {
            // Nothing is left to code.
            Some(Block { cost, mv, skip: true }) => (cost, Choice::Inter(mv), Some(mv)),
            _ => {
                let (intra, modes) = self.block(scratch, (x, y), size);
                match inter {
                    Some(inter) if inter.cost < intra + INTRA_BITS * lambda => {
                        (inter.cost, Choice::Inter(inter.mv), Some(inter.mv))
                    }
                    Some(inter) => {
                        (intra + INTRA_BITS * lambda, Choice::Intra(modes), Some(inter.mv))
                    }
                    None => (intra, Choice::Intra(modes), None),
                }
            }
        };
        let mut best = (whole + lambda, BlockPartition::None, choice);
        // The halves begin with the vector of the whole.
        let starts: Vec<Mv> = mv.into_iter().chain(starts.iter().copied()).take(3).collect();
        for partition in [BlockPartition::Horz, BlockPartition::Vert] {
            let Some((half, offset)) = halves(size, partition) else { continue };
            let cost = 2.0 * lambda
                + self.tree(scratch, known, (x, y), half, &starts)
                + self.tree(scratch, known, (x + offset.0, y + offset.1), half, &starts);
            if cost < best.0 {
                best = (cost, partition, choice);
            }
        }
        known.insert((x, y, size.index()), best);
        best.0
    }

    /// The best motion vector of a block, and the cost with it.
    fn inter_block(
        &self,
        inter: &Inter,
        at: (usize, usize),
        size: BlockSize,
        starts: &[Mv],
    ) -> Block {
        let dims = (size.width(), size.height());
        let mv = inter.search.block(at, dims, starts);
        let difference = [mv[0] - starts[0][0], mv[1] - starts[0][1]];
        let residuals = inter.residuals(self.source, self.bit_depth, (at, dims), mv);
        let (mut cost, mut skip) = (0.0, true);
        for (plane, residual) in residuals.iter().enumerate() {
            let tx = tx_of(dims, plane > 0);
            let (plane_cost, is_zero) = self.quant.coded_cost(plane, tx, residual);
            cost += plane_cost;
            skip &= is_zero;
        }
        let bits = 1.0 + motion::bits(difference);
        Block { cost: cost + self.quant.lambda * bits, mv, skip }
    }

    /// Calls `f` with the residual of a mode.
    fn with_mode<T>(
        &self,
        scratch: &mut Plane,
        plane: usize,
        site: &Site,
        (mode, delta): (u8, i8),
        f: impl FnOnce(&[f32]) -> T,
    ) -> T {
        let source = &self.source[plane];
        // The modes of the neighbors are not known yet.
        let prediction = prediction(site, plane > 0, mode, delta, (false, false));
        intra::predict(scratch, site, &prediction);
        let result = f(&residual(source, scratch, site));
        for y in site.y..site.y + site.h {
            let row = y * source.stride + site.x..y * source.stride + site.x + site.w;
            scratch.data[row.clone()].copy_from_slice(&source.data[row]);
        }
        result
    }

    /// The best modes of a block, and the cost with them.
    fn block(
        &self,
        scratch: &mut [Plane; 3],
        (x, y): (usize, usize),
        size: BlockSize,
    ) -> (f32, Modes) {
        let quant = self.quant;
        let (w, h) = (size.width(), size.height());
        // Which blocks are coded before depends on partitions that are not known yet.
        let before = |ss: usize| {
            let sb = (SUPERBLOCK / 4) >> ss;
            let start = ((x >> ss) / 4 % sb, (y >> ss) / 4 % sb);
            move |(x4, y4): (usize, usize)| is_before((x4 % sb, y4 % sb), start)
        };
        let luma = site(&self.source[0], false, (x, y), (w, h), self.bit_depth, before(0));
        let mut candidates: Vec<(f32, (u8, i8))> = Vec::new();
        let mut consider = |scratch: &mut Plane, mode: (u8, i8), bits: f32| {
            let satd = self.with_mode(scratch, 0, &luma, mode, |residual| satd(residual, w));
            candidates.push((satd + quant.lambda.sqrt() * bits, mode));
        };
        for mode in BASIC_MODES {
            consider(&mut scratch[0], (mode, 0), 3.0);
        }
        for mode in DIRECTIONAL_MODES {
            consider(&mut scratch[0], (mode, 0), 5.0);
        }
        let by_cost = |a: &(f32, (u8, i8)), b: &(f32, (u8, i8))| a.0.total_cmp(&b.0);
        // Fine angles next to the best directions
        let mut best: Vec<_> = candidates[BASIC_MODES.len()..].to_vec();
        best.sort_by(by_cost);
        for (_, (mode, _)) in best.into_iter().take(2) {
            let mut consider = |delta| {
                let satd = self.with_mode(&mut scratch[0], 0, &luma, (mode, delta), |residual| {
                    satd(residual, w)
                });
                candidates.push((satd + quant.lambda.sqrt() * 6.0, (mode, delta)));
            };
            [-3, -2, -1, 1, 2, 3].into_iter().for_each(&mut consider);
        }
        candidates.sort_by(by_cost);
        let tx = tx_size(&luma);
        let (luma_cost, (y_mode, angle_delta)) = candidates[..3]
            .iter()
            .map(|&(_, mode)| {
                let bits = if mode::is_directional(mode.0) { 6.0 } else { 3.0 };
                let cost = self.with_mode(&mut scratch[0], 0, &luma, mode, |residual| {
                    quant.cost(0, tx, residual, &forward_dct(tx, residual))
                });
                (cost + quant.lambda * bits, mode)
            })
            .min_by(by_cost)
            .expect("there are candidates");

        let (at, half) = ((x / 2, y / 2), (w / 2, h / 2));
        let chroma = site(&self.source[1], true, at, half, self.bit_depth, before(1));
        let tx = tx_size(&chroma);
        let mut uv_modes = vec![mode::DC, mode::SMOOTH, mode::PAETH, mode::V, mode::H];
        if !uv_modes.contains(&y_mode) {
            uv_modes.push(y_mode);
        }
        let mut best = (f32::INFINITY, mode::DC);
        for mode in uv_modes {
            let delta = if mode == y_mode { angle_delta } else { 0 };
            let mut cost = quant.lambda.sqrt() * if mode == y_mode { 1.0 } else { 3.0 };
            for plane in 1..=2 {
                let scratch = &mut scratch[plane];
                cost += self.with_mode(scratch, plane, &chroma, (mode, delta), |residual| {
                    satd(residual, w / 2)
                });
            }
            if cost < best.0 {
                best = (cost, mode);
            }
        }
        let uv_mode = best.1;
        let delta = if uv_mode == y_mode { angle_delta } else { 0 };
        let chroma_cost: f32 = (1..=2)
            .map(|plane| {
                let scratch = &mut scratch[plane];
                self.with_mode(scratch, plane, &chroma, (uv_mode, delta), |residual| {
                    quant.cost(plane, tx, residual, &forward_dct(tx, residual))
                })
            })
            .sum();
        (luma_cost + chroma_cost + quant.lambda * 2.0, Modes { y_mode, angle_delta, uv_mode })
    }
}
