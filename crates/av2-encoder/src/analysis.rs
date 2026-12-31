//! Chooses the blocks of a superblock and their modes, with predictions from the source.
use crate::SUPERBLOCK;
use crate::motion::{self, Mv, Search};
use crate::recon::Quantizers;
use crate::transform::satd;
use av2_bitstream::{BlockPartition, BlockSize, Cfl, UNSCALED};
use av2_dsp::cfl::{self, Alpha};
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
    pub chroma: Chroma,
}

/// How the chroma planes of an intra block are predicted.
#[derive(Clone, Copy, Debug)]
pub enum Chroma {
    Mode(u8),
    FromLuma(Cfl),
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

/// Predicts one of the two chroma planes from the luma plane.
pub fn predict_from_luma(luma: &Plane, chroma: &mut Plane, plane: usize, site: &Site, choice: Cfl) {
    let context = cfl::Context {
        ss: (1, 1),
        filter: 0,
        superblock_top: site.y * 2 / SUPERBLOCK * SUPERBLOCK,
        tile_right: luma.width,
        tile_bottom: luma.height,
    };
    let alpha = match choice {
        Cfl::Multi(direction) => {
            return cfl::predict_multi(luma, chroma, site, &context, direction);
        }
        Cfl::Derived => Alpha::Derived,
        Cfl::Explicit(u, v) => Alpha::Explicit(if plane == 1 { u } else { v }),
    };
    intra::predict(chroma, site, &Prediction::CflDc);
    cfl::predict(luma, chroma, site, &context, alpha);
}

/// The best explicit factor from luma to a chroma plane, in units of 1/8. This writes to the
/// area of the block in `chroma`.
fn luma_factor(source: &Plane, luma: &Plane, chroma: &mut Plane, plane: usize, site: &Site) -> i8 {
    predict_from_luma(luma, chroma, plane, site, Cfl::Explicit(0, 0));
    let without = residual(source, chroma, site);
    predict_from_luma(luma, chroma, plane, site, Cfl::Explicit(8, 8));
    let with = residual(source, chroma, site);
    let (mut product, mut square) = (0.0, 0.0);
    for (without, with) in without.into_iter().zip(with) {
        let detail = without - with;
        product += detail * without;
        square += detail * detail;
    }
    if square > 0.0 { (8.0 * product / square).round().clamp(-8.0, 8.0) as i8 } else { 0 }
}

/// Finds the best way to predict chroma from luma, and returns it with its cost. This writes
/// to the area of the block in the chroma planes, whose surroundings must be decoded.
pub fn best_from_luma(
    source: &[Plane; 3],
    planes: &mut [Plane; 3],
    quant: &Quantizers,
    size: BlockSize,
    site: &Site,
) -> (f32, Cfl) {
    let [luma, chroma @ ..] = planes;
    let [u, v] = [0, 1].map(|i| luma_factor(&source[i + 1], luma, &mut chroma[i], i + 1, site));
    let mut choices = vec![(Cfl::Derived, 1.5)];
    if (size.width(), size.height()) != (8, 8) {
        choices.extend((0..3).map(|direction| (Cfl::Multi(direction), 2.5)));
    }
    if (u, v) != (0, 0) {
        let bits = [u, v].iter().filter(|&&alpha| alpha != 0).count() as f32;
        choices.push((Cfl::Explicit(u, v), 3.5 + 2.0 * bits));
    }
    let tx = tx_size(site);
    let cost = |(choice, bits): (Cfl, f32)| {
        let mut cost = quant.lambda * bits;
        for (i, chroma) in chroma.iter_mut().enumerate() {
            predict_from_luma(luma, chroma, i + 1, site, choice);
            cost += quant.code(i + 1, tx, &residual(&source[i + 1], chroma, site)).0;
        }
        (cost, choice)
    };
    choices.into_iter().map(cost).min_by(|a, b| a.0.total_cmp(&b.0)).expect("there are choices")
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

/// The motion vectors of a picture, as far as they are known, for each 8x8 luma samples
#[derive(Clone)]
pub struct Field {
    columns: usize,
    vectors: Vec<Option<Mv>>,
}

impl Field {
    pub fn new(plane: &Plane) -> Self {
        let columns = plane.width / 8;
        Self { columns, vectors: vec![None; columns * (plane.height / 8)] }
    }

    /// Stores the vectors of the blocks of a tree.
    pub fn store(&mut self, tree: &Tree) {
        match tree {
            Tree::Halves { parts, .. } => parts.iter().for_each(|part| self.store(part)),
            &Tree::Block { at, size, choice } => {
                let mv = if let Choice::Inter(mv) = choice { Some(mv) } else { None };
                let rows = self.vectors.chunks_mut(self.columns).skip(at.1 / 8);
                for row in rows.take(size.height() / 8) {
                    row[at.0 / 8..][..size.width() / 8].fill(mv);
                }
            }
        }
    }

    /// About what [`recon::Coder`](crate::recon::Coder) will find as candidates.
    fn candidates(&self, (x, y): (usize, usize), size: BlockSize) -> [Mv; 2] {
        let (w, h) = (size.width(), size.height());
        let (left, above) = (x.wrapping_sub(1), y.wrapping_sub(1));
        let mut near = [
            Some((left, y + h - 1)),
            Some((x + w - 1, above)),
            Some((left, y)),
            Some((x, above)),
            (y % SUPERBLOCK == 0).then_some((x + w, above)),
            Some((left, above)),
        ]
        .into_iter()
        .flatten()
        .filter(|&(x, y)| x / 8 < self.columns && y / 8 < self.vectors.len() / self.columns)
        .filter_map(|(x, y)| self.vectors[y / 8 * self.columns + x / 8])
        .chain([[0; 2]]);
        let first = near.next().unwrap_or_default();
        [first, near.find(|mv| *mv != first).unwrap_or(first)]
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

/// Copies the area of a block from `source` to `scratch`.
fn restore(source: &Plane, scratch: &mut Plane, site: &Site) {
    for y in site.y..site.y + site.h {
        let row = y * source.stride + site.x..y * source.stride + site.x + site.w;
        scratch.data[row.clone()].copy_from_slice(&source.data[row]);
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
    /// `field` has the vectors of the superblocks around, and gets those of this one.
    pub fn superblock(
        &self,
        scratch: &mut [Plane; 3],
        field: &mut Field,
        at: (usize, usize),
    ) -> Tree {
        let mut known = HashMap::new();
        let starts = self.inter.map_or(Vec::new(), |inter| inter.search.starts(at).to_vec());
        self.tree(scratch, field, &mut known, at, BlockSize::B64X64, &starts);
        extract(&known, at, BlockSize::B64X64)
    }

    /// Finds the best way to code an area, and returns its cost.
    fn tree(
        &self,
        scratch: &mut [Plane; 3],
        field: &mut Field,
        known: &mut Known,
        (x, y): (usize, usize),
        size: BlockSize,
        starts: &[Mv],
    ) -> f32 {
        if let Some((cost, ..)) = known.get(&(x, y, size.index())) {
            field.store(&extract(known, (x, y), size));
            return *cost;
        }
        let lambda = self.quant.lambda;
        let inter = self.inter.map(|inter| {
            let candidates = field.candidates((x, y), size);
            self.inter_block(inter, (x, y), size, candidates, starts)
        });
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
                + self.tree(scratch, field, known, (x, y), half, &starts)
                + self.tree(scratch, field, known, (x + offset.0, y + offset.1), half, &starts);
            if cost < best.0 {
                best = (cost, partition, choice);
            }
        }
        known.insert((x, y, size.index()), best);
        field.store(&extract(known, (x, y), size));
        best.0
    }

    /// The best motion vector of a block, and the cost with it.
    fn inter_block(
        &self,
        inter: &Inter,
        at: (usize, usize),
        size: BlockSize,
        candidates: [Mv; 2],
        starts: &[Mv],
    ) -> Block {
        let dims = (size.width(), size.height());
        let starts: Vec<Mv> = candidates.into_iter().chain(starts.iter().copied()).collect();
        let mv = inter.search.block(at, dims, &starts);
        let bits = |candidate: Mv| motion::bits([0, 1].map(|c| mv[c] - candidate[c]));
        let new = motion::NEW_BITS + bits(candidates[0]).min(bits(candidates[1]));
        let mut choices = vec![(mv, new)];
        for (i, candidate) in candidates.into_iter().enumerate() {
            let bits = motion::NEAR_BITS[i];
            match choices.iter_mut().find(|(mv, _)| *mv == candidate) {
                Some(choice) => choice.1 = choice.1.min(bits),
                None => choices.push((candidate, bits)),
            }
        }
        let cost = |(mv, bits): (Mv, f32)| self.with_vector(inter, at, size, mv, bits);
        let blocks = choices.into_iter().map(cost);
        blocks.min_by(|a, b| a.cost.total_cmp(&b.cost)).expect("there are choices")
    }

    fn with_vector(
        &self,
        inter: &Inter,
        at: (usize, usize),
        size: BlockSize,
        mv: Mv,
        bits: f32,
    ) -> Block {
        let dims = (size.width(), size.height());
        let residuals = inter.residuals(self.source, self.bit_depth, (at, dims), mv);
        let (mut cost, mut skip) = (0.0, true);
        for (plane, residual) in residuals.iter().enumerate() {
            let tx = tx_of(dims, plane > 0);
            let (plane_cost, levels) = match plane {
                0 => self.quant.code_luma(tx, None, residual),
                _ => self.quant.code(plane, tx, residual),
            };
            cost += plane_cost;
            skip &= levels.is_none();
        }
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
        restore(source, scratch, site);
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
                    quant.code_luma(tx, Some(mode), residual).0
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
                    quant.code(plane, tx, residual).0
                })
            })
            .sum();
        let mut best = (
            chroma_cost + quant.lambda * if uv_mode == y_mode { 2.5 } else { 5.4 },
            Chroma::Mode(uv_mode),
        );
        let (cost, choice) = best_from_luma(self.source, scratch, quant, size, &chroma);
        for (source, scratch) in self.source.iter().zip(scratch).skip(1) {
            restore(source, scratch, &chroma);
        }
        if cost < best.0 {
            best = (cost, Chroma::FromLuma(choice));
        }
        (luma_cost + best.0, Modes { y_mode, angle_delta, chroma: best.1 })
    }
}
