//! The motion vector candidates of blocks that an encoder is about to code.
use super::field::Trajectories;
use super::stack::Target;
use super::warp::{self, Area};
use super::{
    BlockDeriver, BlockMotion, FrameMotion, MotionDeriver, Mv, MvBanks, SavedMotion, SavedRows,
    WarpBanks, is_reference,
};
use crate::motion::MV_LIMIT;
use crate::ref_frame::NONE;
use crate::tile_data::MV_PRECISION_EIGHTH_PEL;
use crate::{
    Block, BlockSize, CodedFrame, DEFAULT_WARP_PARAMS, FrameHeader, Grid, InterHeader, ParsedFrame,
    RefSlots, SequenceHeader, WarpDelta, WarpParams,
};
use std::sync::{Arc, OnceLock};

/// The blocks of a frame with one tile so far
#[derive(Clone)]
pub struct MotionCandidates {
    frame: CodedFrame,
    motion: FrameMotion,
    trajectories: Arc<Trajectories<'static>>,
    /// The first block of the superblock, and the recent motion before it
    first: usize,
    recent: Recent,
}

/// The banks of recent vectors and warps, with their counters
#[derive(Clone, Default)]
pub struct Recent {
    mv_banks: MvBanks,
    warp_banks: WarpBanks,
    /// Those of warps and vectors, the remaining ones, and those of the unit
    hits: [u32; 4],
}

impl Recent {
    fn of(deriver: &BlockDeriver) -> Self {
        Self {
            mv_banks: deriver.mv_banks,
            warp_banks: deriver.warp_banks,
            hits: [deriver.warp_hits, deriver.mv_hits, deriver.remaining_hits, deriver.unit_hits],
        }
    }

    fn restore(self, deriver: &mut BlockDeriver) {
        (deriver.mv_banks, deriver.warp_banks) = (self.mv_banks, self.warp_banks);
        [deriver.warp_hits, deriver.mv_hits, deriver.remaining_hits, deriver.unit_hits] = self.hits;
    }
}

/// The motion of a block
#[derive(Clone, Copy, Debug)]
pub struct Moved {
    /// The second is -1 if there is only one.
    pub refs: [i8; 2],
    pub mvs: [Mv; 2],
    pub warp: Option<WarpParams>,
}

/// The warp of a block that moves by `mv`, from the zoom, rotation and shear of `params`. `delta`
/// is added to these. The position is in luma samples.
pub fn warp_with(
    params: &WarpParams,
    delta: Option<WarpDelta>,
    (x, y): (usize, usize),
    size: BlockSize,
    mv: Mv,
) -> WarpParams {
    let mut params = params.map(i64::from);
    let mut add = |delta: &[i32]| {
        for (param, delta) in params[2..].iter_mut().zip(delta) {
            *param += i64::from(*delta) << WARP_DELTA_BITS;
        }
    };
    match delta {
        Some(WarpDelta::Similar(delta)) => {
            add(&delta);
            (params[4], params[5]) = (-params[3], params[2]);
        }
        Some(WarpDelta::Affine(delta)) => add(&delta),
        None => {}
    }
    warp::with_translation(&params, Area { row: (y / 4) as i32, col: (x / 4) as i32, size }, mv)
}

/// The smallest steps of warp differences have this many fractional bits less than the parameters.
const WARP_DELTA_BITS: u32 = 10;

impl MotionCandidates {
    /// Needs the header of an inter frame. `saved` returns the stored motion of a reference of the
    /// frame. It is only called for those that matter.
    pub fn new<'s>(
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        refs: &RefSlots,
        saved: impl Fn(usize) -> Option<&'s SavedMotion>,
    ) -> Self {
        let mut frame = CodedFrame::of_encoder(seq, header, ParsedFrame::new(seq, header));
        frame.refs = refs.clone();
        // Each user has its own map of the blocks.
        frame.parsed.block_map = Default::default();
        let mut motion = FrameMotion::default();
        let trajectories = {
            let deriver = MotionDeriver::new(&frame);
            for slice in 0..deriver.motion.slice_count() {
                deriver.project(slice, |i| Some(SavedRows { motion: saved(i)?, first: 0 }));
            }
            motion.field = deriver.motion.field;
            Arc::new(deriver.trajectories.finished())
        };
        Self { frame, motion, trajectories, first: 0, recent: Default::default() }
    }

    /// The same for blocks that are added to it. `unused` is what [`Self::into_map`] returned, if
    /// there is one.
    pub fn with_map(&self, unused: Option<Grid<u32>>) -> Self {
        let header = &self.frame.header;
        let (rows, cols) = (header.mi_rows as usize, header.mi_cols as usize);
        let map = unused.filter(|map| (map.rows, map.cols) == (rows, cols));
        let mut new = self.clone();
        new.frame.parsed.block_map[0] = map.unwrap_or_else(|| Grid::new(rows, cols, u32::MAX));
        new
    }

    /// Forgets all blocks. What is left is memory for others.
    pub fn into_map(mut self) -> Grid<u32> {
        self.clear();
        std::mem::take(&mut self.frame.parsed.block_map[0])
    }

    /// Forgets all blocks.
    pub fn clear(&mut self) {
        let parsed = &mut self.frame.parsed;
        for block in parsed.blocks.drain(..) {
            let at = (block.mi_row.into(), block.mi_col.into());
            parsed.block_map[0].fill(at, (block.size.h4(), block.size.w4()), u32::MAX);
        }
        self.motion.blocks.clear();
        self.motion.warps.clear();
    }

    /// The first candidates of a block that refers to one frame, or to two, for each value of
    /// ref_mv_idx. The row and the column are in units of 4x4 samples. The second reference is -1
    /// if there is none.
    pub fn find(&self, (row, col): (usize, usize), size: BlockSize, refs: [i8; 2]) -> Vec<[Mv; 2]> {
        let Some(header) = &self.frame.header.inter else { return Vec::new() };
        let deriver = if self.frame.sequence.enable_refmvbank {
            self.with_warps(header)
        } else {
            self.deriver(header)
        };
        let target = Target {
            index: self.frame.parsed.blocks.len(),
            area: Area { row: row as i32, col: col as i32, size },
            refs,
            skip_mode: false,
            compound: is_reference(refs[1]),
            derive_warps: false,
        };
        let stack = deriver.find_candidates(&target);
        let count = usize::from(header.max_drl_bits) + 1;
        stack.candidates[..count].iter().map(|candidate| candidate.mvs).collect()
    }

    fn deriver<'d>(&'d self, header: &'d InterHeader) -> BlockDeriver<'d, 'static> {
        let mut deriver = BlockDeriver::of(&self.frame, header, &self.motion, &self.trajectories);
        deriver.tile_rows = 0..deriver.mi_rows;
        deriver.tile_cols = 0..deriver.mi_cols;
        deriver
    }

    /// Has to come before the first block of each superblock. The blocks around it, in the superblocks
    /// above and on the left, have to be there. `left` is what [`Self::recent`] returned after the
    /// one on the left, if there is one.
    pub fn start_superblock(&mut self, (row, col): (usize, usize), left: Option<&Recent>) {
        self.first = self.frame.parsed.blocks.len();
        let recent = left.cloned().unwrap_or_default();
        let Some(header) = &self.frame.header.inter else { return };
        let mut deriver = self.deriver(header);
        recent.restore(&mut deriver);
        deriver.start_superblock(self.first, row, col);
        self.recent = Recent::of(&deriver);
    }

    /// What the next superblock needs after the last block of one.
    pub fn recent(&self) -> Recent {
        let Some(header) = &self.frame.header.inter else { return Recent::default() };
        Recent::of(&self.with_warps(header))
    }

    fn with_warps<'d>(&'d self, header: &'d InterHeader) -> BlockDeriver<'d, 'static> {
        let mut deriver = self.deriver(header);
        self.recent.clone().restore(&mut deriver);
        (self.first..self.frame.parsed.blocks.len()).for_each(|i| deriver.update_banks(i));
        deriver
    }

    /// The warps that a block with one reference can take over, for each value of RefWarpIdx, with
    /// the motion vectors that these give it. The position is in units of 4x4 samples.
    pub fn warps(
        &self,
        (row, col): (usize, usize),
        size: BlockSize,
        reference: i8,
    ) -> Vec<(Mv, WarpParams)> {
        let Some(header) = &self.frame.header.inter else { return Vec::new() };
        let deriver = self.with_warps(header);
        let area = Area { row: row as i32, col: col as i32, size };
        let target = Target {
            index: self.frame.parsed.blocks.len(),
            area,
            refs: [reference, NONE],
            skip_mode: false,
            compound: false,
            derive_warps: true,
        };
        let warps = deriver.find_candidates(&target).warps.into_iter();
        let with_vector = |params: WarpParams| {
            let mv = deriver.warp_mv(&params, area, MV_PRECISION_EIGHTH_PEL);
            (mv, warp::with_translation(&params.map(i64::from), area, mv))
        };
        warps.map(with_vector).collect()
    }

    /// The vectors of a block of the interpolation (TIP) to the nearest references at a position in
    /// units of 4x4 samples. They are the same in parts of [`tip_part`] samples.
    pub fn tip_mvs(&self, (row, col): (usize, usize), mv: Mv) -> [Mv; 2] {
        self.motion.field.tip_mvs(row / 2, col / 2).map(|projected| {
            std::array::from_fn(|c| (projected[c] + mv[c]).clamp(-MV_LIMIT, MV_LIMIT))
        })
    }

    /// How many blocks there are.
    pub fn count(&self) -> usize {
        self.frame.parsed.blocks.len()
    }

    /// Forgets all blocks but the first `count`. The others are in this area.
    pub fn truncate(&mut self, count: usize, (row, col): (usize, usize), size: BlockSize) {
        self.frame.parsed.blocks.truncate(count);
        let forgotten = self.motion.blocks.drain(count..).filter_map(|block| block.into_inner());
        if let Some(first) = forgotten.map(|block| block.warp).filter(|&warp| warp > 0).min() {
            self.motion.warps.truncate(first as usize - 1);
        }
        self.frame.parsed.block_map[0].fill((row, col), (size.h4(), size.w4()), u32::MAX);
    }

    /// Adds the next block: its references and vectors, or nothing for an intra block.
    pub fn push(&mut self, (row, col): (usize, usize), size: BlockSize, motion: Option<Moved>) {
        let parsed = &mut self.frame.parsed;
        let index = parsed.blocks.len() as u32;
        let mut block = Block::new((row, col), size);
        let mut own = BlockMotion::default();
        if let Some(Moved { refs, mvs, warp }) = motion {
            block.is_inter = true;
            block.inter.ref_frame = refs;
            own.mvs = mvs;
            if let Some(warp) = warp {
                self.motion.warps.push(OnceLock::from([warp, DEFAULT_WARP_PARAMS]));
                own.warp = self.motion.warps.len() as u32;
            }
        }
        parsed.blocks.push(block);
        parsed.block_map[0].fill((row, col), (size.h4(), size.w4()), index);
        self.motion.blocks.push(OnceLock::from(own));
    }
}
