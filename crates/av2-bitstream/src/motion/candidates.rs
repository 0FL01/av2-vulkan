//! The motion vector candidates of blocks that an encoder is about to code.
use super::field::Trajectories;
use super::stack::Target;
use super::warp::{self, Area};
use super::{
    BlockDeriver, BlockMotion, FrameMotion, MotionDeriver, Mv, SavedMotion, SavedRows, WarpBanks,
    is_reference,
};
use crate::motion::MV_LIMIT;
use crate::ref_frame::NONE;
use crate::tile_data::MV_PRECISION_EIGHTH_PEL;
use crate::{
    Block, BlockSize, CodedFrame, DEFAULT_WARP_PARAMS, FrameHeader, InterHeader, ParsedFrame,
    RefSlots, SequenceHeader, WarpDelta, WarpParams,
};
use std::sync::{Arc, OnceLock};

/// The blocks of a frame with one tile so far, for sequences without banks of motion vectors and
/// trajectories.
#[derive(Clone)]
pub struct MotionCandidates {
    frame: CodedFrame,
    motion: FrameMotion,
    /// The first block of the superblock, and the recent warps before it
    first: usize,
    recent: RecentWarps,
    /// Those after each superblock
    after: Vec<RecentWarps>,
}

/// Width and height of a superblock in units of 4x4 samples
const SB4: usize = 16;

/// WarpBankParams and WarpBankHits
type RecentWarps = (WarpBanks, u32);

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
        let (rows, cols) = (header.mi_rows as usize, header.mi_cols as usize);
        frame.parsed.block_map[0].reset(rows, cols, u32::MAX);
        let mut motion = FrameMotion::default();
        {
            let deriver = MotionDeriver::new(&frame);
            for slice in 0..deriver.motion.slice_count() {
                deriver.project(slice, |i| Some(SavedRows { motion: saved(i)?, first: 0 }));
            }
            motion.field = deriver.motion.field;
        }
        let after = vec![RecentWarps::default(); rows.div_ceil(SB4) * cols.div_ceil(SB4)];
        Self { frame, motion, first: 0, recent: Default::default(), after }
    }

    /// The first candidates of a block that refers to one frame, or to two, for each value of
    /// ref_mv_idx. The row and the column are in units of 4x4 samples. The second reference is -1
    /// if there is none.
    pub fn find(&self, (row, col): (usize, usize), size: BlockSize, refs: [i8; 2]) -> Vec<[Mv; 2]> {
        let Some(header) = &self.frame.header.inter else { return Vec::new() };
        let trajectories = Trajectories::default();
        let deriver = self.deriver(header, &trajectories);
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

    fn deriver<'d>(
        &'d self,
        header: &'d InterHeader,
        trajectories: &'d Trajectories<'static>,
    ) -> BlockDeriver<'d, 'static> {
        let mut deriver = BlockDeriver::of(&self.frame, header, &self.motion, trajectories);
        deriver.tile_rows = 0..deriver.mi_rows;
        deriver.tile_cols = 0..deriver.mi_cols;
        deriver
    }

    /// Has to come before the first block of each superblock if there are warps.
    pub fn start_superblock(&mut self, (row, col): (usize, usize)) {
        self.first = self.frame.parsed.blocks.len();
        let left = col.checked_sub(SB4).map(|col| self.superblock((row, col)));
        let recent = left.map(|left| self.after[left]).unwrap_or_default();
        let Some(header) = &self.frame.header.inter else { return };
        let trajectories = Trajectories::default();
        let mut deriver = self.deriver(header, &trajectories);
        (deriver.warp_banks, deriver.warp_hits) = recent;
        deriver.start_superblock(self.first, row, col);
        self.recent = (deriver.warp_banks, deriver.warp_hits);
    }

    /// Has to come after the last block of each superblock if there are warps.
    pub fn finish_superblock(&mut self, at: (usize, usize)) {
        let Some(header) = &self.frame.header.inter else { return };
        let trajectories = Trajectories::default();
        let deriver = self.with_warps(header, &trajectories);
        let recent = (deriver.warp_banks, deriver.warp_hits);
        let index = self.superblock(at);
        self.after[index] = recent;
    }

    fn superblock(&self, (row, col): (usize, usize)) -> usize {
        row / SB4 * (self.frame.header.mi_cols as usize).div_ceil(SB4) + col / SB4
    }

    fn with_warps<'d>(
        &'d self,
        header: &'d InterHeader,
        trajectories: &'d Trajectories<'static>,
    ) -> BlockDeriver<'d, 'static> {
        let mut deriver = self.deriver(header, trajectories);
        (deriver.warp_banks, deriver.warp_hits) = self.recent;
        (self.first..self.frame.parsed.blocks.len()).for_each(|i| deriver.update_warp_bank(i));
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
        let trajectories = Trajectories::default();
        let deriver = self.with_warps(header, &trajectories);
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
