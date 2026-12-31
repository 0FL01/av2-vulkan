//! The motion vector candidates of blocks that an encoder is about to code.
use super::field::Trajectories;
use super::stack::Target;
use super::warp::Area;
use super::{
    BlockDeriver, BlockMotion, FrameMotion, MotionDeriver, Mv, SavedMotion, SavedRows, is_reference,
};
use crate::motion::MV_LIMIT;
use crate::{Block, BlockSize, CodedFrame, FrameHeader, ParsedFrame, RefSlots, SequenceHeader};
use std::sync::{Arc, OnceLock};

/// The blocks of a frame with one tile so far, for sequences without warped motion, banks of
/// motion vectors and trajectories.
#[derive(Clone)]
pub struct MotionCandidates {
    frame: CodedFrame,
    motion: FrameMotion,
}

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
        Self { frame, motion }
    }

    /// The first candidates of a block that refers to one frame, or to two, for each value of
    /// ref_mv_idx. The row and the column are in units of 4x4 samples. The second reference is -1
    /// if there is none.
    pub fn find(&self, (row, col): (usize, usize), size: BlockSize, refs: [i8; 2]) -> Vec<[Mv; 2]> {
        let Some(header) = &self.frame.header.inter else { return Vec::new() };
        let trajectories = Trajectories::default();
        let mut deriver = BlockDeriver::of(&self.frame, header, &self.motion, &trajectories);
        deriver.tile_rows = 0..deriver.mi_rows;
        deriver.tile_cols = 0..deriver.mi_cols;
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
        self.motion.blocks.truncate(count);
        self.frame.parsed.block_map[0].fill((row, col), (size.h4(), size.w4()), u32::MAX);
    }

    /// Adds the next block: its references and vectors, or nothing for an intra block.
    pub fn push(
        &mut self,
        (row, col): (usize, usize),
        size: BlockSize,
        motion: Option<([i8; 2], [Mv; 2])>,
    ) {
        let parsed = &mut self.frame.parsed;
        let index = parsed.blocks.len() as u32;
        let mut block = Block::new((row, col), size);
        let mut own = BlockMotion::default();
        if let Some((refs, mvs)) = motion {
            block.is_inter = true;
            block.inter.ref_frame = refs;
            own.mvs = mvs;
        }
        parsed.blocks.push(block);
        parsed.block_map[0].fill((row, col), (size.h4(), size.w4()), index);
        self.motion.blocks.push(OnceLock::from(own));
    }
}
