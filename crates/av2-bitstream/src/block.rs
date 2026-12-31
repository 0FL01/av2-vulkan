//! Block sizes, prediction modes and the parsed form of a frame.
use crate::frame::WienerNs;
use crate::tables::lookup::*;
use crate::{FrameHeader, InterHeader, SequenceHeader};
pub use av2_dsp::intra::mode;
use av2_dsp::transform::TxSize;
use std::{
    ops::Range,
    sync::{Arc, Mutex, MutexGuard, atomic::AtomicUsize},
};

/// MiSize, in the order of the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockSize(u8);

macro_rules! block_sizes {
    ($($name:ident = $index:literal),* $(,)?) => { $(pub const $name: Self = Self($index);)* };
}

impl BlockSize {
    block_sizes! {
        B4X4 = 0, B4X8 = 1, B8X4 = 2, B8X8 = 3, B8X16 = 4, B16X8 = 5, B16X16 = 6, B16X32 = 7,
        B32X16 = 8, B32X32 = 9, B32X64 = 10, B64X32 = 11, B64X64 = 12, B64X128 = 13, B128X64 = 14,
        B128X128 = 15, B128X256 = 16, B256X128 = 17, B256X256 = 18, B4X16 = 19, B16X4 = 20,
        B8X32 = 21, B32X8 = 22, B16X64 = 23, B64X16 = 24, B4X32 = 25, B32X4 = 26, B8X64 = 27,
        B64X8 = 28,
    }
    pub const COUNT: usize = 29;

    /// The block size with this width and height in samples
    pub fn from_dims((w, h): (usize, usize)) -> Option<Self> {
        (0..Self::COUNT as u8)
            .filter_map(Self::from_index)
            .find(|s| (s.width(), s.height()) == (w, h))
    }

    /// `None` for BLOCK_INVALID.
    pub fn from_index(index: u8) -> Option<Self> {
        (usize::from(index) < Self::COUNT).then_some(Self(index))
    }

    pub fn index(self) -> usize {
        self.0.into()
    }

    /// log2 of the width in 4x4 units.
    pub fn w4_log2(self) -> u32 {
        MI_WIDTH_LOG2[self.index()].into()
    }

    pub fn h4_log2(self) -> u32 {
        MI_HEIGHT_LOG2[self.index()].into()
    }

    /// Width in 4x4 units.
    pub fn w4(self) -> usize {
        1 << self.w4_log2()
    }

    pub fn h4(self) -> usize {
        1 << self.h4_log2()
    }

    /// Width in samples.
    pub fn width(self) -> usize {
        4 << self.w4_log2()
    }

    pub fn height(self) -> usize {
        4 << self.h4_log2()
    }

    pub fn max_tx_size(self) -> TxSize {
        TxSize::from_index(MAX_TX_SIZE_RECT[self.index()].into()).unwrap()
    }

    /// Subsampled_Size
    pub fn subsampled(self, (ss_x, ss_y): (u32, u32)) -> Option<Self> {
        Self::from_index(SUBSAMPLED[ss_x as usize][ss_y as usize][self.index()])
    }
}

/// The indices for [`BlockSize::subsampled`], by the shifts of both dimensions.
static SUBSAMPLED: [[[u8; BlockSize::COUNT]; 2]; 2] = [
    [subsampled_sizes(0, 0), subsampled_sizes(0, 1)],
    [subsampled_sizes(1, 0), subsampled_sizes(1, 1)],
];

const fn subsampled_sizes(ss_x: u8, ss_y: u8) -> [u8; BlockSize::COUNT] {
    let mut sizes = [u8::MAX; BlockSize::COUNT];
    let mut i = 0;
    while i < sizes.len() {
        let (w, h) = (MI_WIDTH_LOG2[i], MI_HEIGHT_LOG2[i]);
        // A dimension of 4 samples can only be halved together with the other one.
        let invalid = i != 0 && (ss_x > ss_y && w == 0 || ss_y > ss_x && h == 0);
        let (w, h) = (w.saturating_sub(ss_x), h.saturating_sub(ss_y));
        let mut s = 0;
        while s < sizes.len() && !invalid {
            if MI_WIDTH_LOG2[s] == w && MI_HEIGHT_LOG2[s] == h {
                sizes[i] = s as u8;
            }
            s += 1;
        }
        i += 1;
    }
    sizes
}

/// cfl_index with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Cfl {
    /// CflAlphaU, CflAlphaV
    Explicit(i8, i8),
    Derived,
    /// cfl_mh_dir
    Multi(u8),
}

/// use_dip with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dip {
    pub transpose: bool,
    pub mode: u8,
}

/// The luma palette of a block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Palette {
    /// PaletteSizeY; zero if the block has no palette.
    pub size: u8,
    pub colors: [u16; 8],
    /// Start of ColorMapY in [`ParsedFrame::color_maps`], with the stride of the block.
    pub map: u32,
}

/// Values of RefFrame; the others are indices in `ref_frame_idx`.
pub mod ref_frame {
    pub const NONE: i8 = -1;
    pub const TIP: i8 = 7;
    pub const INTRA: i8 = 8;
}

/// Values of YMode for inter blocks.
pub mod inter_mode {
    pub const NEARMV: u8 = 14;
    pub const GLOBALMV: u8 = 15;
    pub const NEWMV: u8 = 16;
    pub const WARPMV: u8 = 17;
    pub const WARP_NEWMV: u8 = 18;
    pub const NEAR_NEARMV: u8 = 19;
    pub const NEAR_NEWMV: u8 = 20;
    pub const NEW_NEARMV: u8 = 21;
    pub const GLOBAL_GLOBALMV: u8 = 22;
    pub const NEW_NEWMV: u8 = 23;
    pub const JOINT_NEWMV: u8 = 24;

    pub fn has_nearmv(mode: u8) -> bool {
        matches!(mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV)
    }

    pub fn has_newmv(mode: u8) -> bool {
        matches!(mode, NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | WARP_NEWMV | JOINT_NEWMV)
    }
}

/// How two predictions are combined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompoundType {
    #[default]
    Average,
    /// WedgeIndex and wedge_sign
    Wedge { index: u8, sign: bool },
    /// COMPOUND_DIFFWTD with mask_type
    DiffWeighted { inverse: bool },
    /// A smooth transition from an intra prediction.
    Intra,
}

/// use_bawp with its parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bawp {
    /// explicit_bawp_scale
    pub scale: Option<u8>,
    pub chroma: bool,
}

/// Modes of an inter block as they are coded. Motion vectors are derived later.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterBlock {
    pub skip_mode: bool,
    /// RefFrame, see [`ref_frame`]
    pub ref_frame: [i8; 2],
    pub motion_mode: u8,
    pub use_optflow: bool,
    pub use_refinemv: bool,
    /// IsAdaptiveMvd
    pub use_amvd: bool,
    pub most_probable_precision: bool,
    pub mv_precision: u8,
    pub interp_filter: u8,
    /// RefWarpIdx
    pub warp_idx: u8,
    pub warpmv_with_mvd: bool,
    pub jmvd_scale_mode: u8,
    /// CwpIdx; blocks in skip mode take it from the motion vector candidate.
    pub cwp: i8,
    /// RefMvIdx, or RefMvIdx0 and RefMvIdx1
    pub drl: [u8; 2],
    /// diffMvs in units of 1/8 sample: row, column
    pub mvd: [[i32; 2]; 2],
    /// What read_warp_delta() adds to the parameters 2 to 5.
    pub warp_delta: Option<[i32; 4]>,
    pub bawp: Option<Bawp>,
    pub interintra_mode: Option<u8>,
    /// Available 4x4 units above right and below left of the luma and the chroma block,
    /// if there is an interintra_mode.
    pub intra_corners: [(u8, u8); 2],
    pub compound_type: CompoundType,
    /// Set for intra block copy. The block then has no reference frame, and the intra
    /// modes DC.
    pub intrabc: Option<IntraBc>,
}

/// read_intrabc_info(). The motion vector difference is in [`InterBlock`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntraBc {
    /// Whether there is a motion vector difference: the opposite of intrabc_mode.
    pub has_mvd: bool,
    /// MvPrecision
    pub precision: u8,
    /// morph_pred
    pub morph: bool,
}

impl InterBlock {
    pub const CWP_EQUAL: i8 = 8;

    /// The values that an intra block stores for its neighbors.
    pub fn intra(mv_precision: u8) -> Self {
        Self {
            skip_mode: false,
            ref_frame: [ref_frame::INTRA, ref_frame::NONE],
            motion_mode: 0,
            use_optflow: false,
            use_refinemv: false,
            use_amvd: false,
            most_probable_precision: false,
            mv_precision,
            interp_filter: 0,
            warp_idx: 0,
            warpmv_with_mvd: false,
            jmvd_scale_mode: 0,
            cwp: Self::CWP_EQUAL,
            drl: [0; 2],
            mvd: [[0; 2]; 2],
            warp_delta: None,
            bawp: None,
            interintra_mode: None,
            intra_corners: [(0, 0); 2],
            compound_type: CompoundType::Average,
            intrabc: None,
        }
    }

    /// has_second_drl()
    pub fn has_second_drl(&self, mode: u8, header: &InterHeader) -> bool {
        // Without a flag for each block, use_optflow is only set after this matters.
        matches!(mode, inter_mode::NEAR_NEARMV | inter_mode::NEAR_NEWMV)
            && !self.skip_mode
            && !(self.use_optflow && header.opfl_refine == crate::OpflRefine::Switchable)
    }

    /// comp_group_idx of a compound block
    pub(crate) fn masked_compound(&self) -> bool {
        self.compound_type != CompoundType::Average
    }

    /// baseList of a block with JOINT_NEWMV: the more distant reference.
    pub fn joint_base_list(&self, header: &InterHeader) -> bool {
        let [a, b] = self.ref_frame.map(|r| header.frame_distance[r as usize].abs());
        let [restricted_a, restricted_b] = self.ref_frame.map(|r| header.is_restricted(r as usize));
        a < b || !restricted_a && restricted_b
    }
}

/// Modes of one coding block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub mi_row: u16,
    pub mi_col: u16,
    pub size: BlockSize,
    /// False in the chroma partition tree.
    pub has_luma: bool,
    pub has_chroma: bool,
    pub chroma_mi_row: u16,
    pub chroma_mi_col: u16,
    pub chroma_mi_size: BlockSize,
    pub segment_id: u8,
    pub lossless: bool,
    /// CurrentQIndex
    pub q_index: u16,
    pub y_mode: u8,
    pub angle_delta_y: i8,
    /// IntraJointMode
    pub joint_mode: u8,
    pub use_dpcm_y: bool,
    pub uv_mode: u8,
    pub angle_delta_uv: i8,
    pub use_dpcm_uv: bool,
    pub cfl: Cfl,
    pub fsc_mode: bool,
    pub mrl_index: u8,
    pub mrl_sec_index: bool,
    pub dip: Option<Dip>,
    pub palette: Palette,
    pub is_inter: bool,
    /// skip_flag
    pub skip: bool,
    pub inter: InterBlock,
    /// Index of its first transform block in [`ParsedFrame::tx_blocks`].
    pub first_tx: u32,
}

impl Block {
    /// A block with the values that elements have before they are read. The row and the column are
    /// in units of 4x4 samples.
    pub(crate) fn new((row, col): (usize, usize), size: BlockSize) -> Self {
        Self {
            mi_row: row as u16,
            mi_col: col as u16,
            size,
            has_luma: true,
            has_chroma: true,
            chroma_mi_row: row as u16,
            chroma_mi_col: col as u16,
            chroma_mi_size: size,
            segment_id: 0,
            lossless: false,
            q_index: 0,
            y_mode: mode::DC,
            angle_delta_y: 0,
            joint_mode: 0,
            use_dpcm_y: false,
            uv_mode: mode::DC,
            angle_delta_uv: 0,
            use_dpcm_uv: false,
            cfl: Cfl::Derived,
            fsc_mode: false,
            mrl_index: 0,
            mrl_sec_index: false,
            dip: None,
            palette: Palette::default(),
            is_inter: false,
            skip: false,
            inter: InterBlock::intra(3),
            first_tx: 0,
        }
    }
}

/// How a transform block combines the two chroma planes.
pub type CctxType = u8;

/// One step of the reconstruction: an intra prediction, then a residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TxBlock {
    /// Index in [`ParsedFrame::blocks`].
    pub block: u32,
    pub plane: u8,
    pub size: TxSize,
    /// Position in samples of the plane.
    pub x: u16,
    pub y: u16,
    pub have_left: bool,
    pub have_above: bool,
    /// Decoded 4x4 units to the right of the row above and below the left column.
    pub above_right: u8,
    pub below_left: u8,
    pub tx_type: u8,
    /// sec_tx_type and most_probable_stx_set
    pub sec_tx_type: u8,
    pub stx_set: u8,
    /// Zero, or the rotation between the planes in `coefs`.
    pub cctx_type: CctxType,
    /// The dequantized coefficients. Without a rotation only the first is used; with one
    /// they belong to U and V.
    pub coefs: [Option<CoefRange>; 2],
}

/// Coefficients of a transform block in [`ParsedFrame::coefs`]: the first columns of its
/// first rows, row by row. All others are zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoefRange {
    pub start: u32,
    pub columns: u8,
    pub rows: u8,
}

/// Transform block for the deblocking filter. Packed into one word, because there are many.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct TxInfo(pub(crate) u32);

impl TxInfo {
    /// `at` is TxRowBase and TxColBase, in luma 4x4 units.
    pub fn new(size: TxSize, at: (usize, usize), skip: bool) -> Self {
        let position = (at.0 as u32 & 0xff) << 8 | (at.1 as u32 & 0xff) << 16;
        let (w, h) = size.log2_dims();
        Self(w | h << 3 | position | u32::from(skip) << 24)
    }

    /// log2 of the width and height in samples.
    pub fn log2_dims(self) -> (u32, u32) {
        (self.0 & 7, self.0 >> 3 & 7)
    }

    /// The low bits of the position, which differ between blocks that touch.
    pub fn position(self) -> u32 {
        self.0 >> 8 & 0xffff
    }

    /// LrTxSkip; luma only.
    pub fn skip(self) -> bool {
        self.0 >> 24 != 0
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LrUnit {
    pub restoration_type: crate::RestorationType,
    /// Set if the filter is not signalled at the frame level.
    pub wiener: WienerNs,
}

/// A two dimensional array.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Grid<T> {
    pub cols: usize,
    pub rows: usize,
    data: Vec<T>,
}

impl<T: Copy> Grid<T> {
    pub fn new(rows: usize, cols: usize, value: T) -> Self {
        Self { cols, rows, data: vec![value; rows * cols] }
    }

    /// Like `new`, but uses the same memory again.
    pub(crate) fn reset(&mut self, rows: usize, cols: usize, value: T) {
        (self.rows, self.cols) = (rows, cols);
        self.data.clear();
        self.data.resize(rows * cols, value);
    }

    /// Like `reset`, but leaves any values in place that were there before.
    fn resize(&mut self, rows: usize, cols: usize)
    where
        T: Default,
    {
        (self.rows, self.cols) = (rows, cols);
        self.data.resize(rows * cols, T::default());
    }

    #[inline]
    pub fn at(&self, row: usize, col: usize) -> T {
        debug_assert!(col < self.cols);
        self.data[row * self.cols + col]
    }

    pub fn row(&self, row: usize) -> &[T] {
        &self.data[row * self.cols..][..self.cols]
    }

    /// Adds the rows of a grid of the same width.
    pub(crate) fn append(&mut self, mut other: Self) {
        debug_assert_eq!(self.cols, other.cols);
        self.rows += other.rows;
        self.data.append(&mut other.data);
    }

    pub fn row_mut(&mut self, row: usize) -> &mut [T] {
        &mut self.data[row * self.cols..][..self.cols]
    }

    pub fn set(&mut self, row: usize, col: usize, value: T) {
        debug_assert!(col < self.cols);
        self.data[row * self.cols + col] = value;
    }

    /// Copies an area, clipped to the array, from an array with the same size.
    fn copy(&mut self, from: &Self, [rows, cols]: [Range<usize>; 2], change: impl Fn(T) -> T) {
        let cols = cols.start.min(self.cols)..cols.end.min(self.cols);
        for row in rows.start..rows.end.min(self.rows) {
            let start = row * self.cols;
            let (to, from) = (&mut self.data[start..], &from.data[start..]);
            for (to, &from) in to[cols.clone()].iter_mut().zip(&from[cols.clone()]) {
                *to = change(from);
            }
        }
    }

    /// Fills a rectangle, clipped to the array.
    pub fn fill(&mut self, (row, col): (usize, usize), (h, w): (usize, usize), value: T) {
        let end = (col + w).min(self.cols);
        for r in row..(row + h).min(self.rows) {
            if col < end {
                self.data[r * self.cols + col..r * self.cols + end].fill(value);
            }
        }
    }
}

#[derive(Debug, Default)]
struct PoolEntries {
    frames: Vec<(ParsedFrame, usize)>,
    bytes: usize,
}

/// Memory of parsed frames that are not needed any more. Allocating it for each frame
/// would take longer than parsing a small one.
#[derive(Clone, Debug, Default)]
pub(crate) struct FramePool {
    unused: Arc<Mutex<PoolEntries>>,
    /// Counts the frames of the stream whose tiles are being parsed.
    pub parsing: Arc<AtomicUsize>,
}

impl FramePool {
    /// Enough for the frames between the parser and the reconstruction.
    const MAX_FRAMES: usize = 40;
    /// Cap pooled memory so huge malformed frames do not pin gigabytes in the pool.
    const MAX_POOL_BYTES: usize = 256 << 20;

    pub fn take(&self, seq: &SequenceHeader, h: &FrameHeader) -> ParsedFrame {
        let mut pool = self.frames();
        let mut frame = match pool.frames.pop() {
            Some((frame, bytes)) => {
                pool.bytes = pool.bytes.saturating_sub(bytes);
                frame
            }
            None => ParsedFrame::default(),
        };
        drop(pool);
        frame.reset(seq, h);
        frame
    }

    pub fn put(&self, frame: ParsedFrame) {
        let bytes = frame.approx_bytes();
        let mut pool = self.frames();
        if pool.frames.len() < Self::MAX_FRAMES
            && pool.bytes.saturating_add(bytes) <= Self::MAX_POOL_BYTES
        {
            pool.bytes += bytes;
            pool.frames.push((frame, bytes));
        }
    }

    fn frames(&self) -> MutexGuard<'_, PoolEntries> {
        self.unused.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Lengths of the lists of a [`ParsedFrame`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ListEnds {
    blocks: usize,
    tx_blocks: usize,
    tx_areas: [usize; 2],
    coefs: usize,
    color_maps: usize,
}

/// Size of the blocks of [`ParsedFrame::ccso_blocks`] in 4x4 luma units.
fn ccso_unit(h: &FrameHeader) -> usize {
    1 << (h.ccso_luma_size_log2.max(6) - 2)
}

/// Size of the blocks of [`ParsedFrame::gdf_blocks`] in 4x4 luma units.
fn gdf_unit(h: &FrameHeader) -> usize {
    h.gdf.as_ref().map_or(32, |gdf| gdf.block_size as usize / 4)
}

/// The rows or columns of restoration units in a tile, which spans `tile` in 4x4 luma
/// units. `unit` is the size of a restoration unit in samples of the plane.
pub(crate) fn lr_units(tile: &Range<usize>, ss: u32, unit: usize) -> Range<usize> {
    let count = ((((tile.end - tile.start) * 4) >> ss) + unit / 2) / unit;
    let first = ((tile.start * 4) >> ss) / unit;
    first..first + count.max(1)
}

/// Everything that reconstruction and filtering need from the tile data.
#[derive(Clone, Debug, Default)]
pub struct ParsedFrame {
    pub blocks: Vec<Block>,
    /// In reconstruction order within each tile.
    pub tx_blocks: Vec<TxBlock>,
    /// Dequant arrays, `min(32, width)` values per row.
    pub coefs: Vec<i32>,
    pub color_maps: Vec<u8>,
    /// Index in `blocks` for each 4x4 luma unit: the luma block, the chroma block.
    pub block_map: [Grid<u32>; 2],
    /// The transform blocks of luma, and those of each chroma plane, also without residual.
    /// Each is made of the column and, from bit 16, the row in 4x4 units of the plane, and the
    /// bits of a [`TxInfo`].
    pub tx_areas: [Vec<[u32; 2]>; 2],
    /// Per 64x64 block; -1 if CDEF is off.
    pub cdef_idx: Grid<i8>,
    /// ccso_blk for each plane.
    pub ccso_blocks: [Grid<bool>; 3],
    /// use_gdf
    pub gdf_blocks: Grid<bool>,
    /// Per 64x64 block: false if bru_mode is not BRU_ACTIVE, so that the block is a copy.
    pub active: Grid<bool>,
    pub lr_units: [Grid<LrUnit>; 3],
}

impl ParsedFrame {
    pub(crate) fn new(seq: &SequenceHeader, h: &FrameHeader) -> Self {
        let mut frame = Self::default();
        frame.reset(seq, h);
        frame
    }

    /// The coefficients of a transform block with the given number of columns and rows.
    pub fn coefs_in(&self, range: CoefRange, (w, h): (usize, usize)) -> Vec<i32> {
        let columns = usize::from(range.columns);
        let stored = self.coefs[range.start as usize..].chunks(columns);
        let mut coefs = vec![0; w * h];
        for (row, stored) in coefs.chunks_mut(w).zip(stored).take(range.rows.into()) {
            row[..columns].copy_from_slice(stored);
        }
        coefs
    }

    /// The transform block of each 4x4 unit of a plane, which has `size` (rows, columns).
    pub fn tx_map(&self, plane: usize, size: (usize, usize)) -> Grid<TxInfo> {
        let mut map = Grid::new(size.0, size.1, TxInfo::default());
        for &[at, info] in &self.tx_areas[plane.min(1)] {
            let info = TxInfo(info);
            let (w, h) = info.log2_dims();
            let at = ((at >> 16) as usize, at as usize & 0xffff);
            map.fill(at, (1 << h >> 2, 1 << w >> 2), info);
        }
        map
    }

    /// SegmentIds
    pub fn segment_ids(&self) -> Grid<u8> {
        let map = &self.block_map[0];
        let data = map
            .data
            .iter()
            .map(|&i| self.blocks.get(i as usize).map_or(0, |b| b.segment_id))
            .collect();
        Grid { cols: map.cols, rows: map.rows, data }
    }

    /// Approximate heap bytes retained by this frame's buffers.
    pub(crate) fn approx_bytes(&self) -> usize {
        fn grid_bytes<T>(g: &Grid<T>) -> usize {
            g.data.capacity() * size_of::<T>()
        }
        self.blocks.capacity() * size_of::<Block>()
            + self.tx_blocks.capacity() * size_of::<TxBlock>()
            + self.coefs.capacity() * size_of::<i32>()
            + self.color_maps.capacity() * size_of::<u8>()
            + self.block_map.iter().map(grid_bytes).sum::<usize>()
            + self.tx_areas.iter().map(|v| v.capacity() * size_of::<[u32; 2]>()).sum::<usize>()
            + grid_bytes(&self.cdef_idx)
            + self.ccso_blocks.iter().map(grid_bytes).sum::<usize>()
            + grid_bytes(&self.gdf_blocks)
            + grid_bytes(&self.active)
            + self.lr_units.iter().map(grid_bytes).sum::<usize>()
    }

    /// Moves the contents of a tile from `other`, which has the same size. `bounds` are the
    /// rows and columns of the tile in 4x4 units. `tile` lists where its part of each
    /// list in `other` starts and ends.
    pub(crate) fn add_tile(
        &mut self,
        (seq, h): (&SequenceHeader, &FrameHeader),
        other: &Self,
        [rows, cols]: [Range<usize>; 2],
        tile: Range<ListEnds>,
    ) {
        let (from, to) = (tile.start, tile.end);
        let base = self.list_ends();
        // Positions in the lists move by the difference of the starts, which can be negative.
        let shift = |position: u32, from: usize, base: usize| position - from as u32 + base as u32;
        self.blocks.extend(other.blocks[from.blocks..to.blocks].iter().cloned().map(|mut b| {
            b.first_tx = shift(b.first_tx, from.tx_blocks, base.tx_blocks);
            if b.palette.size > 0 {
                b.palette.map = shift(b.palette.map, from.color_maps, base.color_maps);
            }
            b
        }));
        self.tx_blocks.extend(other.tx_blocks[from.tx_blocks..to.tx_blocks].iter().map(|tx| {
            let coefs = tx.coefs.map(|range| {
                let moved = |r: CoefRange| shift(r.start, from.coefs, base.coefs);
                range.map(|r| CoefRange { start: moved(r), ..r })
            });
            TxBlock { block: shift(tx.block, from.blocks, base.blocks), coefs, ..*tx }
        }));
        for (i, areas) in self.tx_areas.iter_mut().enumerate() {
            areas.extend_from_slice(&other.tx_areas[i][from.tx_areas[i]..to.tx_areas[i]]);
        }
        self.coefs.extend_from_slice(&other.coefs[from.coefs..to.coefs]);
        self.color_maps.extend_from_slice(&other.color_maps[from.color_maps..to.color_maps]);

        let area = [rows.clone(), cols.clone()];
        for (map, other) in self.block_map.iter_mut().zip(&other.block_map) {
            map.copy(other, area.clone(), |i| {
                // Chroma has no blocks in monochrome frames.
                if i as usize >= from.blocks { shift(i, from.blocks, base.blocks) } else { 0 }
            });
        }
        let ss = seq.chroma_format.subsampling();
        let units = |size: usize| {
            [rows.clone(), cols.clone()].map(|r| r.start.div_ceil(size)..r.end.div_ceil(size))
        };
        for plane in 0..3 {
            let (ss_x, ss_y) = if plane > 0 { ss } else { (0, 0) };
            let area = units(ccso_unit(h));
            self.ccso_blocks[plane].copy(&other.ccso_blocks[plane], area, |on| on);
            let unit = h.lr[plane].unit_size.max(32) as usize;
            let area = [lr_units(&rows, ss_y, unit), lr_units(&cols, ss_x, unit)];
            self.lr_units[plane].copy(&other.lr_units[plane], area, |unit| unit);
        }
        self.cdef_idx.copy(&other.cdef_idx, units(16), |index| index);
        self.active.copy(&other.active, units(16), |active| active);
        self.gdf_blocks.copy(&other.gdf_blocks, units(gdf_unit(h)), |on| on);
    }

    /// The current lengths of the lists.
    pub(crate) fn list_ends(&self) -> ListEnds {
        ListEnds {
            blocks: self.blocks.len(),
            tx_blocks: self.tx_blocks.len(),
            tx_areas: self.tx_areas.each_ref().map(Vec::len),
            coefs: self.coefs.len(),
            color_maps: self.color_maps.len(),
        }
    }

    /// Makes room for a new frame.
    pub(crate) fn reset(&mut self, seq: &SequenceHeader, h: &FrameHeader) {
        let (rows, cols) = (h.mi_rows as usize, h.mi_cols as usize);
        let (ss_x, ss_y) = seq.chroma_format.subsampling();
        let units = |size: usize| (rows.div_ceil(size), cols.div_ceil(size));
        let (cdef_rows, cdef_cols) = units(16);
        let (ccso_rows, ccso_cols) = units(ccso_unit(h));
        let (gdf_rows, gdf_cols) = units(gdf_unit(h));
        self.blocks.clear();
        self.tx_blocks.clear();
        self.tx_areas.iter_mut().for_each(Vec::clear);
        self.coefs.clear();
        self.color_maps.clear();
        // Blocks cover the whole frame, but chroma has none in monochrome frames.
        let planes = if seq.chroma_format == crate::ChromaFormat::Monochrome { 1 } else { 3 };
        self.block_map[0].resize(rows, cols);
        self.block_map[0].data.fill(0);
        self.block_map[1].resize(rows, cols);
        if planes == 1 {
            self.block_map[1].data.fill(0);
        }
        self.cdef_idx.reset(cdef_rows, cdef_cols, -1);
        self.ccso_blocks.iter_mut().for_each(|blocks| blocks.reset(ccso_rows, ccso_cols, false));
        self.gdf_blocks.reset(gdf_rows, gdf_cols, true);
        self.active.reset(cdef_rows, cdef_cols, true);
        for plane in 0..3 {
            let (x, y) = if plane > 0 { (ss_x, ss_y) } else { (0, 0) };
            let unit = h.lr[plane].unit_size.max(32) as usize;
            // Tiles round their number of units on their own, hence the extra unit.
            let count = |size: usize| size / unit + 2;
            let units = &mut self.lr_units[plane];
            units.reset(count((rows * 4) >> y), count((cols * 4) >> x), LrUnit::default());
        }
    }
}
