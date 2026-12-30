//! Turns the decisions of an encoder into the symbols of a tile, and these into its data.
use crate::block::BlockSize;
use crate::symbol_writer::Replay;
use crate::tile_data::{
    allowed_halves, intra_y_mode, max_level, parse_tile, TileContext, DEFAULT_MODE_LIST_UV,
    LF_NUM_BASE_LEVELS, NUM_BASE_LEVELS,
};
use crate::{Cdfs, FrameHeader, ParsedFrame, RefSlots, Result, SequenceHeader};
use av2_dsp::intra::mode;
use av2_dsp::scan::{scan, TxClass};
use av2_dsp::transform::TxSize;
use std::sync::Arc;

/// The symbols of a tile in the order of the syntax: one value for each symbol and each bit
/// of a literal. The functions follow those of the parser. They do not check that the
/// syntax element is present at this place, but [`TileSymbols::encode`] fails if the numbers
/// of symbols differ.
#[derive(Clone, Debug, Default)]
pub struct TileSymbols(Vec<u8>);

/// How a block is divided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockPartition {
    None,
    /// An upper and a lower half
    Horz,
    /// A left and a right half
    Vert,
}

impl TileSymbols {
    fn push(&mut self, symbol: usize) {
        self.0.push(symbol as u8);
    }

    fn literal(&mut self, bits: u32, value: u32) {
        self.0.extend((0..bits).rev().map(|bit| (value >> bit & 1) as u8));
    }

    /// Needs a block inside the frame with 8x8 to 64x64 samples, and a sequence without
    /// separate trees and extended partitions. Blocks 8 times as long as wide cannot be divided.
    pub fn partition(&mut self, size: BlockSize, partition: BlockPartition) {
        let allowed = allowed_halves(size);
        if allowed == [false; 2] {
            return debug_assert_eq!(partition, BlockPartition::None);
        }
        self.push(usize::from(partition != BlockPartition::None));
        if partition != BlockPartition::None && allowed == [true; 2] {
            self.push(usize::from(partition == BlockPartition::Vert));
        }
    }

    /// The luma mode of an intra block, as in [`Block::joint_mode`](crate::Block). `near` are
    /// those of the blocks that cover the last sample to the left and the last one above, or 0
    /// if they are not in this tile.
    pub fn y_mode(&mut self, size: BlockSize, joint_mode: u8, near: [u8; 2]) {
        let index = (0..61).find(|&index| intra_y_mode(index, size, near) == Ok(joint_mode));
        let index = index.expect("joint modes are less than 61");
        if let Some(rest) = index.checked_sub(13) {
            self.push(1 + rest / 16);
            self.literal(4, rest as u32 % 16);
        } else {
            self.push(0);
            self.push(index.min(7));
            if index >= 7 {
                self.push(index - 7);
            }
        }
    }

    /// The mode of the chroma planes, for a sequence without chroma from luma. A directional
    /// mode has the angle of the luma mode if it is the same.
    pub fn uv_mode(&mut self, uv_mode: u8, y_mode: u8) {
        let first = Some(y_mode).filter(|&mode| mode::is_directional(mode));
        let rest = DEFAULT_MODE_LIST_UV.into_iter().filter(|&m| Some(m) != first);
        let index = first.into_iter().chain(rest).position(|m| m == uv_mode);
        let index = index.expect("a mode of chroma planes");
        self.push(index.min(7));
        if index >= 7 {
            self.literal(3, index as u32 - 7);
        }
    }

    /// The quantized coefficients of a DCT, in the layout of [`TxSize::coded_dims`]. Needs a
    /// frame without a choice of transform types, trellis coded quantization and parity
    /// hiding.
    pub fn coefs(&mut self, chroma: bool, size: TxSize, coefs: &[i32]) {
        let (w, h) = size.coded_dims();
        assert_eq!(coefs.len(), w * h);
        let scan = scan(w.ilog2(), h.ilog2(), TxClass::TwoD);
        let last = scan.iter().rposition(|&pos| coefs[usize::from(pos)] != 0);
        self.push(usize::from(last.is_none()));
        let Some(last) = last else { return };
        self.eob(last + 1, w * h);

        let is_low =
            |pos: usize| TxClass::TwoD.is_low_frequency(pos / w, pos % w, usize::from(chroma));
        for (c, &pos) in scan[..=last].iter().enumerate().rev() {
            let pos = usize::from(pos);
            let level = coefs[pos].unsigned_abs() as usize;
            let low = is_low(pos);
            let base = usize::from(if low { LF_NUM_BASE_LEVELS } else { NUM_BASE_LEVELS }) + 1;
            self.push(level.min(base) - usize::from(c == last));
            if level >= base && !(low && chroma) {
                self.push((level - base).min(3));
            }
        }
        let mut average = 0;
        for &pos in scan[..=last].iter().rev() {
            let pos = usize::from(pos);
            let (coef, level) = (coefs[pos], coefs[pos].unsigned_abs());
            if coef == 0 {
                continue;
            }
            self.push(usize::from(coef < 0));
            if let Some(high) = level.checked_sub(max_level(is_low(pos), chroma).into()) {
                self.high_range(high, average);
                average = (high + average) >> 1;
            }
        }
    }

    /// The number of coefficients up to the last one that is not zero
    fn eob(&mut self, eob: usize, count: usize) {
        let class = if eob == 1 { 1 } else { (eob - 1).ilog2() as usize + 2 };
        let long_bits = match count.ilog2() {
            ..=7 => 0,
            8 => 1,
            _ => 2,
        };
        if long_bits > 0 && class >= 8 {
            self.push(7);
            self.literal(long_bits, class as u32 - 8);
        } else {
            self.push(class - 1);
        }
        if class >= 3 {
            self.literal(class as u32 - 2, (eob - 1 - (1 << (class - 2))) as u32);
        }
    }

    /// The counterpart of read_high_range()
    fn high_range(&mut self, value: u32, predicted: u32) {
        let m = predicted.max(1).ilog2().clamp(1, 6);
        let max = (m + 4).min(6);
        let q = value >> m;
        if q < max {
            self.literal(q + 1, 1);
            return self.literal(m, value & ((1 << m) - 1));
        }
        self.literal(max, 0);
        let k = m + 1;
        let rest = value - (max << m) + (1 << k);
        let length = rest.ilog2();
        self.literal(length - k + 1, 1);
        self.literal(length, rest - (1 << length));
    }

    /// Returns the data of a tile of a key frame, and what a decoder reads from it. `tile`
    /// counts in raster order.
    pub fn encode(
        &self,
        seq: &Arc<SequenceHeader>,
        header: &Arc<FrameHeader>,
        tile: usize,
    ) -> Result<(Vec<u8>, ParsedFrame)> {
        let refs = RefSlots::default();
        let cx = TileContext {
            seq: seq.clone(),
            header: header.clone(),
            cdfs: header.initial_cdfs(seq, &refs)?,
            previous_segment_ids: None,
            ccso_blocks: Default::default(),
        };
        let mut parsed = ParsedFrame::new(seq, header);
        let symbols = Replay::new(&self.0, !header.disable_cdf_update);
        let (_, symbols): (Cdfs, _) = parse_tile(&cx, tile, symbols, true, &mut parsed)?;
        Ok((symbols.into_data(), parsed))
    }
}
