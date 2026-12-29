//! Encoding: the parser of the tile data, driven by chosen symbols.
//!
//! The parser finds the context of each symbol; an encoder chooses the value of each one
//! (see [`Symbols`]), and [`TileEncoder`] writes them with the arithmetic encoder.
use crate::block::FramePool;
use crate::symbol::Symbols;
use crate::symbol_writer::SymbolEncoder;
use crate::tile_data::{TileContext, parse_tile};
use crate::{Cdfs, FrameHeader, RefSlots, Result, SequenceHeader};
use std::sync::Arc;

/// One answer of a motion vector: a symbol value or a raw bit, as [`Symbols`] reads them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MvAnswer {
    Sym(usize),
    Bit(bool),
}

/// The answers of read_mv() and the sign bits of read_mvds() for a motion vector
/// difference `mvd` (in 1/8 sample units) at `precision`, mirroring AVM's av2_encode_mv.
/// `mvd` must be a multiple of `1 << (6 - precision)` per component.
pub fn mv_answers(mvd: [i32; 2], precision: u8) -> Vec<MvAnswer> {
    use MvAnswer::*;
    let start_lsb = 6 - precision;
    let sa = (mvd[0].unsigned_abs() >> start_lsb) as usize; // row magnitude
    let sb = (mvd[1].unsigned_abs() >> start_lsb) as usize; // col magnitude
    let index = sa + sb;
    let class = if index < 2 { 0 } else { index.ilog2() as usize };
    let base = if class == 0 { 0 } else { 1usize << class };
    let offset = index - base;
    // num_mv_class = 17 - (6 - precision), split in half; the high set adds (11 + precision) / 2.
    let num_class = (11 + precision) as usize;
    let n0 = num_class / 2;
    let mut out = Vec::new();
    if class < n0 {
        out.push(Sym(0));
        out.push(Sym(class));
    } else {
        out.push(Sym(1));
        out.push(Sym(class - n0));
    }
    if class < 2 {
        out.push(Sym(offset));
    } else if class == 2 {
        // Truncated unary, max 3: a symbol for the first bit, literals after.
        for i in 0..3 {
            out.push(if i == 0 { Sym(usize::from(offset != i)) } else { Bit(offset != i) });
            if offset == i {
                break;
            }
        }
    } else {
        for i in 0..class {
            out.push(Sym((offset >> i) & 1));
        }
    }
    if index > 0 {
        let max_pair = index >> 1;
        let this_pair = if sb <= max_pair { sb } else { index - sb };
        if max_pair > 0 {
            // Truncated quasi-uniform over the pair index, max 2.
            let max_bits = max_pair.min(2);
            let coded = this_pair.min(2);
            for i in 0..max_bits {
                out.push(Sym(usize::from(coded != i)));
                if coded == i {
                    break;
                }
            }
            if max_pair > 2 && this_pair >= 2 {
                // primitive_quniform(max_pair - 1, this_pair - 2), which is ns(max_pair - 1).
                let n = (max_pair - 1) as u32;
                let v = (this_pair - 2) as u32;
                let w = n.ilog2() + 1;
                let m = (1 << w) - n;
                let (lit, extra) =
                    if v < m { (v, None) } else { (m + ((v - m) >> 1), Some((v - m) & 1)) };
                for i in (0..w - 1).rev() {
                    out.push(Bit((lit >> i) & 1 != 0));
                }
                if let Some(bit) = extra {
                    out.push(Bit(bit != 0));
                }
            }
        }
        if !(this_pair == max_pair && index.is_multiple_of(2)) {
            out.push(Sym(usize::from(sb > max_pair)));
        }
    }
    // The sign bits of read_mvds(), for the non-zero components, row then column.
    if mvd[0] != 0 {
        out.push(Bit(mvd[0] < 0));
    }
    if mvd[1] != 0 {
        out.push(Bit(mvd[1] < 0));
    }
    out
}

/// A [`Symbols`] that also produces the bytes it wrote.
pub trait Encode: Symbols {
    fn into_data(self) -> Vec<u8>;
}

/// Chooses each symbol of a tile and writes it with the arithmetic encoder.
pub struct TileEncoder<S> {
    chooser: S,
    encoder: SymbolEncoder,
}

impl<S: Symbols> TileEncoder<S> {
    pub fn new(update_cdfs: bool, chooser: S) -> Self {
        Self { chooser, encoder: SymbolEncoder::new(update_cdfs) }
    }
}

impl<S: Symbols> Symbols for TileEncoder<S> {
    fn symbol<const LEN: usize>(&mut self, cdf: &mut [u16; LEN]) -> usize {
        let symbol = self.chooser.symbol(cdf);
        self.encoder.symbol(cdf, symbol);
        symbol
    }

    fn bit(&mut self) -> bool {
        let bit = self.chooser.bit();
        self.encoder.bit(bit);
        bit
    }

    fn finish(&self) -> Result<()> {
        self.chooser.finish()
    }
}

impl<S: Symbols> Encode for TileEncoder<S> {
    fn into_data(self) -> Vec<u8> {
        self.encoder.finish()
    }
}

/// Encodes one tile of a frame: runs the tile parser with `symbols` choosing each symbol,
/// and returns the tile data and the CDFs at the end of the tile. For a key frame the
/// reference slots are empty.
pub fn encode_tile<S: Encode>(
    seq: &SequenceHeader,
    header: &FrameHeader,
    tile: usize,
    active: bool,
    symbols: S,
) -> Result<(Vec<u8>, Cdfs)> {
    let refs: RefSlots = std::array::from_fn(|_| None);
    let cx = TileContext {
        seq: Arc::new(seq.clone()),
        header: Arc::new(header.clone()),
        cdfs: header.initial_cdfs(seq, &refs)?,
        previous_segment_ids: header.previous_segment_ids(&refs)?,
        ccso_blocks: [None, None, None],
    };
    let mut out = FramePool::default().take(seq, header);
    let (ends, symbols) = parse_tile(&cx, tile, symbols, active, &mut out)?;
    Ok((symbols.into_data(), ends))
}
