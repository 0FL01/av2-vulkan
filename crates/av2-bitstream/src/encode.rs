//! Encoding: the parser of the tile data, driven by chosen symbols.
//!
//! The parser finds the context of each symbol; an encoder chooses the value of each one
//! (see [`Symbols`]), and [`TileEncoder`] writes them with the arithmetic encoder.
use crate::block::FramePool;
use crate::symbol::Symbols;
use crate::symbol_writer::SymbolEncoder;
use crate::tile_data::{parse_tile, TileContext};
use crate::{Cdfs, FrameHeader, RefSlots, Result, SequenceHeader};
use std::sync::Arc;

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
