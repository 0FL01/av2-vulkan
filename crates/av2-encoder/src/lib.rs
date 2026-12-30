//! An encoder for AV2 that runs on the CPU, as a model for one on the GPU.
//!
//! Its stages are made for a device that works on many blocks at the same time:
//!
//! 1. [`analysis`] divides each superblock into blocks and chooses their modes. It predicts
//!    from the source instead of the decoded samples, so that all blocks are independent.
//! 2. [`recon`] predicts the blocks from decoded samples and quantizes the residual.
//! 3. The symbols are made from the results, and written with the parser of the decoder.
#![forbid(unsafe_code)]

mod analysis;
mod recon;
mod transform;

use av2_bitstream::*;
use av2_dsp::plane::Plane;
use rayon::prelude::*;
use std::sync::Arc;

/// Width and height of a superblock in luma samples
const SUPERBLOCK: usize = 64;

/// The samples of a frame with 4:2:0 chroma.
#[derive(Clone, Debug)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub planes: [Plane; 3],
}

impl Picture {
    /// Extends the planes to whole superblocks with copies of the last samples.
    fn padded(&self) -> [Plane; 3] {
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK);
        std::array::from_fn(|i| {
            let ss = usize::from(i > 0);
            let source = &self.planes[i];
            let (w, h) = (self.width.div_ceil(1 << ss), self.height.div_ceil(1 << ss));
            let mut plane = Plane::new(coded(self.width) >> ss, coded(self.height) >> ss);
            for y in 0..plane.height {
                let row = &source.row(y.min(h - 1))[..w];
                let width = plane.width;
                let target = &mut plane.block_mut(0, y)[..width];
                target[..w].copy_from_slice(row);
                target[w..].fill(row[w - 1]);
            }
            plane
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// base_q_idx: 0 to 255, or 303 for more than 8 bits
    pub q_index: i32,
}

/// Encodes pictures of the same size as key frames.
pub struct Encoder {
    sequence: Arc<SequenceHeader>,
    settings: Settings,
    count: u32,
}

/// An encoded picture.
pub struct Encoded {
    /// OBUs in the length delimited format
    pub data: Vec<u8>,
    /// What a decoder has before the in-loop filters
    pub planes: [Plane; 3],
}

impl Encoder {
    pub fn new((width, height): (usize, usize), bit_depth: u8, settings: Settings) -> Result<Self> {
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK) as u32;
        let size = (coded(width), coded(height));
        let mut sequence = SequenceHeader::simple(size, bit_depth, ChromaFormat::Yuv420);
        let crop = |size: usize| coded(size) - size as u32;
        sequence.cropping_window = [0, crop(width), 0, crop(height)];
        sequence.enable_intra_edge_filter = true;
        sequence.enable_ibp = true;
        sequence.enable_chroma_dctonly = true;
        Ok(Self { sequence: Arc::new(sequence), settings, count: 0 })
    }

    pub fn encode(&mut self, picture: &Picture) -> Result<Encoded> {
        let seq = &self.sequence;
        let source = picture.padded();
        let mut header = FrameHeader::simple_key_frame(seq, self.settings.q_index)?;
        header.order_hint = 0;
        header.deblock = [true; 4];
        // Without a choice of transform types
        header.reduced_tx_set = 2;
        let header = Arc::new(header);
        let quant = recon::Quantizers::new(&header);

        let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
        let analysis = analysis::Analysis::new(&source, seq.bit_depth.into(), &quant);
        let blocks: Vec<_> = (0..rows * columns)
            .into_par_iter()
            .map_init(
                || source.clone(),
                |scratch, i| {
                    let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
                    analysis.superblock(scratch, at)
                },
            )
            .collect();

        let mut coder = recon::Coder::new(&source, seq.bit_depth.into(), &quant);
        for superblock in &blocks {
            coder.superblock(superblock);
        }
        let (symbols, planes) = coder.finish();
        let (tile, _) = symbols.encode(seq, &header, 0)?;

        let mut data = Vec::new();
        data.extend(write_obu(ObuType::TemporalDelimiter, &[]));
        if self.count == 0 {
            data.extend(write_obu(ObuType::SequenceHeader, &seq.write()?));
        }
        self.count += 1;
        let mut group = header.write_key_frame(seq)?;
        write_tiles(&header, &mut group, &[tile]);
        data.extend(write_obu(ObuType::ClosedLoopKey, &group));
        Ok(Encoded { data, planes })
    }
}
