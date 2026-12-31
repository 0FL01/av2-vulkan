//! An encoder for AV2: key frames, and inter frames that refer to the last frame. It mostly runs
//! on the CPU, as a model for one on the GPU, which can search motion vectors already.
//!
//! Its stages are made for a device that works on many blocks at the same time:
//!
//! 1. [`motion`] finds roughly where each superblock comes from.
//! 2. [`analysis`] divides each superblock into blocks and chooses their modes. It predicts
//!    from the source instead of the decoded samples, so that all blocks are independent.
//! 3. [`recon`] predicts the blocks from decoded samples and quantizes the residual.
//! 4. The symbols are made from the results, and written with the parser of the decoder.
#![forbid(unsafe_code)]

mod analysis;
mod motion;
mod recon;
mod transform;

use av2_bitstream::{
    CdefParams, CdefStrength, ChromaFormat, FrameHeader, ObuIter, ObuType, SequenceHeader,
    write_obu, write_tiles,
};
use av2_decoder::{Decoder, Frame};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, MotionPass};
use motion::{Reference, Search};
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

/// Why a picture cannot be encoded.
#[derive(Debug)]
pub enum Error {
    Bitstream(av2_bitstream::Error),
    Gpu(av2_gpu::Error),
    /// Something that the encoder does not support
    Unsupported(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Bitstream(e) => e.fmt(f),
            Self::Gpu(e) => e.fmt(f),
            Self::Unsupported(what) => write!(f, "not supported: {what}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<av2_bitstream::Error> for Error {
    fn from(e: av2_bitstream::Error) -> Self {
        Self::Bitstream(e)
    }
}

impl From<av2_gpu::Error> for Error {
    fn from(e: av2_gpu::Error) -> Self {
        Self::Gpu(e)
    }
}

type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// base_q_idx of inter frames: 1 to 255, or 303 with 10 bits. More is worse, and 24 more
    /// double the distance between levels.
    pub q_index: i32,
    /// Every how many pictures a key frame comes, or 0 for only one at the start
    pub key_interval: u32,
}

/// Key frames get a finer quantizer if other frames follow, because these copy from them.
const KEY_FRAME_BOOST: i32 = 18;

/// Added to the quantizer index for chroma.
const CHROMA_DELTA_Q: i32 = -14;

/// One strength of the constrained directional enhancement filter for the whole frame, if the
/// distance between levels is large enough. Chosen by measurements with film.
fn cdef(step: f32) -> Option<CdefParams> {
    let strength = |scale: f32| (step * scale).round().min(15.0) as u8;
    let (y_pri, uv_pri) = (strength(0.1), strength(0.05));
    (y_pri > 0).then(|| CdefParams {
        damping: 4,
        on_skip_txfm: true,
        strengths: vec![CdefStrength { y_pri, y_sec: 0, uv_pri, uv_sec: 0 }],
    })
}

/// Encodes pictures of the same size.
pub struct Encoder {
    sequence: Arc<SequenceHeader>,
    settings: Settings,
    motion_pass: Option<MotionPass>,
    /// Pictures since the last key frame
    position: u32,
    /// Has the pictures that later frames refer to
    decoder: Decoder,
    last: Option<Arc<Frame>>,
}

/// An encoded picture.
pub struct Encoded {
    /// OBUs in the length delimited format: a temporal unit
    pub data: Vec<u8>,
    pub is_key: bool,
    /// What a decoder has before the in-loop filters
    pub planes: [Plane; 3],
    /// What a decoder shows
    pub picture: Arc<Frame>,
}

impl Encoder {
    pub fn new((width, height): (usize, usize), bit_depth: u8, settings: Settings) -> Result<Self> {
        if !(1..=65536).contains(&width) || !(1..=65536).contains(&height) {
            return Err(Error::Unsupported("the picture size"));
        }
        let max = match bit_depth {
            8 => 255,
            10 => 303,
            _ => return Err(Error::Unsupported("the bit depth")),
        };
        // 0 would mean lossless coding.
        if !(1..=max).contains(&settings.q_index) {
            return Err(Error::Unsupported("the quantizer index"));
        }
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK) as u32;
        let size = (coded(width), coded(height));
        let mut sequence = SequenceHeader::simple(size, bit_depth, ChromaFormat::Yuv420);
        let crop = |size: usize| coded(size) - size as u32;
        sequence.cropping_window = [0, crop(width), 0, crop(height)];
        sequence.enable_intra_edge_filter = true;
        sequence.enable_ibp = true;
        sequence.enable_cfl_intra = true;
        sequence.enable_mhccp = true;
        sequence.base_uv_ac_delta_q = CHROMA_DELTA_Q;
        sequence.base_uv_dc_delta_q = CHROMA_DELTA_Q;
        sequence.enable_chroma_dctonly = true;
        Ok(Self {
            sequence: Arc::new(sequence),
            settings,
            motion_pass: None,
            position: 0,
            decoder: Decoder::default(),
            last: None,
        })
    }

    /// Searches motion vectors on a device. The stream stays the same.
    pub fn use_device(&mut self, context: &Arc<Context>) -> Result<()> {
        self.motion_pass = Some(MotionPass::new(context)?);
        Ok(())
    }

    /// Makes the next picture a key frame.
    pub fn force_key_frame(&mut self) {
        self.position = 0;
    }

    fn header(&self, is_key: bool) -> Result<FrameHeader> {
        let (seq, settings) = (&self.sequence, &self.settings);
        let mut header = if is_key {
            let is_alone = settings.key_interval == 1;
            let boost = if is_alone { 0 } else { KEY_FRAME_BOOST };
            FrameHeader::simple_key_frame(seq, (settings.q_index - boost).max(1))?
        } else {
            let order_hint = (self.position % (1 << seq.order_hint_bits)) as i32;
            let mut header = FrameHeader::simple_inter_frame(seq, settings.q_index, order_hint)?;
            // The symbol statistics go on from the last frame.
            if let Some(inter) = &mut header.inter {
                inter.primary_ref_frame = Some(0);
                inter.derived_primary_ref_frame = Some(0);
                inter.disable_cross_frame_cdf_init = false;
            }
            header
        };
        header.deblock = [true; 4];
        header.cdef = cdef(recon::Quantizers::new(&header).step());
        // Only the DCT for intra blocks
        header.reduced_tx_set = 2;
        Ok(header)
    }

    pub fn encode(&mut self, picture: &Picture) -> Result<Encoded> {
        let seq = self.sequence.clone();
        let bit_depth = seq.bit_depth.into();
        let source = picture.padded();
        let key_interval = self.settings.key_interval;
        if key_interval > 0 && self.position >= key_interval {
            self.position = 0;
        }
        let last = self.last.take().filter(|_| self.position > 0);
        let is_key = last.is_none();
        let header = Arc::new(self.header(is_key)?);
        let quant = recon::Quantizers::new(&header);
        let reference = last.as_ref().map(|last| Reference::new(&last.planes[0], bit_depth));
        let inter = match (&reference, &last) {
            (Some(reference), Some(last)) => {
                let (lambda, pass) = (quant.lambda.sqrt(), self.motion_pass.as_mut());
                let search = Search::new(reference, &source[0], lambda, pass)?;
                Some(analysis::Inter { search, planes: &last.planes })
            }
            _ => None,
        };

        let (columns, rows) = (source[0].width / SUPERBLOCK, source[0].height / SUPERBLOCK);
        let analysis = analysis::Analysis::new(&source, bit_depth, &quant, inter.as_ref());
        let mut field = analysis::Field::new(&source[0]);
        let mut blocks: Vec<analysis::Tree> = Vec::new();
        // The second pass knows about the motion around each superblock from the first.
        for _ in 0..if is_key { 1 } else { 2 } {
            blocks = (0..rows * columns)
                .into_par_iter()
                .map_init(
                    || (source.clone(), field.clone()),
                    |(scratch, field), i| {
                        let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
                        let blocks_before = field.clone();
                        let tree = analysis.superblock(scratch, field, at);
                        *field = blocks_before;
                        tree
                    },
                )
                .collect();
            blocks.iter().for_each(|tree| field.store(tree));
        }

        let mut coder = recon::Coder::new(&source, bit_depth, &quant, inter.as_ref(), &header);
        for superblock in &blocks {
            coder.superblock(superblock);
        }
        let (symbols, planes) = coder.finish();
        let (tile, _) = symbols.encode(&seq, &header, self.decoder.refs(), 0)?;

        let mut data = write_obu(ObuType::TemporalDelimiter, &[]);
        let mut group;
        if is_key {
            // Decoders can start here.
            data.extend(write_obu(ObuType::SequenceHeader, &seq.write()?));
            group = header.write_key_frame(&seq)?;
        } else {
            group = header.write_inter_frame(&seq)?;
        }
        write_tiles(&header, &mut group, &[tile]);
        let kind = if is_key { ObuType::ClosedLoopKey } else { ObuType::RegularTileGroup };
        data.extend(write_obu(kind, &group));
        self.position += 1;

        let mut shown = None;
        for obu in ObuIter::new(&data) {
            shown = self.decoder.decode(&obu?)?.pop().or(shown);
        }
        let picture = shown.ok_or(Error::Unsupported("a frame that is not shown"))?;
        self.last = Some(picture.clone());
        Ok(Encoded { data, is_key, planes, picture })
    }
}
