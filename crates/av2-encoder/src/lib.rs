//! An encoder for AV2: key frames, and inter frames that refer to up to two others. It mostly runs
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
mod filters;
mod motion;
mod recon;
mod transform;

use av2_bitstream::{
    CdefParams, ChromaFormat, CodedFrame, FrameHeader, MotionCandidates, ObuIter, ObuType,
    SequenceHeader, write_obu, write_tiles,
};
use av2_decoder::{Decoder, Frame};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, MotionPass};
use motion::{Reference, Search};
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
    /// How many pictures are coded together, 1 to [`MAX_GROUP`]. With more than one, the last of
    /// them comes first, and those between refer to pictures on both sides. This takes less data,
    /// but the encoder has to wait for the pictures.
    pub group: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self { q_index: 120, key_interval: 0, group: 1 }
    }
}

/// The largest group of pictures
pub const MAX_GROUP: usize = 16;

/// Added to the number of slots for the pictures before and after a group: its hidden frames that
/// can be in use at the same time.
const SLOTS: usize = 5;

/// By how much the quantizer index of a key frame is lower where groups of pictures follow it.
const GROUP_KEY_BOOST: i32 = 45;

/// By how much the quantizer index of a reference is lower, for each level of a group.
const LEVEL_BOOSTS: [i32; 3] = [30, 18, 9];

/// Added to the quantizer index of chroma, which would lose more than luma otherwise.
const CHROMA_DELTA_Q: i32 = -8;

/// A picture of a group in the order of coding
struct Step {
    /// Position in the group, from 1
    offset: usize,
    /// How many pictures of the group enclose it
    level: usize,
    /// Whether others refer to it
    is_reference: bool,
}

/// The order in which a group of pictures is coded: the last one, and then the middle of each
/// part.
fn coding_order(count: usize) -> Vec<Step> {
    fn between(first: usize, last: usize, level: usize, steps: &mut Vec<Step>) {
        if last - first < 2 {
            return;
        }
        let offset = (first + last) / 2;
        steps.push(Step { offset, level, is_reference: last - first > 2 });
        between(first, offset, level + 1, steps);
        between(offset, last, level + 1, steps);
    }
    let mut steps = vec![Step { offset: count, level: 0, is_reference: true }];
    between(0, count, 1, &mut steps);
    steps
}

/// A picture that others can refer to
struct Slot {
    order_hint: i32,
    picture: Arc<Frame>,
    reference: Reference,
}

/// What is known about a picture before it is coded
struct Task<'a> {
    source: &'a [Plane; 3],
    q_index: i32,
    /// Pictures since the last key frame, or 0 for a key frame
    order_hint: i32,
    is_reference: bool,
}

/// Key frames get a finer quantizer if other frames follow, because these copy from them.
const KEY_FRAME_BOOST: i32 = 18;

/// Encodes pictures of the same size.
pub struct Encoder {
    sequence: Arc<SequenceHeader>,
    settings: Settings,
    motion_pass: Option<MotionPass>,
    /// How many pictures came since the last key frame, with it. 0 if the next one is a key frame.
    position: u32,
    /// The last pictures, which are not coded yet
    waiting: Vec<[Plane; 3]>,
    /// The order hint of the picture that a decoder shows next
    next_shown: i32,
    /// Has the pictures that later frames refer to
    decoder: Decoder,
    slots: [Option<Slot>; SLOTS],
}

/// An encoded picture.
pub struct Encoded {
    /// OBUs in the length delimited format: a temporal unit
    pub data: Vec<u8>,
    pub is_key: bool,
    /// How many pictures after the last key frame it is shown
    pub order_hint: i32,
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
        if !(1..=MAX_GROUP).contains(&settings.group) {
            return Err(Error::Unsupported("the size of the group"));
        }
        let coded = |size: usize| size.next_multiple_of(SUPERBLOCK) as u32;
        let size = (coded(width), coded(height));
        let mut sequence = SequenceHeader::simple(size, bit_depth, ChromaFormat::Yuv420);
        let crop = |size: usize| coded(size) - size as u32;
        sequence.cropping_window = [0, crop(width), 0, crop(height)];
        sequence.enable_intra_edge_filter = true;
        sequence.enable_ibp = true;
        sequence.enable_intra_ist = true;
        sequence.enable_cfl_intra = true;
        sequence.enable_mhccp = true;
        sequence.base_uv_ac_delta_q = CHROMA_DELTA_Q;
        sequence.base_uv_dc_delta_q = CHROMA_DELTA_Q;
        sequence.enable_chroma_dctonly = true;
        sequence.enable_ref_frame_mvs = true;
        sequence.df_par_bits = 3;
        sequence.num_ref_frames = SLOTS as u8;
        sequence.monotonic_output_order = settings.group == 1;
        Ok(Self {
            sequence: Arc::new(sequence),
            settings,
            motion_pass: None,
            position: 0,
            waiting: Vec::new(),
            next_shown: 0,
            decoder: Decoder::default(),
            slots: Default::default(),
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

    /// Encodes a picture without delay. Needs groups of one picture.
    pub fn encode(&mut self, picture: &Picture) -> Result<Encoded> {
        if self.settings.group > 1 {
            return Err(Error::Unsupported("groups of pictures without delay"));
        }
        self.push(picture)?.pop().ok_or(Error::Unsupported("a picture without a frame"))
    }

    /// Takes the next picture. Returns the pictures that are coded now, in the order of the stream.
    pub fn push(&mut self, picture: &Picture) -> Result<Vec<Encoded>> {
        let source = picture.padded();
        let interval = self.settings.key_interval;
        if self.position > 0 && (interval == 0 || self.position < interval) {
            self.waiting.push(source);
            self.position += 1;
            let is_full = self.waiting.len() == self.settings.group;
            return if is_full { self.finish() } else { Ok(Vec::new()) };
        }
        let mut encoded = self.finish()?;
        let boost = match (interval, self.settings.group) {
            (1, _) => 0,
            (_, 1) => KEY_FRAME_BOOST,
            _ => GROUP_KEY_BOOST,
        };
        let q_index = (self.settings.q_index - boost).max(1);
        let task = Task { source: &source, q_index, order_hint: 0, is_reference: true };
        encoded.push(self.encode_frame(&task)?);
        self.position = 1;
        Ok(encoded)
    }

    /// Codes the pictures that still wait for others, at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Encoded>> {
        let group = std::mem::take(&mut self.waiting);
        if group.is_empty() {
            return Ok(Vec::new());
        }
        let first = self.next_shown;
        let encode = |step: Step| {
            let boost = if self.settings.group == 1 || !step.is_reference {
                0
            } else {
                LEVEL_BOOSTS[step.level.min(2)]
            };
            self.encode_frame(&Task {
                source: &group[step.offset - 1],
                q_index: (self.settings.q_index - boost).max(1),
                order_hint: first + step.offset as i32 - 1,
                is_reference: step.is_reference,
            })
        };
        coding_order(group.len()).into_iter().map(encode).collect()
    }

    /// The slot that a new reference replaces: an empty one, or that of the first picture
    fn oldest_slot(&self) -> usize {
        let hint = |i: &usize| self.slots[*i].as_ref().map_or(-1, |slot| slot.order_hint);
        (0..SLOTS).min_by_key(hint).unwrap_or(0)
    }

    /// The header of a frame, without in-loop filters
    fn header(&self, task: &Task) -> Result<FrameHeader> {
        let seq = &self.sequence;
        if task.order_hint == 0 {
            return Ok(FrameHeader::simple_key_frame(seq, task.q_index)?);
        }
        let mut header = FrameHeader::simple_inter_frame(seq, task.q_index, task.order_hint)?;
        header.refresh_frame_flags = if task.is_reference { 1 << self.oldest_slot() } else { 0 };
        header.immediate_output = task.order_hint == self.next_shown;
        header.implicit_output = !header.immediate_output;
        // The parser finds the references.
        let parsed = |data: &[u8]| {
            let obu = write_obu(ObuType::RegularTileGroup, data);
            let obu = ObuIter::new(&obu).next().ok_or(Error::Unsupported("an empty header"))??;
            Ok::<_, Error>(self.decoder.peek_header(&obu)?)
        };
        let first = parsed(&header.write_inter_frame(seq)?)?;
        if let (Some(inter), Some(first)) = (&mut header.inter, &first.inter) {
            // The symbol statistics go on from the frame with the nearest quantizer.
            let difference = |i: &usize| {
                let slot = self.decoder.refs()[usize::from(first.ref_frame_idx[*i])].as_ref();
                let q_index = slot.map_or(0, |slot| slot.header.quant.base_q_idx);
                ((q_index - task.q_index).abs(), first.frame_distance[*i].abs())
            };
            let primary = (0..first.num_refs()).min_by_key(difference).map(|i| i as u8);
            inter.primary_ref_frame = primary;
            inter.disable_cross_frame_cdf_init = false;
            inter.use_ref_frame_mvs = seq.enable_ref_frame_mvs;
            inter.reference_select = first.num_past_refs > 0 && first.num_future_refs > 0;
        }
        parsed(&header.write_inter_frame(seq)?)
    }

    fn encode_frame(&mut self, task: &Task) -> Result<Encoded> {
        let seq = self.sequence.clone();
        let bit_depth = seq.bit_depth.into();
        let source = task.source;
        let is_key = task.order_hint == 0;
        let mut header = self.header(task)?;
        // The parser prepares for the filter. The strengths do not change the symbols.
        header.cdef = Some(CdefParams {
            damping: 3,
            on_skip_txfm: true,
            strengths: vec![Default::default()],
        });
        let header = Arc::new(header);
        let quant = recon::Quantizers::new(&header);
        let inter = match &header.inter {
            Some(inter) => {
                let lambda = quant.lambda.sqrt();
                let mut sources = Vec::new();
                for (&slot, distance) in inter.ref_frame_idx.iter().zip(inter.frame_distance) {
                    let slot = self.slots[usize::from(slot)].as_ref();
                    let slot = slot.ok_or(Error::Unsupported("a missing reference"))?;
                    let pass = self.motion_pass.as_mut();
                    let search = Search::new(&slot.reference, &source[0], lambda, pass)?;
                    sources.push(analysis::Source {
                        search,
                        planes: &slot.picture.planes,
                        distance,
                    });
                }
                let saved = |i: usize| {
                    let slot = *inter.ref_frame_idx.get(i)?;
                    Some(&*self.decoder.reference(slot.into())?.motion)
                };
                let refs = self.decoder.refs();
                let candidates = MotionCandidates::new(&seq, &header, refs, saved);
                Some(analysis::Inter { sources, candidates })
            }
            None => None,
        };

        let analysis = analysis::Analysis::new(source, bit_depth, &quant, inter.as_ref());
        let mut coder = recon::Coder::new(source, bit_depth, &quant, inter.as_ref(), &header);
        for superblock in &analysis.frame() {
            coder.superblock(superblock);
        }
        let (symbols, planes) = coder.finish();
        let (tile, parsed) = symbols.encode(&seq, &header, self.decoder.refs(), 0)?;
        let frame = CodedFrame::of_encoder(&seq, &header, parsed);
        let header = filters::choose(&frame, &planes, source);
        let mut group =
            if is_key { header.write_key_frame(&seq)? } else { header.write_inter_frame(&seq)? };

        let mut data = write_obu(ObuType::TemporalDelimiter, &[]);
        if is_key {
            // Decoders can start here.
            data.extend(write_obu(ObuType::SequenceHeader, &seq.write()?));
        }
        write_tiles(&header, &mut group, &[tile]);
        let kind = if is_key { ObuType::ClosedLoopKey } else { ObuType::RegularTileGroup };
        data.extend(write_obu(kind, &group));

        let slot = if is_key { 0 } else { self.oldest_slot() };
        let mut shown = Vec::new();
        for obu in ObuIter::new(&data) {
            shown.extend(self.decoder.decode(&obu?)?);
        }
        let own = |picture: &Arc<Frame>| picture.order_hint == task.order_hint;
        let stored = || {
            let reference = self.decoder.reference(slot).filter(|_| task.is_reference);
            reference.map(|reference| reference.picture.clone())
        };
        let picture = stored().or_else(|| shown.iter().find(|picture| own(picture)).cloned());
        let picture = picture.ok_or(Error::Unsupported("a frame that is not shown"))?;
        if let Some(last) = shown.last() {
            self.next_shown = last.order_hint + 1;
        }
        if is_key {
            self.slots = Default::default();
        }
        if task.is_reference {
            let reference = Reference::new(&picture.planes[0], bit_depth);
            let order_hint = task.order_hint;
            self.slots[slot] = Some(Slot { order_hint, picture: picture.clone(), reference });
        }
        Ok(Encoded { data, is_key, order_hint: task.order_hint, planes, picture })
    }
}
