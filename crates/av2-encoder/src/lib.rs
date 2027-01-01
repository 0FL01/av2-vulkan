//! An encoder for AV2: key frames, and inter frames that refer to up to two others. With a device,
//! all that looks at whole pictures runs there, and the CPU chooses between the few ways that are left
//! for each block.
//!
//! Its stages are made for a device that works on many blocks at the same time:
//!
//! 1. [`importance`] finds out how much other pictures need each area, and [`denoise`] filters the
//!    pictures that many need.
//! 2. [`motion`] finds roughly where each superblock comes from.
//! 3. [`analysis`] divides each superblock into blocks, chooses their modes and quantizes them
//!    with [`recon`]. It works on superblocks on a diagonal at the same time.
//! 4. [`coder`] makes the symbols from the results. They are written with the parser of the
//!    decoder.
//! 5. [`filters`] chooses the in-loop filters.
#![forbid(unsafe_code)]

mod analysis;
mod coder;
mod denoise;
mod filters;
mod importance;
mod motion;
mod plan;
mod recon;
pub use av2_gpu::stages;
mod scene;
mod schedule;
mod transform;
mod trial;
mod warp;
pub mod y4m;

use av2_bitstream::{
    CdefParams, ChromaFormat, CodedFrame, DrlReorder, FrameHeader, MotionCandidates, ObuIter,
    ObuType, ParsedFrame, SequenceHeader, TipFrameMode, interp_filter, motion_mode, write_obu,
    write_tiles,
};
use av2_decoder::{Decoder, Frame};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, FilterTrials, ModePass, PlanPass};
use motion::{Reference, Search};
use schedule::Schedule;
use stages::stage;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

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
            let width = coded(self.width) >> ss;
            Plane::from_rows(width, coded(self.height) >> ss, |y, samples| {
                let row = &source.row(y.min(h - 1))[..w];
                samples.extend_from_slice(row);
                samples.extend(std::iter::repeat_n(row[w - 1], width - w));
            })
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

/// A frame that is only an interpolation: its OBUs, its samples and the squared errors of each plane
type Interpolated = (Vec<u8>, [Plane; 3], [u64; 3]);

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// base_q_idx of inter frames: 1 to 255, or 303 with 10 bits. More is worse, and 24 more
    /// double the distance between levels.
    pub q_index: i32,
    /// After how many pictures a key frame comes at the latest, or 0 for only one at the start. In
    /// groups, new scenes also begin with one unless this is 0.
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

/// The pictures before and after a group, its hidden frames that can be in use at the same time, and
/// the last picture of the next group
const SLOTS: usize = 8;
/// How many references a frame has at most
const REFERENCES: usize = 5;

/// Up to this quantizer index with 8 bits, vectors have 1/8 sample, and 1/4 above it.
const MAX_PRECISE_Q: i32 = 130;

/// mv_precision of vectors with 1/4 sample. One more is for 1/8.
const QUARTER_SAMPLE: u8 = 5;

/// Added to the quantizer index of chroma, which would lose more than luma otherwise.
const CHROMA_DELTA_Q: i32 = -4;

/// A picture that others can refer to
struct Slot {
    id: u64,
    picture: Arc<Frame>,
    reference: Reference,
    /// What it was coded from
    source: Arc<Original>,
}

/// A picture that is not coded, with whole superblocks
struct Original {
    id: u64,
    planes: [Plane; 3],
    /// See [`Original::outline`]
    outline: OnceLock<Vec<[u8; OUTLINE]>>,
}

/// How many samples of 8x8 are enough to see whether anything moves
const OUTLINE: usize = 16;

impl Original {
    fn new(planes: [Plane; 3]) -> Self {
        Self { id: next_id(), planes, outline: OnceLock::new() }
    }

    /// Two samples of each row and column of each 8x8 samples of luma, row by row. To compare these
    /// takes an eighth of the memory that whole pictures need, which is slow.
    fn outline(&self, bit_depth: u32) -> &[[u8; OUTLINE]] {
        self.outline.get_or_init(|| {
            let plane = &self.planes[0];
            let mut cells = vec![[0; OUTLINE]; plane.width / 8 * (plane.height / 8)];
            for (y, cells) in cells.chunks_exact_mut(plane.width / 8).enumerate() {
                for i in 0..8 {
                    let first = 3 * i % 4;
                    let row = plane.row(8 * y + i).as_chunks::<8>().0;
                    for (cell, samples) in cells.iter_mut().zip(row) {
                        cell[2 * i] = (samples[first] >> (bit_depth - 8)) as u8;
                        cell[2 * i + 1] = (samples[first + 4] >> (bit_depth - 8)) as u8;
                    }
                }
            }
            cells
        })
    }
}

impl std::ops::Deref for Original {
    type Target = [Plane; 3];

    fn deref(&self) -> &[Plane; 3] {
        &self.planes
    }
}

/// Another number each time, for [`av2_gpu::PlanPicture::id`]
fn next_id() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
}

/// What is known about a picture before it is coded
struct Task<'a> {
    source: &'a Arc<Original>,
    q_index: i32,
    /// Pictures since the last key frame, or 0 for a key frame
    order_hint: i32,
    is_reference: bool,
}

/// What the frames before a frame in the stream mean for it
#[derive(Clone, Copy)]
struct Place {
    /// The first picture that is not shown before it
    next_shown: i32,
    /// Where it goes, if it is a reference
    slot: usize,
    /// Which slots have frames that are coded at the same time: a bit for each
    unknown_slots: u32,
}

/// A frame that only shows the interpolation is not tried if the one that blocks use costs more than
/// this times the coded frame.
const MOST_TIP_COST: f32 = 1.1;

/// How many pictures there are at least from a key frame to one for a new scene. A flash would else make
/// two.
const LEAST_INTERVAL: u32 = 4;

/// The fewest pictures that a device has room for to plan a frame: the source, the references, the
/// interpolation, and one that it may need again
const PLANNED_SLOTS: usize = REFERENCES + 3;

/// What runs on a device. Frames that are coded at the same time take turns.
struct Passes {
    /// Has the pictures of a group.
    prepare: Mutex<PlanPass>,
    /// While the device works for one frame, the host prepares another.
    plans: [Mutex<PlanPass>; 2],
    modes: Mutex<ModePass>,
    filter: Mutex<FilterTrials>,
}

impl Passes {
    /// `group` is how many pictures are coded together.
    fn new(context: &Arc<Context>, group: usize) -> Result<Self> {
        let plan = || PlanPass::new(context, PLANNED_SLOTS).map(Mutex::new);
        Ok(Self {
            prepare: Mutex::new(PlanPass::new(context, 2 + group)?),
            plans: [plan()?, plan()?],
            modes: Mutex::new(ModePass::new(context)?),
            filter: Mutex::new(FilterTrials::new(context)?),
        })
    }

    /// A plan that no other frame uses, if there is one. Tasks of the thread pool wait for it, so
    /// nothing may use the pool while it is locked.
    fn plan(&self) -> MutexGuard<'_, PlanPass> {
        let free = self.plans.iter().find_map(|plan| plan.try_lock().ok());
        free.unwrap_or_else(|| lock(&self.plans[0]))
    }
}

fn lock<T>(pass: &Mutex<T>) -> MutexGuard<'_, T> {
    pass.lock().unwrap_or_else(|error| error.into_inner())
}

/// A frame that is coded, but not in the decoder yet
struct Coded {
    data: Vec<u8>,
    /// Decoded samples without filters, and with them
    planes: [Plane; 3],
    filtered: [Plane; 3],
    source: Arc<Original>,
}

/// What coding a frame needs to know about those before it
#[derive(Clone)]
struct Past {
    sequence: Arc<SequenceHeader>,
    device: Option<Arc<Passes>>,
    /// Has the pictures that later frames refer to
    decoder: Decoder,
    slots: [Option<Arc<Slot>>; SLOTS],
    unused: Arc<analysis::Unused>,
}

/// Encodes pictures of the same size.
pub struct Encoder {
    settings: Settings,
    /// How many pictures came since the last key frame, with it. 0 if the next one is a key frame.
    position: u32,
    /// The last pictures, which are not coded yet
    waiting: Vec<Arc<Original>>,
    /// The key frame before them, if it waits too
    key: Option<Arc<Original>>,
    /// The last picture of the group before
    before: Option<Arc<Original>>,
    /// A small version of the last picture
    last: Option<scene::Small>,
    bit_depth: u8,
    schedule: Schedule,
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
        sequence.enable_ext_partitions = true;
        sequence.enable_uneven_4way_partitions = true;
        sequence.enable_intra_edge_filter = true;
        sequence.enable_ibp = true;
        sequence.enable_intra_ist = true;
        sequence.enable_cfl_intra = true;
        sequence.enable_mhccp = true;
        sequence.base_uv_ac_delta_q = CHROMA_DELTA_Q;
        sequence.base_uv_dc_delta_q = CHROMA_DELTA_Q;
        sequence.enable_chroma_dctonly = true;
        sequence.enable_ref_frame_mvs = true;
        sequence.enable_tip = settings.group > 1;
        sequence.enable_tip_output = settings.group > 1;
        sequence.enable_tip_hole_fill = settings.group > 1;
        sequence.max_drl_bits = 1;
        sequence.enabled_motion_modes |= 1 << motion_mode::DELTAWARP;
        sequence.enable_six_param_warp_delta = true;
        sequence.enable_refmvbank = true;
        sequence.drl_reorder = DrlReorder::Constrained;
        sequence.enable_mv_traj = true;
        sequence.enable_imp_msk_bld = true;
        sequence.df_par_bits = 3;
        // Without groups all slots are references.
        sequence.num_ref_frames = if settings.group > 1 { SLOTS } else { REFERENCES } as u8;
        sequence.explicit_ref_frame_map = settings.group > 1;
        sequence.monotonic_output_order = settings.group == 1;
        Ok(Self {
            settings,
            position: 0,
            waiting: Vec::new(),
            key: None,
            before: None,
            last: None,
            bit_depth,
            schedule: Schedule::new(Past {
                sequence: Arc::new(sequence),
                device: None,
                decoder: Decoder::default(),
                slots: Default::default(),
                unused: Default::default(),
            }),
        })
    }

    /// Plans how to code pictures on a device. This is much faster, but takes a few percent more data.
    pub fn use_device(&mut self, context: &Arc<Context>) -> Result<()> {
        self.schedule.use_device(Passes::new(context, self.settings.group)?);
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
        let source = Arc::new(Original::new(picture.padded()));
        let interval = self.settings.key_interval;
        if interval > 0 && self.settings.group > 1 {
            // Scenes begin with a key frame, which costs no more than other frames there.
            let small = scene::Small::new(&source[0], self.bit_depth.into());
            let last = self.last.replace(small);
            let is_cut = last.zip(self.last.as_ref()).is_some_and(|(a, b)| a.is_before_cut(b));
            if is_cut && self.position >= LEAST_INTERVAL {
                self.position = 0;
            }
        }
        if self.position > 0 && (interval == 0 || self.position < interval) {
            self.waiting.push(source);
            self.position += 1;
            if self.waiting.len() < self.settings.group {
                return Ok(Vec::new());
            }
            self.start_group();
            return self.schedule.advance(self.most_waiting());
        }
        self.end_group();
        let mut encoded = self.schedule.advance(self.most_waiting())?;
        self.key = Some(source);
        self.position = 1;
        if self.settings.group == 1 || interval == 1 {
            encoded.extend(self.finish()?);
        }
        Ok(encoded)
    }

    /// Codes the pictures that still wait for others, at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Encoded>> {
        self.end_group();
        self.schedule.advance(0)
    }

    /// How many frames may be left to do. The first ones of later groups do not have to wait for all
    /// of one.
    fn most_waiting(&self) -> usize {
        if self.settings.group > 1 { 2 * self.settings.group } else { 0 }
    }

    /// Lets all pictures that are there be coded. What follows is a key frame.
    fn end_group(&mut self) {
        if self.key.is_some() || !self.waiting.is_empty() {
            self.start_group();
        }
        self.schedule.end_group();
    }

    /// Lets the pictures that wait be coded.
    fn start_group(&mut self) {
        let key = self.key.take();
        let is_key = key.is_some();
        let mut sources: Vec<_> = key.or(self.before.take()).into_iter().collect();
        sources.append(&mut self.waiting);
        self.before = sources.last().cloned();
        self.schedule.add(&self.settings, sources, is_key);
    }
}

impl Past {
    /// The header of a frame, without in-loop filters.
    fn header(&self, task: &Task, place: &Place) -> Result<FrameHeader> {
        let seq = &self.sequence;
        if task.order_hint == 0 {
            return Ok(FrameHeader::simple_key_frame(seq, task.q_index)?);
        }
        let mut header = FrameHeader::simple_inter_frame(seq, task.q_index, task.order_hint)?;
        header.refresh_frame_flags = if task.is_reference { 1 << place.slot } else { 0 };
        header.immediate_output = task.order_hint == place.next_shown;
        header.implicit_output = !header.immediate_output;
        if let Some(inter) = &mut header.inter {
            inter.motion_modes = seq.enabled_motion_modes;
            inter.allow_warpmv_mode = true;
            let extra = 24 * (i32::from(seq.bit_depth) - 8);
            let is_precise = task.q_index - extra <= MAX_PRECISE_Q;
            inter.mv_precision = QUARTER_SAMPLE + u8::from(is_precise);
        }
        // The parser finds the references.
        let parsed = |data: &[u8]| {
            let obu = write_obu(ObuType::RegularTileGroup, data);
            let obu = ObuIter::new(&obu).next().ok_or(Error::Unsupported("an empty header"))??;
            Ok::<_, Error>(self.decoder.peek_header(&obu)?)
        };
        let mut first = parsed(&header.write_inter_frame(seq)?)?;
        if let (Some(inter), Some(found)) = (&mut header.inter, &first.inter) {
            let mut slots = found.ref_frame_idx.clone();
            slots.retain(|slot| place.unknown_slots >> slot & 1 == 0);
            slots.truncate(REFERENCES);
            // The decoder would also use the frames that are not known here.
            if place.unknown_slots != 0 || slots.len() < found.num_refs() {
                inter.has_explicit_refs = true;
                inter.ref_frame_idx = slots;
                first = parsed(&header.write_inter_frame(seq)?)?;
            }
        }
        if let (Some(inter), Some(first)) = (&mut header.inter, &first.inter) {
            // The symbol statistics go on from the frame with the nearest quantizer.
            let difference = |i: &usize| {
                let slot = self.decoder.refs()[usize::from(first.ref_frame_idx[*i])].as_ref();
                let q_index = slot.map_or(0, |slot| slot.header.quant.base_q_idx);
                ((q_index - task.q_index).abs(), first.frame_distance[*i].abs())
            };
            let primary = (0..first.num_refs()).min_by_key(difference).map(|i| i as u8);
            inter.primary_ref_frame = primary;
            inter.ref_frame_idx.clone_from(&first.ref_frame_idx);
            inter.disable_cross_frame_cdf_init = false;
            inter.use_ref_frame_mvs = seq.enable_ref_frame_mvs;
            inter.reference_select = first.num_past_refs > 0 && first.num_future_refs > 0;
        }
        let mut header = parsed(&header.write_inter_frame(seq)?)?;
        // Now it is known whether there are references to interpolate.
        if let Some(inter) = &mut header.inter
            && seq.enable_tip
            && !inter.closest.contains(&None)
        {
            inter.tip.mode = TipFrameMode::AsReference;
            inter.tip.allow_hole_fill = seq.enable_tip_hole_fill;
            return parsed(&header.write_inter_frame(seq)?);
        }
        Ok(header)
    }

    /// A frame that only shows the interpolation between the nearest references, its samples, and
    /// their squared errors. `header` is that of the frame that this could replace.
    fn interpolated(&self, task: &Task, header: &FrameHeader) -> Result<Option<Interpolated>> {
        let seq = &self.sequence;
        let mut header = header.clone();
        let Some(inter) = &mut header.inter else { return Ok(None) };
        if !seq.enable_tip_output || inter.closest.contains(&None) {
            return Ok(None);
        }
        inter.tip.mode = TipFrameMode::AsOutput;
        inter.tip.allow_hole_fill = seq.enable_tip_hole_fill;
        inter.tip.interp_filter = interp_filter::SHARP;
        let mut data = write_obu(ObuType::TemporalDelimiter, &[]);
        let start = data.len();
        data.extend(write_obu(ObuType::RegularTip, &header.write_tip_frame(seq)?));
        let obu = ObuIter::new(&data[start..]).next();
        let obu = obu.ok_or(Error::Unsupported("an empty header"))??;
        let header = Arc::new(self.decoder.peek_header(&obu)?);
        let slots = header.inter.iter().flat_map(|inter| &inter.ref_frame_idx);
        let refs: Vec<_> =
            slots.map(|&slot| self.decoder.reference(slot.into()).cloned()).collect();
        let frame = CodedFrame::of_encoder(seq, &header, ParsedFrame::new(seq, &header));
        let shown = av2_decoder::reconstruct(&frame, &refs, &mut |_, _| ())?.picture;
        let planes: [Plane; 3] = std::array::from_fn(|i| shown.planes[i].clone());
        let errors = std::array::from_fn(|i| filters::squared_errors(&planes[i], &task.source[i]));
        Ok(Some((data, planes, errors)))
    }

    /// Finds the best way to code a frame.
    fn code(&self, task: &Task, place: &Place) -> Result<Coded> {
        let seq = self.sequence.clone();
        let bit_depth = seq.bit_depth.into();
        let source = task.source;
        let is_key = task.order_hint == 0;
        let mut header = self.header(task, place)?;
        // The parser prepares for the filter. The strengths do not change the symbols.
        header.cdef = Some(CdefParams {
            damping: 3,
            on_skip_txfm: true,
            strengths: vec![Default::default()],
        });
        let header = Arc::new(header);
        let base = header.quant.base_q_idx;
        let quant = recon::Quantizers::new(&header, base, recon::LAMBDA);
        let lambda = quant.lambda.sqrt();
        let tip_reference;
        let mut inter = match &header.inter {
            Some(inter) => {
                let step = if inter.mv_precision > QUARTER_SAMPLE { 1 } else { 2 };
                let slots = inter.ref_frame_idx.iter().map(|&slot| {
                    let slot = self.slots[usize::from(slot)].as_ref();
                    slot.ok_or(Error::Unsupported("a missing reference"))
                });
                let slots = slots.collect::<Result<Vec<_>>>()?;
                let references: Vec<&Reference> =
                    slots.iter().map(|slot| &slot.reference).collect();
                let search = match &self.device {
                    Some(_) => Search::after_plan,
                    None => Search::new,
                };
                let searches = references
                    .into_iter()
                    .map(|reference| search(reference, &source[0], lambda, step));
                let sources = searches.zip(slots).zip(inter.frame_distance);
                let sources = sources.map(|((search, slot), distance)| analysis::Source {
                    search,
                    planes: &slot.picture.planes,
                    id: slot.id,
                    source: &slot.source,
                    distance,
                });
                let sources: Vec<_> = sources.collect();
                let saved = |i: usize| {
                    let slot = *inter.ref_frame_idx.get(i)?;
                    Some(&*self.decoder.reference(slot.into())?.motion)
                };
                let refs = self.decoder.refs();
                let candidates = MotionCandidates::new(&seq, &header, refs, saved);
                let closest = inter.closest.map(|reference| reference.unwrap_or(0).into());
                let has_tip = inter.tip.mode == TipFrameMode::AsReference;
                Some(analysis::Inter { sources, candidates, closest, has_tip, tip: None, step })
            }
            None => None,
        };

        if let Some(inter) = inter.as_mut().filter(|inter| inter.has_tip) {
            let interpolated = |i: usize| inter.interpolated(i, &source[i], bit_depth);
            if self.device.is_none() {
                tip_reference = self.motion_reference(&interpolated(0));
                let search = Search::new(&tip_reference, &source[0], lambda, inter.step);
                inter.tip = Some(search);
            }
        }
        let analysis =
            analysis::Analysis::new(source, bit_depth, &quant, inter.as_ref(), &self.unused);
        let plan = || -> Result<_> {
            Ok(match (self.device.as_deref(), &inter) {
                (Some(device), Some(inter)) => {
                    let (known, error) =
                        plan::superblocks(device, inter, source, bit_depth, &quant)?;
                    (Some(known), error)
                }
                (Some(device), None) => {
                    (Some(plan::key_superblocks(device, source, bit_depth, &quant)?), None)
                }
                _ => (None, None),
            })
        };
        let (known, tip_error) = stage(if is_key { "3 plan key" } else { "3 plan inter" }, plan)?;
        let name = if is_key { "4 analysis key" } else { "4 analysis inter" };
        let (trees, planes) = stage(name, || analysis.frame(known));
        let size = (source[0].width, source[0].height);
        let mut coder = coder::Coder::new(size, header.inter.as_ref());
        trees.iter().for_each(|tree| coder.superblock(tree));
        let symbols = coder.finish();
        let (tile, parsed) =
            stage("5 symbols", || symbols.encode(&seq, &header, self.decoder.refs(), 0))?;
        let frame = CodedFrame::of_encoder(&seq, &header, parsed);
        let (header, mut filtered, errors_of_frame) = {
            let mut pass = self.device.as_ref().map(|passes| lock(&passes.filter));
            stage("6 filters", || filters::choose(pass.as_deref_mut(), &frame, &planes, source))?
        };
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
        let mut planes = planes;
        // The interpolation that blocks use is almost the same as what such a frame shows.
        let seems_good = tip_error.is_none_or(|error| {
            let coded = quant.frame_cost([errors_of_frame[0], 0, 0], data.len());
            quant.frame_cost([error as u64, 0, 0], 0) < MOST_TIP_COST * coded
        });
        if !task.is_reference
            && seems_good
            && let Some((tip, tip_planes, tip_errors)) =
                stage("7 tip output", || self.interpolated(task, &header))?
            && quant.frame_cost(tip_errors, tip.len())
                < quant.frame_cost(errors_of_frame, data.len())
        {
            (data, planes) = (tip, tip_planes);
            filtered = planes.clone();
        }
        Ok(Coded { data, planes, filtered, source: source.clone() })
    }

    /// A luma plane that blocks move from. With a device few vectors are left to compare here.
    fn motion_reference(&self, plane: &Plane) -> Reference {
        let bit_depth = self.sequence.bit_depth.into();
        match &self.device {
            Some(_) => Reference::of_few_blocks(plane, bit_depth),
            None => Reference::new(plane, bit_depth),
        }
    }

    /// Lets the decoder follow, and remembers a reference.
    fn finish_frame(
        &mut self,
        order_hint: i32,
        is_reference: bool,
        place: &Place,
        coded: Coded,
    ) -> Result<Encoded> {
        let Coded { data, planes, mut filtered, source } = coded;
        let is_key = order_hint == 0;
        let slot = if is_key { 0 } else { place.slot };
        let mut shown = Vec::new();
        for obu in ObuIter::new(&data) {
            let planes = || std::mem::take(&mut filtered).into();
            shown.extend(self.decoder.decode_known(&obu?, planes)?);
        }
        let own = |picture: &Arc<Frame>| picture.order_hint == order_hint;
        let stored = || {
            let reference = self.decoder.reference(slot).filter(|_| is_reference);
            reference.map(|reference| reference.picture.clone())
        };
        let picture = stored().or_else(|| shown.iter().find(|picture| own(picture)).cloned());
        let picture = picture.ok_or(Error::Unsupported("a frame that is not shown"))?;
        if is_key {
            self.slots = Default::default();
        }
        if is_reference {
            let reference = self.motion_reference(&picture.planes[0]);
            self.slots[slot] =
                Some(Arc::new(Slot { id: next_id(), picture: picture.clone(), reference, source }));
        }
        Ok(Encoded { data, is_key, order_hint, planes, picture })
    }
}
