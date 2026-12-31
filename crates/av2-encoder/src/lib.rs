//! An encoder for AV2: key frames, and inter frames that refer to up to two others. It mostly runs
//! on the CPU, as a model for one on the GPU, which can search motion vectors already.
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
mod transform;
mod trial;
mod warp;

use av2_bitstream::{
    CdefParams, ChromaFormat, CodedFrame, DrlReorder, FrameHeader, MotionCandidates, ObuIter,
    ObuType, ParsedFrame, SequenceHeader, TipFrameMode, interp_filter, motion_mode, write_obu,
    write_tiles,
};
use av2_decoder::{Decoder, Frame};
use av2_dsp::plane::Plane;
use av2_gpu::{Context, FilterTrials, MotionPass, PlanPass, TrialPass};
use motion::{Reference, Search};
use std::sync::{Arc, Mutex, MutexGuard};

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

/// A frame that is only an interpolation: its OBUs, its samples and the squared errors of each plane
type Interpolated = (Vec<u8>, [Plane; 3], [u64; 3]);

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

/// The pictures before and after a group, its hidden frames that can be in use at the same time, and
/// the first two frames of the next group
const SLOTS: usize = 8;
/// How many references a frame has at most
const REFERENCES: usize = 5;

/// By how much twice the weight lowers the quantizer index. The best quantizer is inverse to the
/// square root of the weight, and 24 more double it.
const WEIGHT_BOOST: f32 = 13.0;

/// How many levels of a group are filtered, and with how many pictures before and after
const FILTERED_LEVELS: usize = 2;
const FILTER_RANGE: usize = 4;
/// A key frame has only pictures after it.
const KEY_FILTER_RANGE: usize = 8;

/// Up to this quantizer index with 8 bits, vectors have 1/8 sample, and 1/4 above it.
const MAX_PRECISE_Q: i32 = 130;

/// mv_precision of vectors with 1/4 sample. One more is for 1/8.
const QUARTER_SAMPLE: u8 = 5;

/// Added to the quantizer index of chroma, which would lose more than luma otherwise.
const CHROMA_DELTA_Q: i32 = -4;

/// A picture of a group in the order of coding
#[derive(Clone)]
struct Step {
    /// Position in the group, from 1
    offset: usize,
    /// How many pictures of the group enclose it
    level: usize,
    /// Whether others refer to it
    is_reference: bool,
}

/// The order in which a group of pictures is coded: the last one, and then the middle of each part.
/// Those in an inner list do not refer to each other.
fn coding_order(count: usize) -> Vec<Vec<Step>> {
    fn between(parts: &[(usize, usize)], level: usize, order: &mut Vec<Vec<Step>>) {
        let parts: Vec<_> = parts.iter().filter(|(first, last)| last - first > 1).collect();
        if parts.is_empty() {
            return;
        }
        let middle = |&&(first, last): &&(usize, usize)| Step {
            offset: (first + last) / 2,
            level,
            is_reference: last - first > 2,
        };
        order.push(parts.iter().map(middle).collect());
        let halves = parts.iter().flat_map(|(first, last)| {
            let middle = (first + last) / 2;
            [(*first, middle), (middle, *last)]
        });
        let halves: Vec<_> = halves.collect();
        // No others refer to frames in parts of two. Those in long parts are too good references for
        // each other.
        let longest = halves.iter().map(|(first, last)| last - first).max();
        let at_once = match longest {
            Some(..=2) => 4,
            Some(..=4) => 2,
            _ => 1,
        };
        for parts in halves.chunks(at_once) {
            between(parts, level + 1, order);
        }
    }
    let mut order = vec![vec![Step { offset: count, level: 0, is_reference: true }]];
    between(&[(0, count)], 1, &mut order);
    order
}

/// Pictures that are coded together, except a key frame before them
struct Group {
    pictures: Vec<[Plane; 3]>,
    /// Those without noise, as far as others need them, after the picture before the group
    cleaned: Vec<Option<[Plane; 3]>>,
    /// How much other pictures depend on each, beginning with the one before the group
    weights: Vec<f32>,
    /// The order hint of the first picture
    first: i32,
    steps: Vec<Vec<Step>>,
    /// How many lists of `steps` are coded
    position: usize,
}

impl Group {
    /// How many lists of steps come before the next group begins. The last ones are coded at the
    /// same time as the first ones of the next group, which do not keep all processors busy.
    fn alone(&self) -> usize {
        let count = self.steps.len();
        count.saturating_sub(2).max(count.div_ceil(2))
    }

    /// The next pictures to code, if there are any
    fn next(&mut self) -> &[Step] {
        self.position += 1;
        self.steps.get(self.position - 1).map_or(&[], |steps| steps)
    }

    fn task(&self, &Step { offset, is_reference, .. }: &Step, q_index: i32) -> Task<'_> {
        let clean = self.cleaned.get(offset).and_then(|clean| clean.as_ref());
        Task {
            source: clean.unwrap_or(&self.pictures[offset - 1]),
            q_index: (q_index - boost(&self.weights, offset).unwrap_or(0)).max(1),
            order_hint: self.first + offset as i32 - 1,
            is_reference,
        }
    }
}

/// By how much the quantizer index of a picture is lower
fn boost(weights: &[f32], picture: usize) -> Option<i32> {
    weights.get(picture).map(|weight| (weight * WEIGHT_BOOST).round() as i32)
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

/// What the frames before a frame in the stream mean for it
struct Place {
    /// The first picture that is not shown before it
    next_shown: i32,
    /// Where it goes, if it is a reference
    slot: usize,
    /// Which slots have frames that are coded at the same time: a bit for each
    unknown_slots: u32,
}

/// Key frames get a finer quantizer if other frames follow, because these copy from them.
const KEY_FRAME_BOOST: i32 = 18;

/// What runs on a device. Frames that are coded at the same time take turns.
struct Passes {
    motion: Mutex<MotionPass>,
    /// While the device works for one frame, the host prepares another.
    plans: [Mutex<PlanPass>; 2],
    trial: Mutex<TrialPass>,
    filter: Mutex<FilterTrials>,
}

impl Passes {
    /// A plan that no other frame uses, if there is one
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
}

/// Encodes pictures of the same size.
pub struct Encoder {
    sequence: Arc<SequenceHeader>,
    settings: Settings,
    device: Option<Arc<Passes>>,
    /// How many pictures came since the last key frame, with it. 0 if the next one is a key frame.
    position: u32,
    /// The last pictures, which are not coded yet
    waiting: Vec<[Plane; 3]>,
    /// The key frame before them, if it waits too
    key: Option<[Plane; 3]>,
    /// The last picture of the group before
    before: Option<[Plane; 3]>,
    /// The group before, which is not coded completely
    group: Option<Group>,
    /// The group after it, which is prepared
    next_group: Option<Group>,
    /// The order hint of the first picture of the next group
    next_hint: i32,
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
            sequence: Arc::new(sequence),
            settings,
            device: None,
            position: 0,
            waiting: Vec::new(),
            key: None,
            before: None,
            group: None,
            next_group: None,
            next_hint: 0,
            next_shown: 0,
            decoder: Decoder::default(),
            slots: Default::default(),
        })
    }

    /// Plans how to code pictures on a device. This is much faster, but takes a few percent more data.
    pub fn use_device(&mut self, context: &Arc<Context>) -> Result<()> {
        self.device = Some(Arc::new(Passes {
            motion: Mutex::new(MotionPass::new(context)?),
            plans: [Mutex::new(PlanPass::new(context)?), Mutex::new(PlanPass::new(context)?)],
            trial: Mutex::new(TrialPass::new(context)?),
            filter: Mutex::new(FilterTrials::new(context)?),
        }));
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
            return if is_full { self.start_group() } else { Ok(Vec::new()) };
        }
        let mut encoded = self.finish()?;
        self.key = Some(source);
        self.position = 1;
        if self.settings.group == 1 || interval == 1 {
            encoded.extend(self.finish()?);
        }
        Ok(encoded)
    }

    /// Codes the pictures that still wait for others, at the end of the stream.
    pub fn finish(&mut self) -> Result<Vec<Encoded>> {
        let is_empty = self.key.is_none() && self.waiting.is_empty();
        let mut encoded = if is_empty { Vec::new() } else { self.start_group()? };
        self.code_next(&mut encoded)?;
        if let Some(mut group) = self.group.take() {
            self.code_groups(None, &mut group, usize::MAX, &mut encoded)?;
        }
        Ok(encoded)
    }

    /// Prepares the pictures that wait, and codes the group before them at the same time.
    fn start_group(&mut self) -> Result<Vec<Encoded>> {
        let mut encoded = Vec::new();
        let (key, before) = (self.key.take(), self.before.take());
        let pictures = std::mem::take(&mut self.waiting);
        let first = if key.is_some() { 1 } else { self.next_hint };
        self.next_hint = first + pictures.len() as i32;
        self.before = pictures.last().or(key.as_ref()).cloned();
        let last = key.as_ref().or(before.as_ref());
        let (settings, sequence, device) =
            (self.settings, self.sequence.clone(), self.device.clone());
        let prepare = |code_key: &mut dyn FnMut(&Task) -> Result<()>| {
            let place = (last, key.is_some(), first);
            prepare(&settings, &sequence, device.as_deref(), place, pictures, code_key)
        };
        let group = if key.is_some() {
            // Nothing else is left to code.
            prepare(&mut |task| {
                encoded.extend(self.encode_frames(std::slice::from_ref(task))?);
                Ok(())
            })?
        } else {
            std::thread::scope(|scope| {
                let group = scope.spawn(|| prepare(&mut |_| Ok(())));
                let coded = self.code_next(&mut encoded);
                let group = group.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                coded.and(group)
            })?
        };
        self.next_group = Some(group);
        if self.settings.group == 1 {
            self.code_next(&mut encoded)?;
        }
        Ok(encoded)
    }

    /// Codes the next group, except the pictures that can be coded together with the one after it,
    /// and what is left of the last group.
    fn code_next(&mut self, encoded: &mut Vec<Encoded>) -> Result<()> {
        let Some(mut group) = self.next_group.take() else { return Ok(()) };
        let (last, alone) = (self.group.take(), group.alone());
        self.code_groups(last, &mut group, alone, encoded)?;
        self.group = Some(group);
        Ok(())
    }

    /// Codes what is left of the group `last` together with `group`, and this until `end` lists of
    /// its steps are done.
    fn code_groups(
        &mut self,
        mut last: Option<Group>,
        group: &mut Group,
        end: usize,
        encoded: &mut Vec<Encoded>,
    ) -> Result<()> {
        let q_index = self.settings.q_index;
        loop {
            let is_done = last.as_ref().is_none_or(|last| last.position >= last.steps.len());
            if is_done && group.position >= end.min(group.steps.len()) {
                return Ok(());
            }
            let steps = last.as_mut().map(|last| last.next().to_vec()).unwrap_or_default();
            let mut tasks: Vec<Task> = Vec::new();
            if let Some(last) = &last {
                tasks.extend(steps.iter().map(|step| last.task(step, q_index)));
            }
            let steps = group.next().to_vec();
            tasks.extend(steps.iter().map(|step| group.task(step, q_index)));
            encoded.extend(self.encode_frames(&tasks)?);
        }
    }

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

    /// Codes frames at the same time. They do not refer to each other.
    fn encode_frames(&mut self, tasks: &[Task]) -> Result<Vec<Encoded>> {
        // References are shown as soon as all pictures before them are.
        let mut next_shown = self.next_shown;
        let hint = |slot: &Option<Slot>| slot.as_ref().map_or(-1, |slot| slot.order_hint);
        let mut hints = self.slots.each_ref().map(hint);
        let mut unknown_slots = 0;
        let mut with_place = Vec::new();
        for task in tasks {
            // A new reference replaces an empty slot, or that of the first picture.
            let slots = 0..self.sequence.num_ref_frames.into();
            let slot = slots.min_by_key(|&i: &usize| hints[i]).unwrap_or(0);
            with_place.push((task, Place { next_shown, slot, unknown_slots }));
            if task.is_reference {
                hints[slot] = task.order_hint;
                unknown_slots |= 1 << slot;
            }
            if task.order_hint == next_shown {
                next_shown += 1;
                while hints.contains(&next_shown) {
                    next_shown += 1;
                }
            }
        }
        let this = &*self;
        // These threads are not those of rayon: one of them could wait for the device in the middle
        // of the work of another that has it.
        let coded: Vec<Result<Coded>> = match &with_place[..] {
            [(task, place)] => vec![this.code(task, place)],
            _ => std::thread::scope(|scope| {
                let start = |(task, place)| scope.spawn(move || this.code(task, place));
                let threads: Vec<_> =
                    with_place.iter().map(|(task, place)| (*task, place)).map(start).collect();
                let join = |thread: std::thread::ScopedJoinHandle<_>| {
                    thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                };
                threads.into_iter().map(join).collect()
            }),
        };
        let done = with_place.iter().zip(coded);
        done.map(|((task, place), coded)| {
            let coded = coded?;
            stages::stage("8 follow decoder", || self.finish_frame(task, place, coded))
        })
        .collect()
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
        let mut tip_planes: Option<[Plane; 3]> = None;
        let mut inter = match &header.inter {
            Some(inter) => {
                let step = if inter.mv_precision > QUARTER_SAMPLE { 1 } else { 2 };
                let mut sources = Vec::new();
                for (&slot, distance) in inter.ref_frame_idx.iter().zip(inter.frame_distance) {
                    let slot = self.slots[usize::from(slot)].as_ref();
                    let slot = slot.ok_or(Error::Unsupported("a missing reference"))?;
                    let pass = self.device.as_ref().map(|passes| &passes.motion);
                    let search = stages::stage("1 search references", || {
                        Search::new(&slot.reference, &source[0], lambda, step, pass)
                    })?;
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
                let closest = inter.closest.map(|reference| reference.unwrap_or(0).into());
                let has_tip = inter.tip.mode == TipFrameMode::AsReference;
                Some(analysis::Inter { sources, candidates, closest, has_tip, tip: None, step })
            }
            None => None,
        };

        if let Some(inter) = inter.as_mut().filter(|inter| inter.has_tip) {
            let interpolated = |i: usize| inter.interpolated(i, &source[i], bit_depth);
            let luma = stages::stage("2 interpolate tip", || interpolated(0));
            tip_reference = stages::stage("2 tip reference", || self.motion_reference(&luma));
            if self.device.is_some() {
                tip_planes = Some(stages::stage("2 interpolate tip", || {
                    [luma, interpolated(1), interpolated(2)]
                }));
            }
            let pass = self.device.as_ref().map(|passes| &passes.motion);
            inter.tip = Some(stages::stage("1 search tip", || {
                Search::new(&tip_reference, &source[0], lambda, inter.step, pass)
            })?);
        }
        let analysis = analysis::Analysis::new(source, bit_depth, &quant, inter.as_ref());
        let known = stages::stage(if is_key { "3 plan key" } else { "3 plan inter" }, || {
            Ok::<_, Error>(match (self.device.as_deref(), &inter) {
                (Some(device), Some(inter)) => Some(plan::superblocks(
                    |input| Ok(device.plan().run(input)?),
                    inter,
                    source,
                    bit_depth,
                    &quant,
                    tip_planes.as_ref(),
                )?),
                (Some(device), None) => Some(plan::key_superblocks(
                    |input| Ok(device.plan().run(input)?),
                    |input| Ok(lock(&device.trial).run(input)?),
                    source,
                    bit_depth,
                    &quant,
                )?),
                _ => None,
            })
        })?;
        let name = if is_key { "4 analysis key" } else { "4 analysis inter" };
        let (trees, planes) = stages::stage(name, || analysis.frame(known));
        let size = (source[0].width, source[0].height);
        let mut coder = coder::Coder::new(size, header.inter.as_ref());
        trees.iter().for_each(|tree| coder.superblock(tree));
        let symbols = coder.finish();
        let (tile, parsed) =
            stages::stage("5 symbols", || symbols.encode(&seq, &header, self.decoder.refs(), 0))?;
        let frame = CodedFrame::of_encoder(&seq, &header, parsed);
        let (header, mut filtered, errors) = {
            let mut pass = self.device.as_ref().map(|passes| lock(&passes.filter));
            stages::stage("6 filters", || {
                filters::choose(pass.as_deref_mut(), &frame, &planes, source)
            })?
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
        if !task.is_reference
            && let Some((tip, tip_planes, tip_errors)) =
                stages::stage("7 tip output", || self.interpolated(task, &header))?
            && quant.frame_cost(tip_errors, tip.len()) < quant.frame_cost(errors, data.len())
        {
            (data, planes) = (tip, tip_planes);
            filtered = planes.clone();
        }
        Ok(Coded { data, planes, filtered })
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
    fn finish_frame(&mut self, task: &Task, place: &Place, coded: Coded) -> Result<Encoded> {
        let Coded { data, planes, mut filtered } = coded;
        let is_key = task.order_hint == 0;
        let slot = if is_key { 0 } else { place.slot };
        let mut shown = Vec::new();
        for obu in ObuIter::new(&data) {
            let planes = || std::mem::take(&mut filtered).into();
            shown.extend(self.decoder.decode_known(&obu?, planes)?);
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
            let reference = self.motion_reference(&picture.planes[0]);
            let order_hint = task.order_hint;
            self.slots[slot] = Some(Slot { order_hint, picture: picture.clone(), reference });
        }
        Ok(Encoded { data, is_key, order_hint: task.order_hint, planes, picture })
    }
}

/// Finds out what is needed to code pictures, and calls `code_key` for the key frame before them if
/// there is one. The place of the group is the picture before it, whether that is a key frame that
/// is not coded, and the order hint of the first picture.
fn prepare(
    settings: &Settings,
    sequence: &SequenceHeader,
    device: Option<&Passes>,
    (last, is_key, first): (Option<&[Plane; 3]>, bool, i32),
    group: Vec<[Plane; 3]>,
    code_key: &mut dyn FnMut(&Task) -> Result<()>,
) -> Result<Group> {
    let steps = if group.is_empty() { Vec::new() } else { coding_order(group.len()) };
    let Settings { q_index, key_interval, group: size } = *settings;
    let sources: Vec<&[Plane; 3]> = last.into_iter().chain(&group).collect();
    let has_filter = size > 1 && !group.is_empty();
    if has_filter && last.is_none() {
        return Err(Error::Unsupported("a group without a key frame"));
    }
    let header = FrameHeader::simple_key_frame(sequence, q_index)?;
    let step = recon::Quantizers::new(&header, q_index, recon::LAMBDA).step();
    let bit_depth = sequence.bit_depth.into();
    let mut weights = Vec::new();
    if has_filter {
        let pictures: Vec<&Plane> = sources.iter().map(|planes| &planes[0]).collect();
        weights = stages::stage("0 importance", || {
            importance::weights(&pictures, &steps.concat(), bit_depth, step, device)
        })?;
    }
    // A picture without noise
    let clean = |picture: usize| {
        let range = if picture == 0 { KEY_FILTER_RANGE } else { FILTER_RANGE };
        stages::stage("0 denoise", || {
            denoise::filter(&sources, picture, range, bit_depth, step, device)
        })
    };
    let clean_key = if has_filter && is_key { Some(clean(0)?) } else { None };
    let clean_later = || -> Result<Vec<Option<[Plane; 3]>>> {
        // Those that many others need
        let needs_it = |step: &&Step| has_filter && step.level < FILTERED_LEVELS;
        let mut cleaned = vec![None; sources.len()];
        for step in steps.iter().flatten().filter(needs_it) {
            cleaned[step.offset] = Some(clean(step.offset)?);
        }
        Ok(cleaned)
    };
    // The key frame does not keep all processors busy.
    let cleaned = std::thread::scope(|scope| {
        let Some(key) = last.filter(|_| is_key) else { return clean_later() };
        let later = scope.spawn(clean_later);
        let is_copied = size == 1 && key_interval != 1;
        let other = if is_copied { KEY_FRAME_BOOST } else { 0 };
        let q_index = (q_index - boost(&weights, 0).unwrap_or(other)).max(1);
        let source = clean_key.as_ref().unwrap_or(key);
        let task = Task { source, q_index, order_hint: 0, is_reference: true };
        code_key(&task)?;
        later.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })?;
    Ok(Group { pictures: group, cleaned, weights, first, steps, position: 0 })
}
