//! The passes of the encoder that look at all areas of all superblocks at once: motion search in
//! each reference, and what each kind of prediction costs. Areas are the blocks that a superblock
//! can be divided into.
use crate::{
    Buffer, Context, Error, MemoryUse, Result,
    context::{
        ANY_ACCESS, Commands, Readback, Results, SHADER_ACCESS, SHADER_OR_INDIRECT, SHADER_WRITE,
        Staged, Submission, barrier,
    },
    program::{Program, shader},
};
use ash::vk;
use av2_dsp::plane::Plane;
use std::{
    sync::Arc,
    time::{Duration, Instant},
};

/// How many kinds of prediction have costs: the best reference, the second best one, the
/// interpolation, the average of two references, and warps of the two best references.
pub const KINDS: usize = 6;

/// The costs of areas that were skipped
pub const UNKNOWN: f32 = 1e30;

/// The intra modes of the specification without fine angles
pub const INTRA_MODES: usize = 13;

const SUPERBLOCK: usize = 64;

/// How many workgroups of a key frame one submission has. Systems reset devices that need seconds
/// for one, and small devices need a tenth of one for these.
const SUBMITTED_GROUPS: usize = 250_000;
/// How many superblocks of other frames a submission has at least. There are up to [`MOST_BANDS`].
const BAND: usize = 128;
const MOST_BANDS: usize = 8;
/// Workgroups in a row for a list, as in shaders/plan.glsl
const LIST_COLUMNS: u32 = 64;
/// How many invocations look at an area. Each step has a list for each.
const LANES: [u32; 3] = [8, 16, 64];

/// The shader after those of all steps
const TIP_SHADER: usize = 9 * (1 + LANES.len());
const SMALL_SHADER: usize = TIP_SHADER + 1;
/// The first of three
const SEARCH_SHADER: usize = SMALL_SHADER + 1;
const ORIGIN_SHADER: usize = SEARCH_SHADER + 3;
/// The first of four
const DENOISE_SHADER: usize = ORIGIN_SHADER + 1;
const STILL_SHADER: usize = DENOISE_SHADER + 4;
const LEAST_SHADER: usize = STILL_SHADER + 1;

/// As in shaders/plan.glsl: there is no list of the superblocks that are not still.
const ALL: u32 = u32::MAX;

/// As in shaders/plan_denoise.comp: how many counters there are for a plane, and which columns and rows
/// are counted
const BINS: usize = 4096;
const COUNTED: [usize; 2] = [3, 17];

/// How many samples around each plane are copies of the nearest ones, as in shaders/plan.glsl
const BORDER: usize = 96;

/// A block in a superblock
#[derive(Clone, Copy, Debug)]
pub struct PlanArea {
    pub at: (usize, usize),
    pub size: (usize, usize),
    /// The index of an area around this one. The first area is a whole superblock.
    pub parent: usize,
}

/// Mirrors `Found` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Found {
    vector: i32,
    /// Without the bits for the reference. At least [`UNKNOWN`] if the area was skipped, because it
    /// is not worth it to divide the one around it.
    pub cost: f32,
    /// The squared error of luma
    pub error: f32,
}

impl Found {
    pub fn mv(&self) -> [i32; 2] {
        unpack(self.vector)
    }
}

/// Mirrors `Pair` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Pair {
    references: i32,
    vectors: [i32; 2],
}

impl Pair {
    /// The two references and their vectors
    pub fn get(&self) -> Option<([usize; 2], [[i32; 2]; 2])> {
        let references = [self.references & 15, self.references >> 4].map(|r| r as usize);
        (self.references >= 0).then(|| (references, self.vectors.map(unpack)))
    }
}

fn unpack(vector: i32) -> [i32; 2] {
    [(vector as i16).into(), vector >> 16]
}

fn pack([row, column]: [i32; 2]) -> i32 {
    row & 0xffff | column << 16
}

/// Mirrors `Warp` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Warp {
    pub reference: i32,
    pub bits: f32,
    pub moved: [f32; 2],
    pub model: [f32; 4],
}

/// Mirrors `Numbers` in shaders/plan.glsl.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PlanNumbers {
    /// Quantizer steps by the logarithms of width and height less 2, plane, and DC or AC
    pub steps: [[[[f32; 2]; 3]; 5]; 5],
    pub weights: [f32; 3],
    /// How many squared errors a bit is worth
    pub lambda: f32,
    /// How many absolute errors a bit is worth
    pub lambda_root: f32,
    /// The bits for references
    pub single_bits: [f32; 8],
    pub tip_bits: f32,
    pub pair_bits: [[f32; 8]; 8],
    /// 1 for references that are shown before the picture
    pub past: [f32; 8],
    /// How many bits intra modes take besides their coefficients, and the most that they may cost
    /// compared to motion. The costs of others are not found.
    pub intra_bits: f32,
    pub intra_most: f32,
    /// The fewest bits that it takes to divide an area
    pub divided_bits: f32,
    /// Superblocks are still if their error without movement is worth fewer bits than this.
    pub still_bits: f32,
    /// The references of the interpolation
    pub closest: [i32; 2],
}

/// A picture for [`PlanPass`]
#[derive(Clone, Copy)]
pub struct PlanPicture<'a> {
    /// Three, or only luma if only vectors are needed
    pub planes: &'a [Plane],
    /// Pictures with the same number have the same samples, so that they stay on the device. 0 is for
    /// those that are not used again.
    pub id: u64,
}

/// An interpolation between two references, which the device makes
#[derive(Clone, Copy)]
pub struct PlanTip<'a> {
    pub references: [usize; 2],
    /// Those to each, for each 8x8 luma samples
    pub vectors: &'a [[[i32; 2]; 2]],
}

/// What a plan is for
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanGoal {
    /// Everything about a frame
    Frame,
    /// Only a vector for each area in each reference
    Vectors,
    /// Also how well each block of 16x16 samples is predicted, in [`PlanOutput::costs`]: from the samples
    /// around it, from one reference, the other one, and from both. For the first area all of this is
    /// missing, and the others are these blocks.
    Origins,
    /// Also [`PlanOutput::filtered`]. The areas are the same. All pictures have three planes.
    Denoise,
}

pub struct PlanInput<'a> {
    /// The source and the references. There are none for a key frame.
    pub pictures: &'a [PlanPicture<'a>],
    /// About the decoded picture, if it is known. Intra modes predict from this instead of the
    /// source.
    pub decoded: Option<&'a [Plane]>,
    /// Another reference
    pub tip: Option<PlanTip<'a>>,
    pub bit_depth: u32,
    /// Parents come first, and areas with fewer areas around them.
    pub areas: &'a [PlanArea],
    pub numbers: &'a PlanNumbers,
    /// Vectors are multiples of this, in units of 1/8 sample.
    pub step: i32,
    pub goal: PlanGoal,
    /// For each superblock and reference without the interpolation, where nothing moves: a bit for each
    /// 8x8 samples, row by row
    pub fixed: Option<&'a [u64]>,
}

/// The results for each superblock and area. Superblocks that are still have only
/// [`PlanOutput::still`].
pub struct PlanOutput {
    still: Results<[u32; 2]>,
    /// For each reference
    pub found: Results<Found>,
    pub pairs: Results<Pair>,
    pub costs: Results<[f32; KINDS]>,
    /// For the two best references
    pub warps: Results<[Warp; 2]>,
    /// The source without noise that the references do not share
    pub filtered: Option<[Plane; 3]>,
    /// What the best motion, and luma and chroma with the best intra mode cost
    pub least: Results<[f32; 3]>,
    /// How long the device took for each of [`PLAN_PARTS`], if it can tell
    pub times: Option<[Duration; PLAN_PARTS.len()]>,
    /// How long the host took to prepare the buffers
    pub host_time: Duration,
}

impl PlanOutput {
    /// The reference that is enough for a superblock without movement, if it is still
    pub fn still(&self, superblock: usize) -> Option<usize> {
        Some(self.still.get(1 + superblock)?[1].checked_sub(1)? as usize)
    }
}

/// What the device does for a plan, in this order
pub const PLAN_PARTS: [&str; 8] = [
    "3b device: search",
    "3b device: vectors",
    "3b device: simple",
    "3b device: pairs",
    "3b device: warps",
    "3b device: costs",
    "3b device: intra",
    "3b device: copies",
];

/// Writes the samples of a plane and its border from a byte on: as bytes, or with 16 bits each
fn write_with_border(plane: &Plane, is_narrow: bool, buffer: &mut Buffer<u8>, start: usize) {
    let stride = plane.width + 2 * BORDER;
    let line_size = if is_narrow { stride } else { 2 * stride };
    let mut bytes = vec![0; line_size];
    for y in 0..plane.height + 2 * BORDER {
        // The rows above the first one and below the last one repeat it.
        if !(1..=BORDER).contains(&y) && y < plane.height + BORDER {
            let row = plane.row(y.saturating_sub(BORDER));
            if is_narrow {
                let (left, rest) = bytes.split_at_mut(BORDER);
                let (own, right) = rest.split_at_mut(plane.width);
                left.fill(row[0] as u8);
                own.iter_mut().zip(row).for_each(|(byte, &sample)| *byte = sample as u8);
                right.fill(row[plane.width - 1] as u8);
            } else {
                let samples = std::iter::repeat_n(&row[0], BORDER).chain(row);
                let samples = samples.chain(std::iter::repeat(&row[plane.width - 1]));
                let pairs = bytes.as_chunks_mut().0.iter_mut().zip(samples);
                pairs.for_each(|(pair, sample)| *pair = sample.to_ne_bytes());
            }
        }
        buffer.write(start + y * line_size, &bytes);
    }
}

/// A place for a picture on the device
#[derive(Clone, Copy, Default)]
struct Slot {
    /// See [`PlanPicture::id`]
    id: u64,
    planes: usize,
    /// The number of the run that used it last
    used: u64,
}

/// Which pictures the device has
#[derive(Default)]
struct Slots {
    slots: Vec<Slot>,
    /// The buffer and the size of a slot in bytes
    place: (vk::Buffer, usize),
    runs: u64,
}

impl Slots {
    /// Forgets all pictures if their place changed.
    fn prepare(&mut self, place: (vk::Buffer, usize), count: usize) {
        if self.place != place {
            self.slots.clear();
            self.place = place;
        }
        self.slots.resize(count, Slot::default());
        self.runs += 1;
    }

    /// The slot of a picture, if the device has it
    fn find(&mut self, id: u64, planes: usize) -> Option<usize> {
        let found =
            self.slots.iter().position(|slot| id != 0 && slot.id == id && slot.planes >= planes)?;
        self.slots[found].used = self.runs;
        Some(found)
    }

    /// The slot that was not in use for the longest time, for another picture
    fn replace(&mut self, id: u64, planes: usize) -> usize {
        let oldest = (0..self.slots.len()).min_by_key(|&i| self.slots[i].used).unwrap_or(0);
        self.slots[oldest] = Slot { id, planes, used: self.runs };
        oldest
    }
}

/// The planes of a picture without borders
fn planes_of(bytes: &[u8], sizes: [(usize, usize); 3], sample_size: usize) -> [Plane; 3] {
    let mut rest = bytes;
    sizes.map(|(width, height)| {
        Plane::from_rows(width, height, |_, out| {
            let (row, others) = rest.split_at(width * sample_size);
            if sample_size == 1 {
                out.extend(row.iter().map(|&byte| u16::from(byte)));
            } else {
                out.extend(row.as_chunks().0.iter().map(|pair| u16::from_ne_bytes(*pair)));
            }
            rest = others;
        })
    })
}

#[derive(Default)]
struct Buffers {
    slots: Slots,
    tip_vectors: Staged<[i32; 2]>,
    samples: Staged<u8>,
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
    starts: Option<Buffer<i32>>,
    numbers: Staged<PlanNumbers>,
    found: Readback<Found>,
    pairs: Readback<Pair>,
    costs: Readback<[f32; KINDS]>,
    /// Of luma and of chroma, for each mode
    intra_costs: Option<Buffer<[[f32; 2]; INTRA_MODES]>>,
    least: Readback<[f32; 3]>,
    warps: Readback<[Warp; 2]>,
    items: Option<Buffer<u32>>,
    groups: Staged<[u32; 4]>,
    moved: Option<Buffer<u8>>,
    counts: Option<Buffer<u32>>,
    filtered: Readback<u8>,
    still: Readback<[u32; 2]>,
    fixed: Staged<u64>,
}

pub struct PlanPass {
    /// The fewest pictures that the device has room for
    least_slots: usize,
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl PlanPass {
    /// The device keeps at least so many pictures, with those of a plan.
    pub fn new(context: &Arc<Context>, least_slots: usize) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 256
            || limits.max_compute_work_group_size[0] < 256
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            least_slots,
            context: context.clone(),
            program: None,
            buffers: Buffers::default(),
            submission: Submission::new(context)?,
        })
    }

    pub fn run(&mut self, input: &PlanInput) -> Result<PlanOutput> {
        let began = Instant::now();
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            // For each step what makes its lists, and then the shader for each number of lanes
            let shaders = [
                (shader!("plan_motion"), 0),
                (shader!("plan_motion"), 1),
                (shader!("plan_warp").narrow(), 0),
                (shader!("plan_cost").narrow(), 0),
                (shader!("plan_cost").narrow(), 1),
                (shader!("plan_intra").narrow(), 0),
                (shader!("plan_intra").narrow(), 0),
                (shader!("plan_intra").narrow(), 1),
                (shader!("plan_cost").narrow(), 0),
            ];
            let mut all = Vec::new();
            for (step, (shader, kind)) in (0..).zip(shaders) {
                all.push((shader!("plan_select"), vec![step]));
                all.extend(LANES.map(|lanes| (shader, vec![kind, depth, lanes])));
            }
            all.push((shader!("plan_tip"), vec![0, depth, 64]));
            all.push((shader!("plan_small"), vec![0, depth, 64]));
            all.extend((0..3).map(|stage| (shader!("plan_search"), vec![stage, depth, 64])));
            all.push((shader!("plan_origin"), vec![0, depth, 16]));
            all.extend((0..4).map(|stage| (shader!("plan_denoise"), vec![stage, depth, 64])));
            all.push((shader!("plan_still"), vec![0, depth, 64]));
            all.push((shader!("plan_least"), vec![0, depth, 64]));
            let shaders: Vec<_> = all.iter().map(|(shader, v)| (*shader, &v[..])).collect();
            self.program = Some((depth, Program::new(&context, 19, 48, &shaders)?));
        }
        let program = &self.program.as_ref().expect("just made").1;
        let is_frame = input.goal == PlanGoal::Frame;

        let source = &input.pictures[0].planes[0];
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let superblocks = columns * rows;
        // With the interpolation
        let pictures = input.pictures.len() + usize::from(input.tip.is_some());
        let references = pictures - 1;
        let count = superblocks * input.areas.len();
        let len = |(width, height): (usize, usize)| (width + 2 * BORDER) * (height + 2 * BORDER);
        let size = (source.width, source.height);
        let sizes = [size, (size.0 / 2, size.1 / 2), (size.0 / 2, size.1 / 2)];

        let buffers = &mut self.buffers;
        // Samples of 8 bits are bytes.
        let sample_size = if depth == 8 { 1 } else { 2 };
        // After the planes there is a small one of bytes, with its border.
        let small_size = ((size.0 + 2 * BORDER) / 4, (size.1 + 2 * BORDER) / 4);
        let small_start = sizes.map(len).iter().sum::<usize>();
        let in_slot = small_start + (small_size.0 * small_size.1 / sample_size).next_multiple_of(4);
        let slot_size = in_slot * sample_size;
        let wanted = pictures + usize::from(input.decoded.is_some());
        let slot_count = wanted.max(buffers.slots.slots.len()).max(self.least_slots);
        let samples =
            buffers.samples.reserve(&context, slot_count * slot_size, MemoryUse::Upload)?;
        let slots = &mut buffers.slots;
        slots.prepare((samples.device, slot_size), slot_count);
        // Those that the device has must not make room for others.
        let found: Vec<Option<usize>> = input
            .pictures
            .iter()
            .map(|picture| slots.find(picture.id, picture.planes.len()))
            .collect();
        let mut layouts = Vec::new();
        let mut regions = Vec::new();
        let mut small_layouts = Vec::new();
        let mut add = |slot: usize, planes: Option<&[Plane]>| {
            small_layouts.push(
                [
                    (slot * in_slot + small_start) * sample_size,
                    small_size.0,
                    size.0 / 4,
                    size.1 / 4,
                ]
                .map(|v| v as u32),
            );
            let mut start = slot * in_slot;
            for (i, &(width, height)) in sizes.iter().enumerate() {
                if let Some(plane) = planes.and_then(|planes| planes.get(i)) {
                    assert_eq!((plane.width, plane.height), (width, height));
                    write_with_border(plane, depth == 8, samples.host, start * sample_size);
                    let at = (start * sample_size) as u64;
                    let region = vk::BufferCopy::default().src_offset(at).dst_offset(at);
                    regions.push(region.size((len((width, height)) * sample_size) as u64));
                }
                let stride = width + 2 * BORDER;
                let offset = start + BORDER * stride + BORDER;
                layouts.push([offset, stride, width, height].map(|v| v as u32));
                start += len((width, height));
            }
        };
        let mut new_pictures = Vec::new();
        for (i, (picture, found)) in input.pictures.iter().zip(found).enumerate() {
            match found {
                Some(slot) => add(slot, None),
                None => {
                    let slot = slots.replace(picture.id, picture.planes.len());
                    add(slot, Some(picture.planes));
                    new_pictures.push(i);
                }
            }
        }
        if input.tip.is_some() {
            add(slots.replace(0, 0), None);
        }
        if let Some(decoded) = input.decoded {
            add(slots.replace(0, 0), Some(decoded));
        }
        let tip = input.tip.iter().flat_map(|tip| tip.vectors);
        let mut tip_vectors: Vec<[i32; 2]> = tip.map(|mvs| mvs.map(pack)).collect();
        // Something to bind
        tip_vectors.resize(tip_vectors.len().max(1), [0; 2]);
        let tip_vectors = buffers.tip_vectors.upload(&context, &tip_vectors)?;
        let first_small = layouts.len() as i32;
        layouts.append(&mut small_layouts);
        let layouts = buffers.layouts.upload(&context, &layouts)?;
        let areas = input.areas.iter().map(|area| {
            let bytes = [area.at.0, area.at.1, area.size.0, area.size.1].map(|v| v as u8);
            [u32::from_le_bytes(bytes), area.parent as u32]
        });
        let areas: Vec<[u32; 2]> = areas.collect();
        let area_buffer = buffers.areas.upload(&context, &areas)?;
        let count_of_starts = 2 * superblocks * references.max(1);
        let starts = &mut buffers.starts;
        let starts = Buffer::reserve(starts, &context, count_of_starts, MemoryUse::Device)?.raw;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        let mut found = buffers.found.reserve(&context, count * references)?;
        let mut pairs = buffers.pairs.reserve(&context, count)?;
        let mut costs = buffers.costs.reserve(&context, count)?;
        let modes = &mut buffers.intra_costs;
        let modes = Buffer::reserve(modes, &context, count, MemoryUse::Device)?.raw;
        let mut least = buffers.least.reserve(&context, count)?;
        let mut warps = buffers.warps.reserve(&context, count)?;
        let luma = source.width * source.height;
        let has_filtered = input.goal == PlanGoal::Denoise && references > 0;
        // Without borders
        let frame_size = if has_filtered { (luma + luma / 2) * sample_size } else { 4 };
        let (device, others) = (MemoryUse::Device, references.max(1));
        let moved = Buffer::reserve(&mut buffers.moved, &context, others * frame_size, device)?.raw;
        let counters = others * 3 * (BINS + 1);
        let counts = Buffer::reserve(&mut buffers.counts, &context, counters, device)?.raw;
        let mut filtered = buffers.filtered.reserve(&context, frame_size)?;
        let has_still = is_frame && references > 0 && input.numbers.still_bits > 0.0;
        let fixed = buffers.fixed.upload(&context, input.fixed.unwrap_or(&[0]))?;
        let mut still = buffers.still.reserve(&context, 1 + superblocks)?;
        // The areas with the same number of areas around them do not need each other.
        let mut depths = Vec::with_capacity(areas.len());
        for (i, area) in input.areas.iter().enumerate() {
            depths.push(if i == 0 { 0 } else { depths[area.parent] + 1 });
        }
        let levels: Vec<usize> = depths.chunk_by(|a, b| a == b).map(|level| level.len()).collect();
        // What comes after each other: the step, the areas, and which of `PLAN_PARTS` it is
        let mut steps = Vec::new();
        let by_level = |steps: &mut Vec<_>, step, part| {
            let mut first = 0;
            for len in &levels {
                steps.push((step, first, *len, part));
                first += len;
            }
        };
        if references > 0 {
            by_level(&mut steps, 0, 1);
        }
        if references > 0 && is_frame {
            // Simple motion and one intra mode tell whether others are worth it.
            steps.push((3, 0, areas.len(), 2));
            steps.push((5, 0, areas.len(), 2));
            steps.push((1, 0, areas.len(), 3));
            by_level(&mut steps, 2, 4);
            steps.push((8, 0, areas.len(), 5));
            steps.push((4, 0, areas.len(), 5));
        }
        if is_frame {
            steps.push((6, 0, areas.len(), 6));
            steps.push((7, 0, areas.len(), 6));
        }
        let (band, in_area) = match references {
            0 => ((SUBMITTED_GROUPS / (areas.len() * INTRA_MODES)).max(1), INTRA_MODES),
            _ => (superblocks.div_ceil(MOST_BANDS).max(BAND), references.max(KINDS)),
        };
        let list_size = in_area * band.min(superblocks) * areas.len();
        let items = Buffer::reserve(
            &mut buffers.items,
            &context,
            LANES.len() * list_size,
            MemoryUse::Device,
        )?;
        // Each submission has its own lists: an earlier one may still read those that it made.
        let lists = LANES.len() * steps.len();
        let empty = vec![[LIST_COLUMNS, 0, 1, 0]; lists * superblocks.div_ceil(band)];
        let groups = buffers.groups.upload(&context, &empty)?;
        program.set_buffers(&[
            samples.device,
            layouts.device,
            area_buffer.device,
            starts,
            numbers.device,
            found.device,
            pairs.device,
            costs.device,
            warps.device,
            modes,
            items.raw,
            groups.device,
            tip_vectors.device,
            moved,
            counts,
            filtered.device,
            still.device,
            fixed.device,
            least.device,
        ]);

        let prepared = began.elapsed();
        self.submission.reset()?;
        // Submissions follow each other on the same queue.
        let queue = context.choose_queue([]);
        // The vectors that the search of each superblock begins with
        let search = |commands: Commands| {
            unsafe { context.device.cmd_fill_buffer(commands.raw, starts, 0, vk::WHOLE_SIZE, 0) };
            program.push(commands, 11, &[first_small]);
            program.bind(commands, SMALL_SHADER);
            for &picture in &new_pictures {
                program.push(commands, 0, &[picture as i32]);
                let groups = (small_size.0.div_ceil(32), small_size.1.div_ceil(8));
                program.dispatch(commands, groups);
            }
            barrier(&context.device, commands, ANY_ACCESS, ANY_ACCESS);
            for stage in 0..3 {
                program.bind(commands, SEARCH_SHADER + stage);
                // There is little movement in the interpolation.
                program.dispatch_range(commands, 0..superblocks * (input.pictures.len() - 1));
                // The second one has nothing to do with the first.
                if stage != 1 {
                    barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                }
            }
        };
        let prepare = |commands: Commands, is_first: bool| {
            if is_first {
                if samples.host.raw != samples.device {
                    context.copy_regions(commands, samples.host.raw, samples.device, &regions);
                }
                tip_vectors.to_device(&context, commands);
                layouts.to_device(&context, commands);
                area_buffer.to_device(&context, commands);
                numbers.to_device(&context, commands);
                groups.to_device(&context, commands);
                fixed.to_device(&context, commands);
            }
            let push = [
                0,
                areas.len() as i32,
                references as i32,
                input.tip.is_some().into(),
                columns as i32,
                input.step,
                if input.decoded.is_some() { 3 * pictures as i32 } else { 0 },
            ];
            program.push(commands, 0, &push);
            if let Some(tip) = input.tip.filter(|_| is_first) {
                program.bind(commands, TIP_SHADER);
                program.push(commands, 10, &tip.references.map(|reference| reference as i32));
                for (i, (width, height)) in sizes.into_iter().enumerate() {
                    program.push(commands, 0, &[i as i32]);
                    let groups = |size: usize| (size + 2 * BORDER).div_ceil(32);
                    program.dispatch(commands, (groups(width), groups(height)));
                }
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
            }
            if is_first {
                let first = if has_still { 0 } else { ALL };
                let fill = |at, value| unsafe {
                    context.device.cmd_fill_buffer(commands.raw, still.device, at, 4, value)
                };
                fill(0, first);
                fill(4, input.fixed.is_some().into());
                barrier(&context.device, commands, ANY_ACCESS, ANY_ACCESS);
            }
            if is_first && has_still {
                program.bind(commands, STILL_SHADER);
                program.dispatch(commands, (superblocks, 1));
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
            }
            if is_first && references > 0 {
                search(commands);
                program.push(commands, 0, &push);
            }
        };
        // What follows the vectors
        let denoise = |commands: Commands| {
            unsafe { context.device.cmd_fill_buffer(commands.raw, counts, 0, vk::WHOLE_SIZE, 0) };
            barrier(&context.device, commands, ANY_ACCESS, ANY_ACCESS);
            for stage in 0..4 {
                program.bind(commands, DENOISE_SHADER + stage);
                for (plane, (width, height)) in sizes.into_iter().enumerate() {
                    program.push(commands, 0, &[plane as i32]);
                    let (columns, rows, pictures) = match stage {
                        0 => (width.div_ceil(32), height.div_ceil(32), references),
                        1 => {
                            let [x, y] = COUNTED;
                            (width.div_ceil(x).div_ceil(64), height.div_ceil(y), references)
                        }
                        2 => (references, 1, 1),
                        _ => (width.div_ceil(8), height.div_ceil(8), 1),
                    };
                    program.dispatch_layers(commands, (columns, rows), pictures);
                }
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
            }
            filtered.to_host(&context, commands);
        };
        let finish = |commands: Commands| {
            if input.goal == PlanGoal::Origins && references > 0 {
                program.bind(commands, ORIGIN_SHADER);
                program.push(commands, 7, &[0, superblocks as i32]);
                program.dispatch(commands, ((superblocks * 16).div_ceil(4), 1));
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                costs.to_host(&context, commands);
            }
            if has_filtered {
                denoise(commands);
            }
            if references > 0 {
                found.to_host(&context, commands);
            }
            if references > 0 && is_frame {
                pairs.to_host(&context, commands);
                costs.to_host(&context, commands);
                warps.to_host(&context, commands);
            }
            if is_frame {
                program.bind(commands, LEAST_SHADER);
                program.push(commands, 7, &[0, superblocks as i32]);
                let groups = count.div_ceil(64);
                let columns = LIST_COLUMNS as usize;
                program.dispatch(commands, (groups.min(columns), groups.div_ceil(columns)));
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                least.to_host(&context, commands);
            }
            if has_still {
                still.to_host(&context, commands);
            }
        };
        let wait = |commands| barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
        const TIMES: usize = PLAN_PARTS.len() + 1;
        let time = |commands, i: usize| context.write_timestamp(commands, i as u32);
        let mut time_count = 0;
        for (i, first) in (0..superblocks).step_by(band).enumerate() {
            self.submission.submit(queue, [], |commands: Commands| {
                time(commands, i * TIMES);
                prepare(commands, first == 0);
                let count = band.min(superblocks - first);
                let mut next = 1;
                for (list, &(step, area, len, part)) in steps.iter().enumerate() {
                    while next <= part {
                        time(commands, i * TIMES + next);
                        next += 1;
                    }
                    let list = lists * i + LANES.len() * list;
                    program.push(commands, 0, &[area as i32]);
                    program.push(
                        commands,
                        7,
                        &[first, count, len, list, list_size].map(|v| v as i32),
                    );
                    let shader = (1 + LANES.len()) * step;
                    program.bind(commands, shader);
                    program.dispatch(commands, ((count * len).div_ceil(64), 1));
                    barrier(&context.device, commands, SHADER_WRITE, SHADER_OR_INDIRECT);
                    for lanes in 0..LANES.len() {
                        program.push(commands, 10, &[(list + lanes) as i32]);
                        program.bind(commands, shader + 1 + lanes);
                        program.dispatch_indirect(commands, groups.device, list + lanes);
                    }
                    wait(commands);
                }
                while next < TIMES {
                    if next == TIMES - 1 && first + count == superblocks {
                        finish(commands);
                    }
                    time(commands, i * TIMES + next);
                    next += 1;
                }
            })?;
            time_count += TIMES;
        }
        self.submission.wait()?;
        // Without references, only the intra modes have results.
        let results = if references == 0 || !is_frame { 0 } else { count };
        found.finish(count * references)?;
        pairs.finish(results)?;
        let has_costs = is_frame || input.goal == PlanGoal::Origins;
        costs.finish(if references > 0 && has_costs { count } else { 0 })?;
        filtered.finish(if has_filtered { frame_size } else { 0 })?;
        least.finish(if is_frame { count } else { 0 })?;
        warps.finish(results)?;
        still.finish(if has_still { 1 + superblocks } else { 0 })?;
        let mut output = PlanOutput {
            still,
            found,
            pairs,
            costs,
            least,
            warps,
            filtered: has_filtered.then(|| planes_of(&filtered, sizes, sample_size)),
            times: None,
            host_time: prepared,
        };
        if let Some(times) = self.submission.timestamp_list(time_count.max(1) - 1)? {
            let parts = |i| times.iter().skip(i).step_by(TIMES).sum();
            output.times = Some(std::array::from_fn(parts));
        }
        Ok(output)
    }
}
