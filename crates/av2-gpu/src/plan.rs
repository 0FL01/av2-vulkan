//! The passes of the encoder that look at all areas of all superblocks at once: motion search in
//! each reference, and what each kind of prediction costs. Areas are the blocks that a superblock
//! can be divided into.
use crate::{
    Buffer, Context, MemoryUse, Result,
    context::{
        Commands, SHADER_ACCESS, SHADER_OR_INDIRECT, SHADER_WRITE, Staged, Submission, barrier,
    },
    program::{Program, shader},
};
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
}

pub struct PlanInput<'a> {
    /// The source, the references, and the interpolation between them if there is one. There are
    /// none for a key frame. They have three planes, or only luma if only vectors are needed.
    pub pictures: &'a [&'a [Plane]],
    /// About the decoded picture, if it is known. Intra modes predict from this instead of the
    /// source.
    pub decoded: Option<&'a [Plane]>,
    pub has_tip: bool,
    pub bit_depth: u32,
    /// Parents come first, and areas with fewer areas around them.
    pub areas: &'a [PlanArea],
    /// For each superblock and reference
    pub starts: &'a [[[i32; 2]; 2]],
    pub numbers: &'a PlanNumbers,
    /// Vectors are multiples of this, in units of 1/8 sample.
    pub step: i32,
    /// Finds nothing else than a vector in each reference.
    pub only_vectors: bool,
}

/// The results for each superblock and area
pub struct PlanOutput {
    /// For each reference
    pub found: Vec<Found>,
    pub pairs: Vec<Pair>,
    pub costs: Vec<[f32; KINDS]>,
    /// For the two best references
    pub warps: Vec<[Warp; 2]>,
    /// Of luma and of chroma
    pub intra_costs: Vec<[[f32; 2]; INTRA_MODES]>,
    /// How long the device took for each of [`PLAN_PARTS`], if it can tell
    pub times: Option<[Duration; PLAN_PARTS.len()]>,
    /// How long the host took to prepare the buffers
    pub host_time: Duration,
}

/// What the device does for a plan, in this order
pub const PLAN_PARTS: [&str; 7] = [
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
    let mut line = vec![0; stride];
    let mut bytes = vec![0; line_size];
    for y in 0..plane.height + 2 * BORDER {
        // The rows above the first one and below the last one repeat it.
        if !(1..=BORDER).contains(&y) && y < plane.height + BORDER {
            let row = plane.row(y.saturating_sub(BORDER));
            line[..BORDER].fill(row[0]);
            line[BORDER..][..plane.width].copy_from_slice(&row[..plane.width]);
            line[BORDER + plane.width..].fill(row[plane.width - 1]);
            if is_narrow {
                bytes.iter_mut().zip(&line).for_each(|(byte, &sample)| *byte = sample as u8);
            } else {
                let pairs = bytes.chunks_exact_mut(2).zip(&line);
                pairs.for_each(|(pair, sample)| pair.copy_from_slice(&sample.to_ne_bytes()));
            }
        }
        buffer.write(start + y * line_size, &bytes);
    }
}

#[derive(Default)]
struct Buffers {
    samples: Staged<u8>,
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
    starts: Staged<i32>,
    numbers: Staged<PlanNumbers>,
    found: Staged<Found>,
    pairs: Staged<Pair>,
    costs: Staged<[f32; KINDS]>,
    intra_costs: Staged<[[f32; 2]; INTRA_MODES]>,
    warps: Staged<[Warp; 2]>,
    items: Option<Buffer<u32>>,
    groups: Staged<[u32; 4]>,
}

pub struct PlanPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl PlanPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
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
            let shaders: Vec<_> = all.iter().map(|(shader, v)| (*shader, &v[..])).collect();
            self.program = Some((depth, Program::new(&context, 12, 48, &shaders)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let source = &input.pictures[0][0];
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let superblocks = columns * rows;
        let references = input.pictures.len() - 1;
        let count = superblocks * input.areas.len();
        let planes = || input.pictures.iter().copied().chain(input.decoded).flatten();
        let len = |plane: &Plane| (plane.width + 2 * BORDER) * (plane.height + 2 * BORDER);

        let buffers = &mut self.buffers;
        // Samples of 8 bits are bytes.
        let sample_size = if depth == 8 { 1 } else { 2 };
        let count_samples = planes().map(len).sum::<usize>() * sample_size;
        let samples = buffers.samples.reserve(&context, count_samples, MemoryUse::Upload)?;
        let mut layouts = Vec::new();
        let mut start = 0;
        for picture in input.pictures.iter().copied().chain(input.decoded) {
            for plane in picture {
                write_with_border(plane, depth == 8, samples.host, start * sample_size);
                let stride = plane.width + 2 * BORDER;
                let offset = start + BORDER * stride + BORDER;
                layouts.push([offset, stride, plane.width, plane.height].map(|v| v as u32));
                start += len(plane);
            }
            // The shaders expect three.
            layouts.resize(layouts.len().next_multiple_of(3), [0; 4]);
        }
        let layouts = buffers.layouts.upload(&context, &layouts)?;
        let areas = input.areas.iter().map(|area| {
            let bytes = [area.at.0, area.at.1, area.size.0, area.size.1].map(|v| v as u8);
            [u32::from_le_bytes(bytes), area.parent as u32]
        });
        let areas: Vec<[u32; 2]> = areas.collect();
        let area_buffer = buffers.areas.upload(&context, &areas)?;
        let starts: Vec<i32> = input.starts.iter().flatten().map(|&mv| pack(mv)).collect();
        assert_eq!(starts.len(), 2 * superblocks * references);
        let start_buffer = buffers.starts.upload(&context, &starts)?;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        let result = MemoryUse::Readback;
        let found = buffers.found.reserve(&context, count * references, result)?;
        let pairs = buffers.pairs.reserve(&context, count, result)?;
        let costs = buffers.costs.reserve(&context, count, result)?;
        let modes = buffers.intra_costs.reserve(&context, count, result)?;
        let warps = buffers.warps.reserve(&context, count, result)?;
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
            by_level(&mut steps, 0, 0);
        }
        if references > 0 && !input.only_vectors {
            // Simple motion and one intra mode tell whether others are worth it.
            steps.push((3, 0, areas.len(), 1));
            steps.push((5, 0, areas.len(), 1));
            steps.push((1, 0, areas.len(), 2));
            by_level(&mut steps, 2, 3);
            steps.push((8, 0, areas.len(), 4));
            steps.push((4, 0, areas.len(), 4));
        }
        if !input.only_vectors {
            steps.push((6, 0, areas.len(), 5));
            steps.push((7, 0, areas.len(), 5));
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
            start_buffer.device,
            numbers.device,
            found.device,
            pairs.device,
            costs.device,
            warps.device,
            modes.device,
            items.raw,
            groups.device,
        ]);

        let prepared = began.elapsed();
        self.submission.reset()?;
        // Submissions follow each other on the same queue.
        let queue = context.choose_queue([]);
        let prepare = |commands: Commands, is_first: bool| {
            if is_first {
                samples.to_device(&context, commands);
                layouts.to_device(&context, commands);
                area_buffer.to_device(&context, commands);
                start_buffer.to_device(&context, commands);
                numbers.to_device(&context, commands);
                groups.to_device(&context, commands);
            }
            let push = [
                0,
                areas.len() as i32,
                references as i32,
                input.has_tip.into(),
                columns as i32,
                input.step,
                if input.decoded.is_some() { 3 * input.pictures.len() as i32 } else { 0 },
            ];
            program.push(commands, 0, &push);
        };
        let finish = |commands: Commands| {
            if references > 0 {
                found.to_host(&context, commands);
            }
            if references > 0 && !input.only_vectors {
                pairs.to_host(&context, commands);
                costs.to_host(&context, commands);
                warps.to_host(&context, commands);
            }
            if !input.only_vectors {
                modes.to_host(&context, commands);
            }
        };
        let wait = |commands| barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
        const TIMES: usize = PLAN_PARTS.len() + 1;
        let time = |commands, i: usize| context.write_timestamp(commands, i as u32);
        let mut time_count = 0;
        for (i, first) in (0..superblocks).step_by(band).enumerate() {
            self.submission.submit(queue, [], |commands: Commands| {
                prepare(commands, first == 0);
                let count = band.min(superblocks - first);
                let mut next = 0;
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
        let results = if references == 0 || input.only_vectors { 0 } else { count };
        let mut output = PlanOutput {
            found: found.host.slice(count * references)?.to_vec(),
            pairs: pairs.host.slice(results)?.to_vec(),
            costs: costs.host.slice(results)?.to_vec(),
            intra_costs: modes.host.slice(if input.only_vectors { 0 } else { count })?.to_vec(),
            warps: warps.host.slice(results)?.to_vec(),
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
