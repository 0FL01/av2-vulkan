//! The passes of the encoder that look at all areas of all superblocks at once: motion search in
//! each reference, and what each kind of prediction costs. Areas are the blocks that a superblock
//! can be divided into.
use crate::{
    Context, MemoryUse, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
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

/// How many of them are compared with motion: DC, vertical, horizontal, Paeth and smooth
const MOTION_INTRA_MODES: usize = 5;

const SUPERBLOCK: usize = 64;

/// About how many workgroups one submission has. Systems reset devices that need seconds for one,
/// and small devices need a tenth of one for these.
const SUBMITTED_GROUPS: usize = 250_000;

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
    /// How long the host took to prepare the buffers, and to copy the results
    pub host_times: [Duration; 2],
}

/// What the device does for a plan, in this order
pub const PLAN_PARTS: [&str; 6] = [
    "3b device: vectors",
    "3b device: pairs",
    "3b device: warps",
    "3b device: costs",
    "3b device: intra",
    "3b device: copies",
];

fn with_border(plane: &Plane) -> Vec<u16> {
    let stride = plane.width + 2 * BORDER;
    let mut result = vec![0; stride * (plane.height + 2 * BORDER)];
    for (y, out) in result.chunks_exact_mut(stride).enumerate() {
        let row = plane.row(y.saturating_sub(BORDER).min(plane.height - 1));
        out[..BORDER].fill(row[0]);
        out[BORDER..][..plane.width].copy_from_slice(&row[..plane.width]);
        out[BORDER + plane.width..].fill(row[plane.width - 1]);
    }
    result
}

#[derive(Default)]
struct Buffers {
    samples: Staged<u16>,
    layouts: Staged<[u32; 4]>,
    areas: Staged<[u32; 2]>,
    starts: Staged<i32>,
    numbers: Staged<PlanNumbers>,
    found: Staged<Found>,
    pairs: Staged<Pair>,
    costs: Staged<[f32; KINDS]>,
    intra_costs: Staged<[[f32; 2]; INTRA_MODES]>,
    warps: Staged<[Warp; 2]>,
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
            let intra_modes = INTRA_MODES as u32;
            let shaders: [(_, &[u32]); 6] = [
                (shader!("plan_motion"), &[0, depth]),
                (shader!("plan_motion"), &[1, depth]),
                (shader!("plan_warp"), &[depth]),
                (shader!("plan_cost"), &[KINDS as u32, depth]),
                (shader!("plan_intra"), &[intra_modes, depth, intra_modes]),
                (shader!("plan_intra"), &[intra_modes, depth, MOTION_INTRA_MODES as u32]),
            ];
            self.program = Some((depth, Program::new(&context, 10, 28, &shaders)?));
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
        let count_samples = planes().map(len).sum();
        let samples = buffers.samples.reserve(&context, count_samples, MemoryUse::Upload)?;
        let mut layouts = Vec::new();
        let mut start = 0;
        for picture in input.pictures.iter().copied().chain(input.decoded) {
            for plane in picture {
                samples.host.write(start, &with_border(plane));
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
        ]);

        // The areas with the same number of areas around them do not need each other.
        let mut depths = Vec::with_capacity(areas.len());
        for (i, area) in input.areas.iter().enumerate() {
            depths.push(if i == 0 { 0 } else { depths[area.parent] + 1 });
        }
        let levels: Vec<usize> = depths.chunk_by(|a, b| a == b).map(|level| level.len()).collect();
        // The dispatches in their order, each after the one before: the shader, the first area, how
        // many workgroups each superblock has, and which timestamp comes before it
        let mut steps = Vec::new();
        let by_level = |steps: &mut Vec<_>, shader, groups, part| {
            let mut first = 0;
            for len in &levels {
                steps.push((shader, first, len * groups, part));
                first += len;
            }
        };
        if references == 0 {
            steps.push((4, 0, areas.len() * INTRA_MODES, 4));
        } else {
            by_level(&mut steps, 0, references, 0);
        }
        if references > 0 && !input.only_vectors {
            steps.push((1, 0, areas.len(), 1));
            by_level(&mut steps, 2, 2, 2);
            steps.push((3, 0, areas.len() * KINDS, 3));
            steps.push((5, 0, areas.len() * MOTION_INTRA_MODES, 4));
        }
        // Rows of these, so that no submission has too many workgroups
        let mut parts = vec![Vec::new()];
        let mut submitted = 0;
        for (shader, first, groups, part) in steps {
            let mut row = 0;
            while row < superblocks {
                if submitted + groups > SUBMITTED_GROUPS && submitted > 0 {
                    parts.push(Vec::new());
                    submitted = 0;
                }
                let most = ((SUBMITTED_GROUPS - submitted.min(SUBMITTED_GROUPS)) / groups).max(1);
                let rows = row..superblocks.min(row + most);
                submitted += groups * rows.len();
                row = rows.end;
                if let Some(last) = parts.last_mut() {
                    last.push((shader, first, groups, part, rows));
                }
            }
        }

        let prepared = began.elapsed();
        self.submission.reset()?;
        // Parts follow each other on the same queue.
        let queue = context.choose_queue([]);
        let count_parts = parts.len();
        let mut next_time = 0;
        for (i, part) in parts.into_iter().enumerate() {
            self.submission.submit(queue, [], |commands: Commands| {
                let mut time_until = |end| {
                    (next_time..end).for_each(|index| context.write_timestamp(commands, index));
                    next_time = next_time.max(end);
                };
                if i == 0 {
                    samples.to_device(&context, commands);
                    layouts.to_device(&context, commands);
                    area_buffer.to_device(&context, commands);
                    start_buffer.to_device(&context, commands);
                    numbers.to_device(&context, commands);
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
                for (shader, first, groups, part, rows) in part {
                    if rows.start == 0 {
                        time_until(part + 1);
                    }
                    program.bind(commands, shader);
                    program.push(commands, 0, &[first as i32]);
                    program.dispatch_rows(commands, groups, rows.clone());
                    if rows.end == superblocks {
                        barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                    }
                }
                if i + 1 < count_parts {
                    return;
                }
                time_until(6);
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
                time_until(7);
            })?;
        }
        self.submission.wait()?;
        let began = Instant::now();
        // Without references, only the intra modes have results.
        let results = if references == 0 || input.only_vectors { 0 } else { count };
        let mut output = PlanOutput {
            found: found.host.slice(count * references)?.to_vec(),
            pairs: pairs.host.slice(results)?.to_vec(),
            costs: costs.host.slice(results)?.to_vec(),
            intra_costs: modes.host.slice(if input.only_vectors { 0 } else { count })?.to_vec(),
            warps: warps.host.slice(results)?.to_vec(),
            times: self.submission.timestamp_deltas()?,
            host_times: [prepared, Duration::ZERO],
        };
        output.host_times[1] = began.elapsed();
        Ok(output)
    }
}
