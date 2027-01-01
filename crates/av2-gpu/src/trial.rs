//! The pass of the encoder that tries intra blocks one after the other, each with the decoded
//! samples around it. Squares can be divided in several ways at the same time, and the best one is
//! kept.
use crate::{
    Buffer, Context, MemoryUse, PlanNumbers, PlaneLayout, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier, clear},
    predict::table_data,
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::{ops::Range, sync::Arc};

/// How many modes are tried, as in shaders/trial.comp
const LUMA_MODES: usize = 61;
const CHROMA_MODES: usize = 2;

/// About how many blocks are tried in one submission
const SUBMITTED_BLOCKS: usize = 3_000;

/// Workgroups in a row for the pairs of blocks and modes, as in shaders/trial.comp
const PAIR_COLUMNS: usize = 1024;

/// Samples and cells of 8x8 samples in a place for a square of 16 samples
const PLACE_SAMPLES: usize = 16 * 16 * 3 / 2;
const PLACE_CELLS: usize = 4;

/// For samples that belong to the picture itself
pub const NO_PLACE: u32 = u32::MAX;

/// Mirrors `Trial` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialBlock {
    /// Of the luma block: x | y << 16
    pub position: u32,
    /// The logarithms of width | height << 8 | a bit for each chroma candidate that is tried << 16 |
    /// whether x and y of the square of 16 samples are 8 more than a multiple of 16, a bit each, << 18
    pub size: u32,
    /// Decoded samples above right | below left << 16, for luma and for chroma
    pub beyond: [u32; 2],
    /// Where the samples of the squares of 16, 32 and 64 around the block are, or [`NO_PLACE`]. Places
    /// are numbers of squares of 16 samples.
    pub places: [u32; 3],
    /// The luma modes that are tried: a bit for each IntraJointMode
    pub modes: [u32; 2],
}

/// A square that can be divided in several ways. Mirrors `Node` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialNode {
    pub position: u32,
    pub log2_size: u32,
    /// Where the best way goes
    pub places: [u32; 3],
    pub first_way: u32,
    pub way_count: u32,
}

/// Mirrors `Way` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialWay {
    pub place: u32,
    pub first_item: u32,
    pub item_count: u32,
    pub bits: f32,
}

/// What happens at the same time: blocks that do not need each other, then nodes whose blocks were
/// complete one step before.
#[derive(Clone, Debug)]
pub struct TrialStep {
    pub blocks: Range<usize>,
    /// The luma modes and the chroma candidates that are tried for these, in [`TrialInput::pairs`]
    /// Those of luma come first: blocks of up to 8 units of 4x4 samples, of up to 16, and others.
    pub pairs: [Range<usize>; 4],
    pub nodes: Range<usize>,
}

pub struct TrialInput<'a> {
    pub source: &'a [Plane; 3],
    pub bit_depth: u32,
    pub numbers: &'a PlanNumbers,
    pub blocks: &'a [TrialBlock],
    pub nodes: &'a [TrialNode],
    pub ways: &'a [TrialWay],
    /// Of all ways: indices of blocks, or of nodes after all blocks
    pub items: &'a [u32],
    /// What is tried: number of the block in its step << 8 | IntraJointMode or chroma candidate
    pub pairs: &'a [u32],
    pub steps: &'a [TrialStep],
    /// How many places there are for squares of 16 samples
    pub places: usize,
}

pub struct TrialOutput {
    /// The four best luma modes of each block, as IntraJointMode, and the four best chroma
    /// candidates: the luma mode, or 1 for from luma. The best is in the lowest byte. Those that seem much worse are
    /// replaced with the best.
    pub chosen: Vec<[u32; 2]>,
    /// The best way of each node
    pub ways: Vec<u32>,
    /// The estimated cost of each block, and of each node with the best way
    pub totals: Vec<f32>,
    /// About the decoded samples
    pub decoded: [Plane; 3],
}

#[derive(Default)]
struct Buffers {
    source: Staged<u16>,
    decoded: Staged<u16>,
    scratch: Option<Buffer<u16>>,
    cells: Option<Buffer<u32>>,
    blocks: Staged<TrialBlock>,
    chosen: Staged<[u32; 2]>,
    costs: Option<Buffer<f32>>,
    totals: Staged<f32>,
    nodes: Staged<TrialNode>,
    ways: Staged<TrialWay>,
    items: Staged<u32>,
    pairs: Staged<u32>,
    best_ways: Staged<u32>,
    tables: Staged<i32>,
    numbers: Staged<PlanNumbers>,
}

pub struct TrialPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl TrialPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            program: None,
            buffers: Buffers::default(),
            submission: Submission::new(context)?,
        })
    }

    pub fn run(&mut self, input: &TrialInput) -> Result<TrialOutput> {
        const COMPARE_LUMA: usize = 0;
        const COMPARE_CHROMA: usize = 1;
        const DECODE_LUMA: usize = 2;
        const DECODE_CHROMA: usize = 3;
        const CHOOSE: usize = 4;
        /// COMPARE_LUMA for small blocks, which share workgroups
        const COMPARE_SMALL: usize = 5;
        const COMPARE_MIDDLE: usize = 6;
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            let stages = [(0, 64), (1, 64), (2, 64), (3, 64), (4, 64), (0, 8), (0, 16)];
            let stages = stages.map(|(stage, lanes)| [stage, depth, lanes]);
            let shaders = stages.each_ref().map(|stage| (shader!("trial").narrow(), &stage[..]));
            self.program = Some((depth, Program::new(&context, 15, 19 * 4, &shaders)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let layouts = PlaneLayout::of(input.source);
        let samples = layouts.iter().map(|layout| layout.len).sum();
        let (width, height) = (input.source[0].width, input.source[0].height);
        let cell_columns = width / 8;
        let place_cells = cell_columns * (height / 8);
        let most = input.steps.iter().map(|step| step.blocks.len()).max().unwrap_or(0);

        let buffers = &mut self.buffers;
        let source = buffers.source.reserve(&context, samples, MemoryUse::Upload)?;
        for (layout, plane) in layouts.iter().zip(input.source) {
            assert_eq!(plane.data.len(), layout.len);
            source.host.write(layout.offset, &plane.data);
        }
        let (device, back) = (MemoryUse::Device, MemoryUse::Readback);
        let decoded = buffers.decoded.reserve(&context, samples, back)?;
        let scratch = input.places * PLACE_SAMPLES;
        let scratch = Buffer::reserve(&mut buffers.scratch, &context, scratch, device)?;
        let cells = place_cells + input.places * PLACE_CELLS;
        let cells = Buffer::reserve(&mut buffers.cells, &context, cells, device)?;
        let blocks = buffers.blocks.upload(&context, input.blocks)?;
        let count = input.blocks.len();
        let chosen = buffers.chosen.reserve(&context, count, back)?;
        let costs = most * (LUMA_MODES + CHROMA_MODES);
        let costs = Buffer::reserve(&mut buffers.costs, &context, costs, device)?;
        let total_count = count + input.nodes.len();
        let totals = buffers.totals.reserve(&context, total_count, back)?;
        let nodes = buffers.nodes.upload(&context, input.nodes)?;
        let ways = buffers.ways.upload(&context, input.ways)?;
        let items = buffers.items.upload(&context, input.items)?;
        let pairs = buffers.pairs.upload(&context, input.pairs)?;
        let best_ways = buffers.best_ways.reserve(&context, input.nodes.len(), back)?;
        let tables = buffers.tables.upload(&context, &table_data())?;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        program.set_buffers(&[
            source.device,
            decoded.device,
            scratch.raw,
            cells.raw,
            blocks.device,
            chosen.device,
            costs.raw,
            totals.device,
            nodes.device,
            ways.device,
            items.device,
            best_ways.device,
            tables.device,
            numbers.device,
            pairs.device,
        ]);

        let mut push = vec![0, count as i32, cell_columns as i32, place_cells as i32, 0];
        push.extend(layouts.iter().flat_map(PlaneLayout::words));
        push.extend([0, 0]);
        // Devices stop programs that seem to hang, so there are several submissions.
        let mut parts = vec![0];
        let mut submitted = 0;
        for (i, step) in input.steps.iter().enumerate() {
            if submitted > SUBMITTED_BLOCKS {
                parts.push(i);
                submitted = 0;
            }
            submitted += step.blocks.len();
        }
        parts.push(input.steps.len());
        self.submission.reset()?;
        let (mut before, mut pairs_before) = (0..0, 0..0);
        // Parts follow each other on the same queue.
        let queue = context.choose_queue([]);
        for part in parts.windows(2) {
            self.submission.submit(queue, [], |commands: Commands| {
                let wait = || barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                if part[0] == 0 {
                    context.write_timestamp(commands, 0);
                    source.to_device(&context, commands);
                    blocks.to_device(&context, commands);
                    nodes.to_device(&context, commands);
                    ways.to_device(&context, commands);
                    items.to_device(&context, commands);
                    pairs.to_device(&context, commands);
                    tables.to_device(&context, commands);
                    numbers.to_device(&context, commands);
                    // Some blocks look at parts of a place before anything is there. Without zeros,
                    // the results would depend on what the memory had before.
                    clear(&context, commands, [scratch.raw, cells.raw]);
                }
                program.push(commands, 0, &push);
                let chroma_costs = (most * LUMA_MODES) as i32;
                for step in &input.steps[part[0]..part[1]] {
                    let luma = step.blocks.clone();
                    let run = |compares: bool| {
                        let none = 0..0;
                        let parts = if compares {
                            [
                                (luma.clone(), 0, &step.pairs[0], COMPARE_SMALL, 8),
                                (luma.clone(), 0, &step.pairs[1], COMPARE_MIDDLE, 4),
                                (luma.clone(), 0, &step.pairs[2], COMPARE_LUMA, 1),
                                (before.clone(), chroma_costs, &pairs_before, COMPARE_CHROMA, 1),
                            ]
                        } else {
                            [
                                (luma.clone(), 0, &none, DECODE_LUMA, 1),
                                (before.clone(), chroma_costs, &none, DECODE_CHROMA, 1),
                                (0..0, 0, &none, DECODE_LUMA, 1),
                                (0..0, 0, &none, DECODE_LUMA, 1),
                            ]
                        };
                        for (blocks, costs, pairs, shader, slots) in parts {
                            if blocks.is_empty() || compares && pairs.is_empty() {
                                continue;
                            }
                            program.bind(commands, shader);
                            program.push(commands, 4, &[costs]);
                            program.push(commands, 0, &[blocks.start as i32]);
                            let groups = if compares {
                                let range = [pairs.start, pairs.len()].map(|v| v as i32);
                                program.push(commands, 17, &range);
                                let groups = pairs.len().div_ceil(slots);
                                (PAIR_COLUMNS.min(groups), groups.div_ceil(PAIR_COLUMNS))
                            } else {
                                (blocks.len(), 1)
                            };
                            program.dispatch(commands, groups);
                        }
                        wait();
                    };
                    if !(luma.is_empty() && before.is_empty()) {
                        run(true);
                        run(false);
                    }
                    if !step.nodes.is_empty() {
                        program.bind(commands, CHOOSE);
                        program.push(commands, 0, &[step.nodes.start as i32]);
                        program.dispatch(commands, (step.nodes.len(), 1));
                        wait();
                    }
                    (before, pairs_before) = (luma, step.pairs[3].clone());
                }
                if part[1] == input.steps.len() {
                    decoded.to_host(&context, commands);
                    totals.to_host(&context, commands);
                    chosen.to_host(&context, commands);
                    best_ways.to_host(&context, commands);
                    context.write_timestamp(commands, 1);
                }
            })?;
        }
        self.submission.wait()?;
        if let Some([time]) = self.submission.timestamp_deltas()? {
            crate::stages::add(
                if input.nodes.is_empty() {
                    "3k device: first round"
                } else {
                    "3k device: second round"
                },
                time,
            );
        }
        let samples = decoded.host.slice(samples)?;
        let planes = std::array::from_fn(|i| {
            let mut plane = input.source[i].clone();
            plane.data.copy_from_slice(&samples[layouts[i].offset..][..layouts[i].len]);
            plane
        });
        Ok(TrialOutput {
            chosen: chosen.host.slice(count)?.to_vec(),
            ways: best_ways.host.slice(input.nodes.len())?.to_vec(),
            totals: totals.host.slice(total_count)?.to_vec(),
            decoded: planes,
        })
    }
}
