//! The pass of the encoder that tries intra blocks one after the other, each with the decoded
//! samples around it. Squares can be divided in several ways at the same time, and the best one is
//! kept.
use crate::{
    Buffer, Context, MemoryUse, PlanNumbers, PlaneLayout, Result,
    context::{ANY_ACCESS, Commands, HOST_READ, SHADER_ACCESS, SHADER_WRITE, Submission, barrier},
    predict::table_data,
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::{ops::Range, sync::Arc};

/// How many modes are tried, as in shaders/trial.comp
const LUMA_MODES: usize = 61;
const CHROMA_MODES: usize = 10;

/// About how many blocks are tried in one submission
const SUBMITTED_BLOCKS: usize = 10_000;

/// Samples and cells of 8x8 samples in a place
const PLACE_SAMPLES: usize = 64 * 64 * 3 / 2;
const PLACE_CELLS: usize = 64;

/// For samples that belong to the picture itself
pub const NO_PLACE: u32 = u32::MAX;

/// Mirrors `Trial` in shaders/trial.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TrialBlock {
    /// Of the luma block: x | y << 16
    pub position: u32,
    /// The logarithms of width | height << 8
    pub size: u32,
    /// Decoded samples above right | below left << 16, for luma and for chroma
    pub beyond: [u32; 2],
    /// Where the samples of the squares of 16, 32 and 64 around the block are, or [`NO_PLACE`]
    pub places: [u32; 3],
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
    pub steps: &'a [TrialStep],
    /// How many places there are
    pub places: usize,
}

pub struct TrialOutput {
    /// The four best luma modes of each block, as IntraJointMode, and the four best chroma
    /// candidates: DC, smooth, Paeth, vertical, horizontal, the luma mode, or from luma: derived, or
    /// filtered in three directions. The best is in the lowest byte. Those that seem much worse are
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
    source: Option<Buffer<u16>>,
    decoded: Option<Buffer<u16>>,
    host_decoded: Option<Buffer<u16>>,
    scratch: Option<Buffer<u16>>,
    cells: Option<Buffer<u32>>,
    blocks: Option<Buffer<TrialBlock>>,
    chosen: Option<Buffer<[u32; 2]>>,
    costs: Option<Buffer<f32>>,
    totals: Option<Buffer<f32>>,
    host_totals: Option<Buffer<f32>>,
    nodes: Option<Buffer<TrialNode>>,
    ways: Option<Buffer<TrialWay>>,
    items: Option<Buffer<u32>>,
    best_ways: Option<Buffer<u32>>,
    tables: Option<Buffer<i32>>,
    numbers: Option<Buffer<PlanNumbers>>,
}

pub struct TrialPass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

fn upload<'a, T: Copy>(
    slot: &'a mut Option<Buffer<T>>,
    context: &Arc<Context>,
    data: &[T],
) -> Result<&'a Buffer<T>> {
    let buffer = Buffer::reserve(slot, context, data.len(), MemoryUse::Upload)?;
    buffer.write(0, data);
    Ok(buffer)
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
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            let stages = [0, 1, 2, 3, 4].map(|stage| [stage, depth]);
            let shaders = stages.each_ref().map(|stage| (shader!("trial"), &stage[..]));
            self.program = Some((depth, Program::new(&context, 14, 17 * 4, &shaders)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let layouts = PlaneLayout::of(input.source);
        let samples = layouts.iter().map(|layout| layout.len).sum();
        let (width, height) = (input.source[0].width, input.source[0].height);
        let cell_columns = width / 8;
        let place_cells = cell_columns * (height / 8);
        let most = input.steps.iter().map(|step| step.blocks.len()).max().unwrap_or(0);

        let buffers = &mut self.buffers;
        let source = Buffer::reserve(&mut buffers.source, &context, samples, MemoryUse::Upload)?;
        for (layout, plane) in layouts.iter().zip(input.source) {
            assert_eq!(plane.data.len(), layout.len);
            source.write(layout.offset, &plane.data);
        }
        let (device, back) = (MemoryUse::Device, MemoryUse::Readback);
        let decoded = Buffer::reserve(&mut buffers.decoded, &context, samples, device)?;
        let host_decoded = Buffer::reserve(&mut buffers.host_decoded, &context, samples, back)?;
        let scratch = input.places * PLACE_SAMPLES;
        let scratch = Buffer::reserve(&mut buffers.scratch, &context, scratch, device)?;
        let cells = place_cells + input.places * PLACE_CELLS;
        let cells = Buffer::reserve(&mut buffers.cells, &context, cells, device)?;
        let blocks = upload(&mut buffers.blocks, &context, input.blocks)?;
        let count = input.blocks.len();
        let chosen = Buffer::reserve(&mut buffers.chosen, &context, count, back)?;
        let costs = most * (LUMA_MODES + CHROMA_MODES);
        let costs = Buffer::reserve(&mut buffers.costs, &context, costs, device)?;
        let total_count = count + input.nodes.len();
        let totals = Buffer::reserve(&mut buffers.totals, &context, total_count, device)?;
        let host_totals = Buffer::reserve(&mut buffers.host_totals, &context, total_count, back)?;
        let nodes = upload(&mut buffers.nodes, &context, input.nodes)?;
        let ways = upload(&mut buffers.ways, &context, input.ways)?;
        let items = upload(&mut buffers.items, &context, input.items)?;
        let best_ways = Buffer::reserve(&mut buffers.best_ways, &context, input.nodes.len(), back)?;
        let tables = upload(&mut buffers.tables, &context, &table_data())?;
        let numbers = upload(&mut buffers.numbers, &context, &[*input.numbers])?;
        program.set_buffers(&[
            source.raw,
            decoded.raw,
            scratch.raw,
            cells.raw,
            blocks.raw,
            chosen.raw,
            costs.raw,
            totals.raw,
            nodes.raw,
            ways.raw,
            items.raw,
            best_ways.raw,
            tables.raw,
            numbers.raw,
        ]);

        let mut push = vec![0, count as i32, cell_columns as i32, place_cells as i32, 0];
        push.extend(layouts.iter().flat_map(PlaneLayout::words));
        // Devices stop programs that seem to hang, so there are several submissions.
        let mut parts = vec![0];
        let mut blocks = 0;
        for (i, step) in input.steps.iter().enumerate() {
            if blocks > SUBMITTED_BLOCKS {
                parts.push(i);
                blocks = 0;
            }
            blocks += step.blocks.len();
        }
        parts.push(input.steps.len());
        self.submission.reset()?;
        let mut before = 0..0;
        let last = parts.len() - 2;
        // Parts follow each other on the same queue.
        let queue = context.choose_queue([]);
        for (i, part) in parts.windows(2).enumerate() {
            self.submission.submit(queue, [], |commands: Commands| {
                if i == 0 {
                    context.write_timestamp(commands, 0);
                }
                let wait = || barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
                program.push(commands, 0, &push);
                let chroma_costs = (most * LUMA_MODES) as i32;
                for step in &input.steps[part[0]..part[1]] {
                    let luma = step.blocks.clone();
                    let run = |shaders: [usize; 2], compares: bool| {
                        let parts = [
                            (luma.clone(), 0, LUMA_MODES, shaders[0]),
                            (before.clone(), chroma_costs, CHROMA_MODES, shaders[1]),
                        ];
                        for (blocks, costs, modes, shader) in parts {
                            if blocks.is_empty() {
                                continue;
                            }
                            let len = blocks.len();
                            program.bind(commands, shader);
                            program.push(commands, 4, &[costs]);
                            program.push(commands, 0, &[blocks.start as i32]);
                            program
                                .dispatch(commands, if compares { (modes, len) } else { (len, 1) });
                        }
                        wait();
                    };
                    if !(luma.is_empty() && before.is_empty()) {
                        run([COMPARE_LUMA, COMPARE_CHROMA], true);
                        run([DECODE_LUMA, DECODE_CHROMA], false);
                    }
                    if !step.nodes.is_empty() {
                        program.bind(commands, CHOOSE);
                        program.push(commands, 0, &[step.nodes.start as i32]);
                        program.dispatch(commands, (step.nodes.len(), 1));
                        wait();
                    }
                    before = luma;
                }
                if part[1] == input.steps.len() {
                    let size = samples as u64 * 2;
                    context.copy_buffer(commands, decoded.raw, host_decoded.raw, size);
                    let size = total_count as u64 * 4;
                    context.copy_buffer(commands, totals.raw, host_totals.raw, size);
                    barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
                }
                if i == last {
                    context.write_timestamp(commands, 1);
                }
            })?;
        }
        self.submission.wait()?;
        if let Some([time]) = self.submission.timestamp_deltas()? {
            crate::stages::add("3k device: trials", time);
        }
        let samples = host_decoded.slice(samples)?;
        let planes = std::array::from_fn(|i| {
            let mut plane = input.source[i].clone();
            plane.data.copy_from_slice(&samples[layouts[i].offset..][..layouts[i].len]);
            plane
        });
        Ok(TrialOutput {
            chosen: chosen.slice(count)?.to_vec(),
            ways: best_ways.slice(input.nodes.len())?.to_vec(),
            totals: host_totals.slice(total_count)?.to_vec(),
            decoded: planes,
        })
    }
}
