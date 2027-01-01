//! The pass of the encoder that compares intra modes of blocks. Instead of the decoded samples around
//! a block, it takes those of a picture that is about the same, so that no block waits for another.
use crate::{
    Buffer, Context, MemoryUse, PlanNumbers, PlaneLayout, Result,
    context::{
        Commands, Readback, Results, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier,
    },
    predict::table_data,
    program::{Program, shader},
};
use av2_dsp::plane::Plane;
use std::sync::Arc;

/// How many luma modes are tried, as in shaders/modes.comp
const MODES: usize = 61;

/// How many blocks are tried in one submission. Systems reset devices that need seconds for one.
const SUBMITTED_BLOCKS: usize = 4096;

/// Workgroups in a row, as in shaders/modes.comp
const COLUMNS: usize = 1024;

/// For blocks that can only have intra modes
pub const NO_MOTION: f32 = 1e30;

/// Intra modes that cost more than this times the best motion are not worth it, as in
/// shaders/modes.comp.
pub const NEAR_MOTION: f32 = 1.15;

/// Mirrors `Tried` in shaders/modes.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ModeBlock {
    /// Of the luma block: x | y << 16
    pub position: u32,
    /// The logarithms of width | height << 8 | the mode for [`ModePass::decode`], as IntraJointMode,
    /// << 16
    pub size: u32,
    /// Decoded samples above right | below left << 16, for luma and for chroma
    pub beyond: [u32; 2],
    /// What the best motion costs, or [`NO_MOTION`]
    pub motion: f32,
    /// About what the chroma of an intra block costs, to compare luma with motion
    pub chroma_cost: f32,
}

impl ModeBlock {
    /// Which number of lanes it takes: 8, 16 or 64, one for each 4x4 samples if there are fewer
    fn class(&self) -> usize {
        let log2_units = (self.size & 255) + (self.size >> 8 & 255) - 4;
        log2_units.saturating_sub(3).min(2) as usize
    }
}

/// What the device found for a block. Mirrors `Chosen` in shaders/modes.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ModeChoice {
    /// The four best luma modes, as IntraJointMode. The best is in the lowest byte. Those that seem
    /// much worse are replaced with the best.
    pub luma: u32,
    /// 1 if chroma from luma is better than the mode of luma
    pub chroma: u32,
    /// Of luma and of chroma. The latter is [`ModeBlock::chroma_cost`] if motion is much better.
    pub costs: [f32; 2],
}

pub struct ModeInput<'a> {
    pub source: &'a [Plane; 3],
    /// About the decoded picture
    pub around: &'a [Plane; 3],
    pub bit_depth: u32,
    pub numbers: &'a PlanNumbers,
    pub blocks: &'a [ModeBlock],
}

#[derive(Default)]
struct Buffers {
    source: Staged<u16>,
    around: Staged<u16>,
    decoded: Readback<u16>,
    blocks: Staged<ModeBlock>,
    chosen: Readback<ModeChoice>,
    costs: Option<Buffer<[f32; MODES]>>,
    tables: Staged<i32>,
    numbers: Staged<PlanNumbers>,
}

/// The best modes of each block, and decoded samples
type Found = (Results<ModeChoice>, Results<u16>);

pub struct ModePass {
    context: Arc<Context>,
    /// With the bit depth that it is for
    program: Option<(u32, Program)>,
    buffers: Buffers,
    submission: Submission,
}

impl ModePass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            context: context.clone(),
            program: None,
            buffers: Buffers::default(),
            submission: Submission::new(context)?,
        })
    }

    /// Finds the best modes of each block.
    pub fn run(&mut self, input: &ModeInput) -> Result<Vec<ModeChoice>> {
        let mut order: Vec<usize> = (0..input.blocks.len()).collect();
        order.sort_by_key(|&i| input.blocks[i].class());
        let sorted: Vec<ModeBlock> = order.iter().map(|&i| input.blocks[i]).collect();
        if order.is_empty() {
            return Ok(Vec::new());
        }
        let (found, _) = self.submit(&ModeInput { blocks: &sorted, ..*input }, false)?;
        let mut result = vec![ModeChoice::default(); order.len()];
        for (i, choice) in order.into_iter().zip(&*found) {
            result[i] = *choice;
        }
        Ok(result)
    }

    /// Decodes blocks that cover the whole picture, each with its mode, next to the picture around
    /// them.
    pub fn decode(&mut self, input: &ModeInput) -> Result<[Plane; 3]> {
        let (_, samples) = self.submit(input, true)?;
        let layouts = PlaneLayout::of(input.source);
        Ok(std::array::from_fn(|i| {
            let mut plane = input.source[i].clone();
            plane.data.copy_from_slice(&samples[layouts[i].offset..][..layouts[i].len]);
            plane
        }))
    }

    fn submit(&mut self, input: &ModeInput, decodes: bool) -> Result<Found> {
        // After COMPARE for each number of lanes
        const CHOOSE: usize = 3;
        const DECODE: usize = 4;
        let context = self.context.clone();
        let depth = input.bit_depth;
        if self.program.as_ref().is_none_or(|program| program.0 != depth) {
            let stages = [(0, 8), (0, 16), (0, 64), (1, 64), (2, 64)];
            let stages = stages.map(|(stage, lanes)| [stage, depth, lanes]);
            let shaders = stages.each_ref().map(|stage| (shader!("modes").narrow(), &stage[..]));
            self.program = Some((depth, Program::new(&context, 8, 14 * 4, &shaders)?));
        }
        let program = &self.program.as_ref().expect("just made").1;

        let layouts = PlaneLayout::of(input.source);
        let samples = layouts.iter().map(|layout| layout.len).sum();
        let count = input.blocks.len();
        let buffers = &mut self.buffers;
        let source = buffers.source.reserve(&context, samples, MemoryUse::Upload)?;
        let has_around = !std::ptr::eq(input.source, input.around);
        let samples_around = if has_around { samples } else { 1 };
        let around = buffers.around.reserve(&context, samples_around, MemoryUse::Upload)?;
        for (i, layout) in layouts.iter().enumerate() {
            source.host.write(layout.offset, &input.source[i].data);
            if has_around {
                around.host.write(layout.offset, &input.around[i].data);
            }
        }
        // Each needs at least something to bind.
        let (results, decoded_samples) = if decodes { (1, samples) } else { (count, 2) };
        let mut decoded = buffers.decoded.reserve(&context, decoded_samples)?;
        let mut chosen = buffers.chosen.reserve(&context, results)?;
        let blocks = buffers.blocks.upload(&context, input.blocks)?;
        let costs = Buffer::reserve(&mut buffers.costs, &context, count, MemoryUse::Device)?;
        let tables = buffers.tables.upload(&context, &table_data())?;
        let numbers = buffers.numbers.upload(&context, &[*input.numbers])?;
        program.set_buffers(&[
            source.device,
            if has_around { around.device } else { source.device },
            decoded.device,
            blocks.device,
            chosen.device,
            costs.raw,
            tables.device,
            numbers.device,
        ]);

        let mut push = vec![0, 0];
        push.extend(layouts.iter().flat_map(PlaneLayout::words));
        self.submission.reset()?;
        // Submissions follow each other on the same queue.
        let queue = context.choose_queue([]);
        let wait = |commands| barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
        let starts = (0..count.max(1)).step_by(SUBMITTED_BLOCKS);
        for first in starts {
            let end = count.min(first + SUBMITTED_BLOCKS);
            self.submission.submit(queue, [], |commands: Commands| {
                if first == 0 {
                    context.write_timestamp(commands, 0);
                    source.to_device(&context, commands);
                    around.to_device(&context, commands);
                    blocks.to_device(&context, commands);
                    tables.to_device(&context, commands);
                    numbers.to_device(&context, commands);
                }
                program.push(commands, 0, &push);
                let run = |shader: usize, first: usize, end: usize, items: usize| {
                    if first < end {
                        program.bind(commands, shader);
                        program.push(commands, 0, &[first, end - first].map(|v| v as i32));
                        let groups = items.div_ceil(COLUMNS);
                        program.dispatch(commands, (items.min(COLUMNS), groups));
                    }
                };
                if decodes {
                    run(DECODE, first, end, end - first);
                } else {
                    let mut from = first;
                    for (class, slots) in [8, 4, 1].into_iter().enumerate() {
                        let blocks = input.blocks[from..end].iter();
                        let len = blocks.take_while(|block| block.class() == class).count();
                        run(class, from, from + len, (len * MODES).div_ceil(slots));
                        from += len;
                    }
                    wait(commands);
                    run(CHOOSE, first, end, end - first);
                }
                wait(commands);
                if end == count {
                    if decodes {
                        decoded.to_host(&context, commands);
                    } else {
                        chosen.to_host(&context, commands);
                    }
                    context.write_timestamp(commands, 1);
                }
            })?;
        }
        self.submission.wait()?;
        if let Some([time]) = self.submission.timestamp_deltas()? {
            let name = if decodes { "3m device: decode" } else { "3m device: modes" };
            crate::stages::add(name, time);
        }
        chosen.finish(if decodes { 0 } else { results })?;
        decoded.finish(if decodes { samples } else { 0 })?;
        Ok((chosen, decoded))
    }
}
