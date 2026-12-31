//! Integer-pel motion estimation of the encoder, on the GPU: for each 64x64 luma
//! block, the motion vector with the smallest SAD against the reference plane, and the same for
//! each 16x16 block of smaller pictures.
use crate::{
    Context, Error, MemoryUse, Result,
    context::{Commands, Staged, Submission},
    program::{Program, shader},
};
use std::sync::Arc;

/// The search radius in samples.
pub const RADIUS: u32 = 16;

/// The same for small pictures, where all vectors are tried
pub const SMALL_RADIUS: u32 = 16;

/// Mirrors `MeBlock` in shaders/me.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MeBlock {
    pub cur_base: u32,
    pub ref_base: u32,
    pub bx: u32,
    pub by: u32,
    pub cur_stride: u32,
    pub ref_stride: u32,
    pub dst: u32,
}

/// The motion estimation pass.
pub struct MotionPass {
    context: Arc<Context>,
    program: Program,
    planes: Staged<u16>,
    blocks: Staged<MeBlock>,
    out: Staged<i32>,
    submission: Submission,
}

impl MotionPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 256
            || limits.max_compute_work_group_size[0] < 256
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            program: Program::new(
                context,
                3,
                8,
                &[(shader!("me"), &[RADIUS, 64, 2, 0]), (shader!("me"), &[SMALL_RADIUS, 16, 1, 1])],
            )?,
            context: context.clone(),
            planes: Staged::default(),
            blocks: Staged::default(),
            out: Staged::default(),
            submission: Submission::new(context)?,
        })
    }

    /// `planes` are the current and reference planes, which come one after another for `blocks`.
    /// `blocks` carry their origins and plane offsets. Those from `small` on are blocks of
    /// small pictures. Results land in `out` (three values per block).
    pub fn run(
        &mut self,
        planes: &[&[u16]],
        blocks: &[MeBlock],
        small: usize,
        out: &mut [i32],
    ) -> Result<()> {
        assert_eq!(out.len(), blocks.len() * 3);
        if blocks.is_empty() {
            return Ok(());
        }
        let context = self.context.clone();
        let count = planes.iter().map(|plane| plane.len()).sum();
        let samples = self.planes.reserve(&context, count, MemoryUse::Upload)?;
        let mut start = 0;
        for plane in planes {
            samples.host.write(start, plane);
            start += plane.len();
        }
        let inputs = self.blocks.upload(&context, blocks)?;
        let vectors = self.out.reserve(&context, out.len(), MemoryUse::Readback)?;
        self.program.set_buffers(&[samples.device, inputs.device, vectors.device]);

        let count = blocks.len();
        self.submission.reset()?;
        // Others use the first queue for much longer.
        let queue = context.choose_queue([]);
        self.submission.submit(queue, [], |commands: Commands| {
            context.write_timestamp(commands, 0);
            samples.to_device(&context, commands);
            inputs.to_device(&context, commands);
            for (shader, blocks) in [0..small, small..count].into_iter().enumerate() {
                self.program.bind(commands, shader);
                self.program.dispatch_range(commands, blocks);
            }
            vectors.to_host(&context, commands);
            context.write_timestamp(commands, 1);
        })?;
        self.submission.wait()?;
        if let Some([time]) = self.submission.timestamp_deltas()? {
            crate::stages::add("1b device: search", time);
        }
        out.copy_from_slice(vectors.host.slice(out.len())?);
        Ok(())
    }
}
