//! Integer-pel motion estimation of the encoder, on the GPU: for each 64x64 luma
//! block, the motion vector with the smallest SAD against the reference plane.
use crate::{
    context::{barrier, Commands, Submission, ANY_ACCESS, HOST_READ},
    program::{shader, Program},
    Buffer, Context, Error, MemoryUse, Result,
};
use std::sync::Arc;

/// The search radius in samples.
pub const RADIUS: u32 = 16;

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

/// The result of one block: MV in samples (row, col) and the SAD.
pub type MeResult = (i32, i32, i32);

/// The motion estimation pass.
pub struct MotionPass {
    context: Arc<Context>,
    program: Program,
    planes: Option<Buffer<u16>>,
    blocks: Option<Buffer<MeBlock>>,
    /// The shader writes here; the buffer is host-coherent, so the host reads it directly.
    out: Option<Buffer<i32>>,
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
            program: Program::new(context, 3, 8, &[(shader!("me"), &[RADIUS, 64])])?,
            context: context.clone(),
            planes: None,
            blocks: None,
            out: None,
            submission: Submission::new(context)?,
        })
    }

    /// `planes` holds the current and reference planes packed as u16, two samples per
    /// word. `blocks` carry their origins and plane offsets. Results land in `out`
    /// (three values per block).
    pub fn run(&mut self, planes: &[u16], blocks: &[MeBlock], out: &mut [i32]) -> Result<()> {
        assert_eq!(out.len(), blocks.len() * 3);
        if blocks.is_empty() {
            return Ok(());
        }
        let context = self.context.clone();
        let plane_buf =
            Buffer::reserve(&mut self.planes, &context, planes.len(), MemoryUse::Upload)?;
        plane_buf.write(0, planes);
        let block_buf =
            Buffer::reserve(&mut self.blocks, &context, blocks.len(), MemoryUse::Upload)?;
        block_buf.write(0, blocks);
        let out_buf = Buffer::reserve(&mut self.out, &context, out.len(), MemoryUse::Upload)?;
        self.program.set_buffers(&[plane_buf.raw, block_buf.raw, out_buf.raw]);

        let count = blocks.len();
        self.submission.reset()?;
        self.submission.submit(0, [], |commands: Commands| {
            self.program.bind(commands, 0);
            self.program.push(commands, 0, &[0, count as i32]);
            self.program.dispatch(commands, (count, 1));
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        self.submission.wait()?;
        out_buf.read(0, out)?;
        Ok(())
    }
}
