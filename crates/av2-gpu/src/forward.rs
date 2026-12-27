//! The forward transform and quantization stage of the encoder: residual samples in,
//! quantized levels out. The counterpart of [`crate::transform`], for encoding.
use crate::{
    context::{barrier, Commands, Submission, ANY_ACCESS, HOST_READ},
    program::{shader, Program},
    transform::kernel_table,
    Buffer, Context, Error, MemoryUse, Result,
};
use std::sync::Arc;

/// Mirrors `FwdBlock` in shaders/forward_transform.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardBlock {
    /// First sample of the plane in the sample buffer.
    pub base: u32,
    /// Block origin, in samples.
    pub bx: u32,
    pub by: u32,
    /// Row distance of the plane, in samples.
    pub stride: u32,
    /// First level of the block in the level buffer.
    pub dst: u32,
    /// The prediction of every sample of the block.
    pub pred: i32,
    /// The quantizer.
    pub q: i32,
    /// The dequantization shift.
    pub shift: u32,
    /// The level limit.
    pub cap: i32,
    pub flags: u32,
}

/// Set in [`ForwardBlock::flags`]: average each 2x2 group of samples, for the 32x32
/// coefficients that a 64x64 transform codes.
pub const AVERAGE_2X2: u32 = 1;

/// The coded size of one block: 32x32 coefficients.
pub const CODED: usize = 32 * 32;

/// The shift of the forward DCT passes for a 32x32 transform: the row and column shifts
/// of `TxSize::TX_32X32` (6 and 13), minus 11 (see the encoder's forward_dct).
pub const DCT_SHIFT: u32 = 6 + 13 - 11;

/// The forward transform and quantization pass of the encoder.
pub struct ForwardPass {
    context: Arc<Context>,
    kernels: Buffer<i32>,
    program: Program,
    // Kept between runs, because allocating is slow.
    samples: Option<Buffer<u16>>,
    blocks: Option<Buffer<ForwardBlock>>,
    /// The shader writes here; the buffer is host-coherent, so the host reads it directly.
    levels: Option<Buffer<i32>>,
    /// Kept between runs, because creating a command pool per dispatch is slow.
    submission: Submission,
}

impl ForwardPass {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        let limits = &context.limits;
        if limits.max_compute_work_group_invocations < 256
            || limits.max_compute_work_group_size[0] < 256
            || limits.max_compute_shared_memory_size < 2 * CODED as u32 * 4
        {
            return Err(Error::Limit("compute workgroup"));
        }
        Ok(Self {
            kernels: Buffer::from_slice(context, &kernel_table())?,
            program: Program::new(context, 4, 12, &[(shader!("forward_transform"), &[5])])?,
            context: context.clone(),
            samples: None,
            blocks: None,
            levels: None,
            submission: Submission::new(context)?,
        })
    }

    /// Uploads the samples that later [`ForwardPass::run_blocks`] calls index into with
    /// the `base` and `stride` of their blocks. Call once per frame.
    pub fn set_samples(&mut self, samples: &[u16]) -> Result<()> {
        let context = self.context.clone();
        let buffer =
            Buffer::reserve(&mut self.samples, &context, samples.len(), MemoryUse::Upload)?;
        buffer.write(0, samples);
        Ok(())
    }

    /// Computes the quantized levels of `blocks` into `levels`, which must have room for
    /// [`CODED`] values per block. The samples come from the last [`ForwardPass::set_samples`].
    pub fn run_blocks(&mut self, blocks: &[ForwardBlock], levels: &mut [i32]) -> Result<()> {
        assert_eq!(levels.len(), blocks.len() * CODED);
        if blocks.is_empty() {
            return Ok(());
        }
        let context = self.context.clone();
        let Some(sample_buf) = &self.samples else {
            return Err(Error::Limit("no samples uploaded"));
        };
        let block_buf =
            Buffer::reserve(&mut self.blocks, &context, blocks.len(), MemoryUse::Upload)?;
        block_buf.write(0, blocks);
        let level_buf =
            Buffer::reserve(&mut self.levels, &context, levels.len(), MemoryUse::Upload)?;
        self.program.set_buffers(&[sample_buf.raw, block_buf.raw, self.kernels.raw, level_buf.raw]);

        let count = blocks.len();
        self.submission.reset()?;
        self.submission.submit(0, [], |commands: Commands| {
            self.program.bind(commands, 0);
            self.program.push(commands, 0, &[0, count as i32, DCT_SHIFT as i32]);
            self.program.dispatch(commands, (count, 1));
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        self.submission.wait()?;
        // The buffer is host-coherent and the submission has completed.
        level_buf.read(0, levels)?;
        Ok(())
    }

    /// [`ForwardPass::set_samples`] and [`ForwardPass::run_blocks`] in one call.
    pub fn run(
        &mut self,
        samples: &[u16],
        blocks: &[ForwardBlock],
        levels: &mut [i32],
    ) -> Result<()> {
        self.set_samples(samples)?;
        self.run_blocks(blocks, levels)
    }
}
