//! The forward transform and quantization stage of the encoder: residual samples in,
//! quantized levels out. The counterpart of [`crate::transform`], for encoding.
use crate::{
    Buffer, Context, Error, MemoryUse, Result,
    context::{ANY_ACCESS, Commands, HOST_READ, Submission, barrier},
    program::{Program, shader},
    transform::kernel_table,
};
use std::sync::Arc;

/// Mirrors `FwdBlock` in shaders/forward_transform.comp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForwardBlock {
    /// First residual of the block in the residual buffer.
    pub src: u32,
    /// First level of the block in the level buffer.
    pub dst: u32,
    /// The quantizer.
    pub q: i32,
    /// The dequantization shift.
    pub shift: u32,
    /// The level limit.
    pub cap: i32,
    /// log2 of the coded width and height of the block (3, 4 or 5).
    pub log2_n: u32,
    /// What is added to a scaled coefficient before the division by `q`: up to `q / 2`.
    pub rounding: i32,
}

/// The coded sizes a block can have, with their pipeline index in [`ForwardPass`].
pub const LOG2_SIZES: [u32; 3] = [3, 4, 5];

/// The number of coded coefficients of a block with the given log2 size.
pub fn coded(log2_n: u32) -> usize {
    1 << (2 * log2_n)
}

/// The right shifts after the row and after the column pass of the forward DCT. Both the forward
/// and the inverse passes multiply by the kernel, which has 64 times the scale of an orthonormal
/// one and a factor of the square root of the size, so that all their shifts together must
/// divide by the square of `64 * 64 * size`.
pub fn dct_shifts(log2_n: u32) -> (u32, u32) {
    let size = av2_dsp::transform::TxSize::all()
        .find(|s| s.log2_dims() == (log2_n, log2_n))
        .expect("a square size");
    let (row, col) = size.shifts();
    let sum = 2 * (2 * 6 + log2_n) - row - col;
    (sum / 2, sum.div_ceil(2))
}

/// The forward transform and quantization pass of the encoder.
pub struct ForwardPass {
    context: Arc<Context>,
    kernels: Buffer<i32>,
    program: Program,
    /// Pipeline index per coded log2 size (LOG2_SIZES).
    shaders: [usize; 3],
    // Kept between runs, because allocating is slow.
    residuals: Option<Buffer<i32>>,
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
            || limits.max_compute_shared_memory_size < 2 * (32 * 32) * 4
        {
            return Err(Error::Limit("compute workgroup"));
        }
        let constants: Vec<[u32; 1]> = LOG2_SIZES.iter().map(|&log2_n| [log2_n]).collect();
        let shader_list: Vec<_> =
            constants.iter().map(|c| (shader!("forward_transform"), &c[..])).collect();
        // Program::new compiles and adds them in order.
        let program = Program::new(context, 4, 16, &shader_list)?;
        Ok(Self {
            kernels: Buffer::from_slice(context, &kernel_table())?,
            shaders: [0, 1, 2],
            program,
            context: context.clone(),
            residuals: None,
            blocks: None,
            levels: None,
            submission: Submission::new(context)?,
        })
    }

    /// Computes the quantized levels of `blocks` into `levels`, which must have room for
    /// [`coded`] values per block at each block's `log2_n`. `residuals` holds the residual
    /// of each block (one value per coded position) at the blocks' `src`.
    pub fn run(
        &mut self,
        residuals: &[i32],
        blocks: &[ForwardBlock],
        levels: &mut [i32],
    ) -> Result<()> {
        let expected: usize = blocks.iter().map(|b| coded(b.log2_n)).sum();
        assert_eq!(levels.len(), expected);
        if blocks.is_empty() {
            return Ok(());
        }
        let context = self.context.clone();
        let residual_buf =
            Buffer::reserve(&mut self.residuals, &context, residuals.len(), MemoryUse::Upload)?;
        residual_buf.write(0, residuals);
        let block_buf =
            Buffer::reserve(&mut self.blocks, &context, blocks.len(), MemoryUse::Upload)?;
        block_buf.write(0, blocks);
        let level_buf =
            Buffer::reserve(&mut self.levels, &context, levels.len(), MemoryUse::Upload)?;
        self.program.set_buffers(&[
            residual_buf.raw,
            block_buf.raw,
            self.kernels.raw,
            level_buf.raw,
        ]);

        self.submission.reset()?;
        self.submission.submit(0, [], |commands: Commands| {
            // One dispatch per coded size, which selects the pipeline.
            let mut start = 0;
            while start < blocks.len() {
                let log2_n = blocks[start].log2_n;
                let mut count = 1;
                while start + count < blocks.len() && blocks[start + count].log2_n == log2_n {
                    count += 1;
                }
                let shader = self.shaders[(log2_n - LOG2_SIZES[0]) as usize];
                self.program.bind(commands, shader);
                let (row_shift, col_shift) = dct_shifts(log2_n);
                let constants = [start as i32, count as i32, row_shift as i32, col_shift as i32];
                self.program.push(commands, 0, &constants);
                self.program.dispatch(commands, (count, 1));
                start += count;
            }
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        self.submission.wait()?;
        // The buffer is host-coherent and the submission has completed.
        level_buf.read(0, levels)?;
        Ok(())
    }
}
