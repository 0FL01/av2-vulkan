//! Integer-pel motion estimation of the encoder, on the GPU: for each 64x64 luma block, the motion
//! vector with the smallest squared error against a small reference plane, and then the best one
//! around it in the whole plane.
use crate::{
    Context, Error, MemoryUse, Result,
    context::{Commands, SHADER_ACCESS, SHADER_WRITE, Staged, Submission, barrier},
    program::{Program, shader},
};
use std::sync::Arc;

/// The search radius around the vector of the small picture in samples, and around no movement in
/// units of [`STEP`]. Vectors are less than this to the right and down.
pub const RADIUS: u32 = 4;
pub const STEP: u32 = 2;

/// The same for small pictures
pub const SMALL_RADIUS: u32 = 16;

/// For [`MeBlock::around`]
pub const NOWHERE: u32 = u32::MAX;

/// How many samples a plane of `len` samples has on the device
pub fn stored_len(len: usize) -> usize {
    len.next_multiple_of(4)
}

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
    /// [`NOWHERE`], or where the result of a small picture is that this block starts from
    pub around: u32,
}

/// The motion estimation pass.
pub struct MotionPass {
    context: Arc<Context>,
    program: Program,
    planes: Staged<u8>,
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
                &[
                    (shader!("me"), &[SMALL_RADIUS, 16, 1, 1]),
                    (shader!("me"), &[RADIUS, 64, 4, STEP]),
                    (shader!("me"), &[RADIUS, 64, 4, 1]),
                ],
            )?,
            context: context.clone(),
            planes: Staged::default(),
            blocks: Staged::default(),
            out: Staged::default(),
            submission: Submission::new(context)?,
        })
    }

    /// `planes` are the current and reference planes, which come one after another for `blocks`, each
    /// with [`stored_len`] samples. `shift` removes the bits that samples have besides 8.
    /// `blocks` carry their origins and plane offsets. The first third are blocks of small
    /// pictures, the second are searched around no movement, and the last around results of the
    /// first. Results land in `out` (two values per block).
    pub fn run(
        &mut self,
        planes: &[&[u16]],
        shift: u32,
        blocks: &[MeBlock],
        out: &mut [i32],
    ) -> Result<()> {
        assert_eq!(out.len(), blocks.len() * 2);
        if blocks.is_empty() {
            return Ok(());
        }
        let context = self.context.clone();
        let count = planes.iter().map(|plane| stored_len(plane.len())).sum();
        let samples = self.planes.reserve(&context, count, MemoryUse::Upload)?;
        let mut start = 0;
        // Mapped memory is slow to write in small parts.
        let mut bytes = [0; 4096];
        for plane in planes {
            for (i, part) in plane.chunks(bytes.len()).enumerate() {
                bytes.iter_mut().zip(part).for_each(|(byte, &v)| *byte = (v >> shift) as u8);
                samples.host.write(start + i * bytes.len(), &bytes[..part.len()]);
            }
            start += stored_len(plane.len());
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
            for shader in 0..3 {
                let blocks = shader * count / 3..(shader + 1) * count / 3;
                self.program.bind(commands, shader);
                self.program.dispatch_range(commands, blocks);
                barrier(&context.device, commands, SHADER_WRITE, SHADER_ACCESS);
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
