//! Copies of decoded pictures in host memory.
use crate::{
    Buffer, Context, MemoryUse, Picture, PlaneLayout, Result,
    context::{Commands, HOST_READ, SHADER_WRITE, Submission, barrier},
    program::{Program, shader},
};
use av2_bitstream::{ChromaFormat, VisibleArea};
use std::sync::{Arc, Mutex};

/// Samples per workgroup of shaders/download.comp.
const GROUP_SAMPLES: usize = 1024;

/// Everything for one copy.
struct Slot {
    /// The first fields, because dropping them waits for the device.
    submission: Submission,
    /// For the queue that only copies, if there is one
    copies: Option<Submission>,
    program: Program,
    /// Samples of 8 bits in device memory
    packed: Option<Buffer<u8>>,
    bytes: Option<Buffer<u8>>,
    /// The picture that the device may still read.
    source: Option<Arc<Picture>>,
}

impl Slot {
    fn wait(&self) -> Result<()> {
        self.submission.wait()?;
        self.copies.as_ref().map_or(Ok(()), Submission::wait)
    }
}

/// Slots that are not in use.
type Pool = Arc<Mutex<Vec<Slot>>>;

/// Copies pictures to host memory while the device and the host do other work.
pub struct Downloader {
    context: Arc<Context>,
    pool: Pool,
}

/// A picture in host memory, or soon there. Its memory is used again when it is dropped.
pub struct HostPicture {
    /// `None` when dropped
    slot: Option<Slot>,
    pool: Pool,
    layouts: Vec<PlaneLayout>,
    packed: bool,
    pub width: u32,
    pub height: u32,
    /// How many luma samples at each side are not shown: left, right, top, bottom
    pub cropping: [u32; 4],
    pub bit_depth: u8,
    pub chroma_format: ChromaFormat,
}

/// A plane of the coded area of a picture.
#[derive(Clone, Copy, Debug)]
pub struct HostPlane<'a> {
    /// One byte for each sample of up to 8 bits, or else two, the low one first.
    pub data: &'a [u8],
    /// In samples.
    pub width: usize,
    pub height: usize,
    /// Distance between rows, in bytes.
    pub stride: usize,
}

impl Downloader {
    pub fn new(context: &Arc<Context>) -> Self {
        Self { context: context.clone(), pool: Pool::default() }
    }

    /// Starts to copy a picture, packing 8-bit samples to one byte each. This does not wait
    /// for the device.
    pub fn start(&self, picture: &Arc<Picture>) -> Result<HostPicture> {
        self.start_inner(picture, true)
    }

    /// Starts to copy a picture as raw 16-bit samples (two bytes per sample regardless of bit
    /// depth), skipping the 8-bit packing compute shader. This does not wait for the device.
    pub fn start_u16(&self, picture: &Arc<Picture>) -> Result<HostPicture> {
        self.start_inner(picture, false)
    }

    fn start_inner(&self, picture: &Arc<Picture>, pack_8bit: bool) -> Result<HostPicture> {
        let context = &self.context;
        let free = self.pool.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut slot = match free {
            Some(slot) => slot,
            None => {
                let limits = &context.limits;
                if limits.max_compute_work_group_invocations < 256
                    || limits.max_compute_work_group_size[0] < 256
                {
                    return Err(crate::Error::Limit("compute workgroup"));
                }
                Slot {
                    submission: Submission::new(context)?,
                    copies: context
                        .copy_queue()
                        .map(|_| Submission::for_copies(context))
                        .transpose()?,
                    program: Program::new(context, 2, 4, &[(shader!("download"), &[])])?,
                    packed: None,
                    bytes: None,
                    source: None,
                }
            }
        };
        slot.submission.reset()?;
        slot.copies.as_mut().map_or(Ok(()), Submission::reset)?;
        let samples = picture.layouts.last().map_or(0, |plane| plane.offset + plane.len);
        let is_packed = pack_8bit && picture.bit_depth <= 8;
        // Queues that only copy need whole words. The planes contain pairs of samples.
        let size = (if is_packed { samples } else { samples * 2 }).next_multiple_of(4);
        let bytes = Buffer::reserve(&mut slot.bytes, context, size, MemoryUse::Readback)?.raw;
        let mut after = Some(picture.progress.end()?);
        // Writing to host memory takes much longer than packing. So the queue that only copies
        // does it, while the others decode.
        let mut source = picture.samples.raw;
        if is_packed {
            let target = if slot.copies.is_some() {
                Buffer::reserve(&mut slot.packed, context, size, MemoryUse::Device)?.raw
            } else {
                bytes
            };
            let program = &slot.program;
            program.set_buffers(&[source, target]);
            after =
                Some(slot.submission.submit(context.choose_queue(after), after, |commands| {
                    program.bind(commands, 0);
                    program.dispatch_range(commands, 0..samples.div_ceil(GROUP_SAMPLES));
                    if target == bytes {
                        barrier(&context.device, commands, SHADER_WRITE, HOST_READ);
                    }
                })?);
            source = target;
        }
        if source != bytes {
            let copy = |commands: Commands| {
                context.copy_buffer_to_host(commands, source, bytes, size as u64);
            };
            match (&mut slot.copies, context.copy_queue()) {
                (Some(copies), Some(queue)) => copies.submit(queue, after, copy)?,
                _ => slot.submission.submit(context.choose_queue(after), after, copy)?,
            };
        }
        slot.source = Some(picture.clone());
        Ok(HostPicture {
            slot: Some(slot),
            pool: self.pool.clone(),
            layouts: picture.layouts.clone(),
            packed: is_packed,
            width: picture.width,
            height: picture.height,
            cropping: picture.cropping,
            bit_depth: picture.bit_depth,
            chroma_format: picture.chroma_format,
        })
    }
}

impl HostPicture {
    pub fn visible(&self) -> VisibleArea {
        VisibleArea::new((self.width, self.height), self.cropping)
    }

    /// Whether 8-bit samples were packed into one byte each.
    pub fn is_packed(&self) -> bool {
        self.packed
    }

    /// The planes. Waits until the copy is complete.
    pub fn planes(&self) -> Result<Vec<HostPlane<'_>>> {
        let slot = self.slot.as_ref().expect("only drop() removes it");
        slot.wait()?;
        let bytes = if self.packed { 1 } else { 2 };
        let count = self.layouts.last().map_or(0, |plane| plane.offset + plane.len) * bytes;
        let all = slot.bytes.as_ref().map_or(Ok(&[][..]), |buffer| buffer.slice(count))?;
        let plane = |layout: &PlaneLayout| {
            let &PlaneLayout { width, height, stride, offset, len } = layout;
            let data = &all[offset * bytes..(offset + len) * bytes];
            HostPlane { data, width, height, stride: stride * bytes }
        };
        Ok(self.layouts.iter().map(plane).collect())
    }
}

impl Drop for HostPicture {
    fn drop(&mut self) {
        if let Some(mut slot) = self.slot.take() {
            // Usually complete by now. The decoder needs the picture's memory.
            if slot.wait().is_ok() {
                slot.source = None;
                self.pool.lock().unwrap_or_else(|e| e.into_inner()).push(slot);
            }
        }
    }
}
