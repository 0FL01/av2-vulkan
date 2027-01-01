//! Tries parameters of the in-loop filters. The samples stay on the device.
use super::*;

/// Tries parameters of the in-loop filters for a frame of an encoder.
pub struct FilterTrials {
    filters: FilterPass,
    cdef: Program,
    /// The frame without filters
    input: Option<Buffer<u16>>,
    /// The picture that the frame should look like
    source: Option<Buffer<u16>>,
    sums: Option<Buffer<u32>>,
    counts: ListCounts,
    /// Whether shaders made the words of the units of this frame
    has_units: bool,
}

/// The blocks that shaders/cdef_trials.comp looks at are in areas with this many columns and rows of
/// luma samples: it has one 8x8 block of each.
const TRIED: (usize, usize) = (16, 32);
/// How many strengths it can try at once
const MOST_STRENGTHS: usize = 16;
const CDEF_BINDINGS: usize = 9;

/// The position of the 8x8 block of luma that stands for an area of 16x32 samples in trials of
/// CDEF. The arguments and the result are in units of these sizes.
pub fn tried_block(x: usize, y: usize) -> (usize, usize) {
    (2 * x + y % 2, 4 * y + x % 2 * 2 + y / 2 % 2)
}

impl FilterTrials {
    pub fn new(context: &Arc<Context>) -> Result<Self> {
        Ok(Self {
            filters: FilterPass::new(context)?,
            cdef: Program::new(
                context,
                CDEF_BINDINGS,
                4 * (2 + MOST_STRENGTHS),
                &[(shader!("cdef_trials"), &[])],
            )?,
            input: None,
            source: None,
            sums: None,
            counts: ListCounts::default(),
            has_units: false,
        })
    }

    /// Starts with a frame of up to 10 bits. `planes` are its samples without filters. `source`
    /// has the same size.
    pub fn start(&mut self, frame: &CodedFrame, planes: &[Plane], source: &[Plane]) -> Result<()> {
        assert!(frame.sequence.bit_depth <= 10);
        let layouts = PlaneLayout::of(planes);
        assert!(planes.iter().zip(source).all(|(a, b)| (a.width, a.height) == (b.width, b.height)));
        self.filters.reserve(frame, &layouts, MemoryUse::Device)?;
        let input = FilterInput::new(frame, &layouts);
        self.filters.prepare(frame, &input)?;
        (self.counts, self.has_units) = (input.counts, false);
        let context = &self.filters.context;
        let count = self.filters.sample_count();
        for (slot, planes) in [(&mut self.input, planes), (&mut self.source, source)] {
            let buffer = Buffer::reserve(slot, context, count, MemoryUse::Upload)?;
            for (plane, layout) in planes.iter().zip(&layouts) {
                buffer.write(layout.offset, &plane.data);
            }
        }
        Ok(())
    }

    /// The squared errors of each plane in some of the blocks, see [`tried_block`], after CDEF with
    /// each of `strengths`, but without the blocks that have no residual. `deblocking` is a header
    /// whose deblocking comes before that. Without one, this starts with what the last call used.
    pub fn cdef_errors(
        &mut self,
        frame: &CodedFrame,
        deblocking: Option<&FrameHeader>,
        damping: u8,
        strengths: &[CdefStrength],
    ) -> Result<Vec<[u64; 3]>> {
        assert!(strengths.len() <= MOST_STRENGTHS);
        let context = self.filters.context.clone();
        let (width, height) = (self.filters.layouts[0].width, self.filters.layouts[0].height);
        let groups = (width.div_ceil(8 * TRIED.0), height.div_ceil(8 * TRIED.1));
        let len = groups.0 * groups.1 * strengths.len() * 3;
        let sums = Buffer::reserve(&mut self.sums, &context, len, MemoryUse::Readback)?.raw;
        let source = self.source.as_ref().expect("start() comes first").raw;
        let mut push = [0; 2 + MOST_STRENGTHS];
        (push[0], push[1]) = (damping.into(), strengths.len() as i32);
        for (word, s) in push[2..].iter_mut().zip(strengths) {
            *word = i32::from_le_bytes([s.y_pri, s.y_sec, s.uv_pri, s.uv_sec]);
        }
        // This only deblocks.
        let mut header = frame.header.as_ref().clone();
        (header.deblock, header.cdef) = ([false; 4], None);
        let header = deblocking.unwrap_or(&header);
        let trials = |this: &Self, commands: Commands| {
            this.filters.set_buffers_of(&this.cdef, &[source, sums]);
            barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            this.cdef.bind(commands, 0);
            this.cdef.push(commands, 0, &push);
            this.cdef.dispatch(commands, groups);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        };
        self.run(frame, header, (Stage::Deblocking, "6b device: cdef"), trials)?;
        let sums = self.sums.as_ref().expect("reserved above").slice(len)?;
        let mut errors = vec![[0; 3]; strengths.len()];
        for group in sums.as_chunks().0.chunks(strengths.len()) {
            for (errors, sums) in errors.iter_mut().zip(group) {
                let sums: &[u32; 3] = sums;
                errors.iter_mut().zip(sums).for_each(|(error, &sum)| *error += u64::from(sum));
            }
        }
        Ok(errors)
    }

    /// The frame after the filters of `header` up to the stage `last`.
    pub fn finish(
        &mut self,
        frame: &CodedFrame,
        header: &FrameHeader,
        last: Stage,
    ) -> Result<Vec<Plane>> {
        let context = self.filters.context.clone();
        let count = self.filters.sample_count();
        let result = &mut self.filters.result;
        let result = Buffer::reserve(result, &context, count, MemoryUse::Readback)?.raw;
        let samples = self.filters.raw_samples[result_index(header, last)];
        self.run(frame, header, (last, "6b device: final"), |_, commands| {
            context.copy_buffer(commands, samples, result, count as u64 * 2);
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        let result = self.filters.result.as_ref().expect("reserved above");
        let plane = |layout: &PlaneLayout| {
            let data = result.slice_range(layout.offset..layout.offset + layout.len)?.to_vec();
            let (width, height, stride) = (layout.width, layout.height, layout.stride);
            Ok(Plane { width, height, stride, data })
        };
        self.filters.layouts.iter().map(plane).collect()
    }

    /// Filters the frame. `end` records what follows.
    fn run(
        &mut self,
        frame: &CodedFrame,
        header: &FrameHeader,
        (last, name): (Stage, &'static str),
        end: impl FnOnce(&Self, Commands),
    ) -> Result<()> {
        let context = self.filters.context.clone();
        let mut frame = frame.clone();
        frame.header = Arc::new(header.clone());
        let input = FilterInput::with_lists(&frame, &self.filters.layouts, Some(self.counts));
        // Headers only differ in the side information. Deblocking uses its start, which is the same
        // with and without the parameters of the other filters.
        self.filters.frame.write(0, &[input.frame]);
        // `prepare` made a buffer for one header, which may lack the strengths of CDEF.
        let old = self.filters.side.as_ref().map(|side| side.raw);
        let len = input.side.len();
        let side = Buffer::reserve(&mut self.filters.side, &context, len, MemoryUse::Upload)?;
        side.write(0, &input.side);
        if old != Some(side.raw) {
            self.filters.set_buffers();
        }

        let this = &*self;
        let (filters, bands) = (&this.filters, Bands::whole(&frame));
        let samples = this.input.as_ref().expect("start() comes first").raw;
        let size = filters.sample_count() as u64 * 2;
        let (_, times) = context.run::<1>(None, |commands| {
            context.write_timestamp(commands, 0);
            if !this.has_units {
                filters.record_units(commands);
            }
            if header.deblock.contains(&true) {
                context.copy_buffer(commands, samples, filters.input(), size);
            }
            filters.record_stages(commands, header, last, (bands, 0), None);
            end(this, commands);
            context.write_timestamp(commands, 1);
        })?;
        if let Some([time]) = times {
            crate::stages::add(name, time);
        }
        self.has_units = true;
        Ok(())
    }
}
