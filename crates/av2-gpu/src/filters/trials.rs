//! Tries parameters of the in-loop filters. The samples stay on the device.
use super::*;

/// Tries parameters of the in-loop filters for a frame of an encoder.
pub struct FilterTrials {
    filters: FilterPass,
    errors: [Program; 2],
    cdef: Program,
    /// The frame without filters
    input: Option<Buffer<u16>>,
    /// The picture that the frame should look like
    source: Option<Buffer<u16>>,
    /// What [`FilterInput::side`] is for each header of a submission
    sides: Option<Buffer<i32>>,
    sums: Option<Buffer<u32>>,
    counts: ListCounts,
    /// Whether shaders made the words of the units of this frame
    has_units: bool,
}

/// The side of the squares that shaders/squared_errors.comp adds up
const SQUARE: usize = 32;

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
        let program = || Program::new(context, 3, 20, &[(shader!("squared_errors"), &[])]);
        Ok(Self {
            filters: FilterPass::new(context)?,
            errors: [program()?, program()?],
            cdef: Program::new(
                context,
                CDEF_BINDINGS,
                4 * (2 + MOST_STRENGTHS),
                &[(shader!("cdef_trials"), &[])],
            )?,
            input: None,
            source: None,
            sides: None,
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

    /// The squared errors of each plane of the frame of [`FilterTrials::start`] after the stage
    /// `last`, for each of `headers`. `first` is a header whose filters up to deblocking come
    /// before that. Without one, each header starts with the frame without filters, or, if the
    /// headers have no deblocking, with what the last call used.
    pub fn errors(
        &mut self,
        frame: &CodedFrame,
        first: Option<&FrameHeader>,
        headers: &[FrameHeader],
        last: Stage,
    ) -> Result<Vec<[u64; 3]>> {
        let layouts = self.filters.layouts.clone();
        let squares =
            |plane: &PlaneLayout| (plane.width.div_ceil(SQUARE), plane.height.div_ceil(SQUARE));
        let counts: Vec<_> = layouts.iter().map(|p| squares(p).0 * squares(p).1).collect();
        let per_header: usize = counts.iter().sum();
        let context = self.filters.context.clone();
        let len = per_header * headers.len();
        let sums = Buffer::reserve(&mut self.sums, &context, len, MemoryUse::Readback)?.raw;
        let source = self.source.as_ref().expect("start() comes first").raw;
        let [a, b, _] = self.filters.raw_samples;
        for (program, samples) in self.errors.iter().zip([a, b]) {
            program.set_buffers(&[samples, source, sums]);
        }

        let record = |this: &Self, commands: Commands, i: usize| {
            let program = &this.errors[result_index(&headers[i], last)];
            barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            program.bind(commands, 0);
            let mut at = i * per_header;
            for (plane, count) in layouts.iter().zip(&counts) {
                let [width, height, stride, offset] = plane.words();
                program.push(commands, 0, &[width, height, stride, offset, at as i32]);
                program.dispatch(commands, squares(plane));
                at += count;
            }
        };
        self.run(frame, first, headers, (last, "6b device: deblock"), record, |commands| {
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
        let sums = self.sums.as_ref().expect("reserved above").slice(len)?;
        let of_header = |sums: &[u32]| {
            let mut rest = sums;
            let mut errors = [0; 3];
            for (error, &count) in errors.iter_mut().zip(&counts) {
                let (plane, others) = rest.split_at(count);
                *error = plane.iter().map(|&sum| u64::from(sum)).sum();
                rest = others;
            }
            errors
        };
        Ok(sums.chunks(per_header).map(of_header).collect())
    }

    /// The squared errors of each plane in some of the blocks, see [`tried_block`], after CDEF with
    /// each of `strengths`, but without the blocks that have no residual. `first` is a header whose
    /// filters up to deblocking come before that. Without one, this starts with what the last call
    /// used.
    pub fn cdef_errors(
        &mut self,
        frame: &CodedFrame,
        first: Option<&FrameHeader>,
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
        let header = first.unwrap_or(&header);
        let each = |this: &Self, commands: Commands, _| {
            this.filters.set_buffers_of(&this.cdef, &[source, sums]);
            barrier(&context.device, commands, SHADER_ACCESS, SHADER_ACCESS);
            this.cdef.bind(commands, 0);
            this.cdef.push(commands, 0, &push);
            this.cdef.dispatch(commands, groups);
        };
        let headers = std::slice::from_ref(header);
        self.run(frame, None, headers, (Stage::Deblocking, "6b device: cdef"), each, |commands| {
            barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
        })?;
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

    /// Writes the frame after the filters of `header` up to the stage `last` to `planes`.
    pub fn finish(
        &mut self,
        frame: &CodedFrame,
        header: &FrameHeader,
        planes: &mut [Plane],
        last: Stage,
    ) -> Result<()> {
        let context = self.filters.context.clone();
        let count = self.filters.sample_count();
        let result = &mut self.filters.result;
        let result = Buffer::reserve(result, &context, count, MemoryUse::Readback)?.raw;
        let samples = self.filters.raw_samples[result_index(header, last)];
        let headers = std::slice::from_ref(header);
        self.run(
            frame,
            None,
            headers,
            (last, "6b device: final"),
            |_, _, _| (),
            |commands| {
                context.copy_buffer(commands, samples, result, count as u64 * 2);
                barrier(&context.device, commands, ANY_ACCESS, HOST_READ);
            },
        )?;
        let result = self.filters.result.as_ref().expect("reserved above");
        for (plane, layout) in planes.iter_mut().zip(&self.filters.layouts) {
            result.read(layout.offset, &mut plane.data)?;
        }
        Ok(())
    }

    /// Filters the frame for each header. `each` records what follows a header, and `end` what
    /// follows all.
    fn run(
        &mut self,
        frame: &CodedFrame,
        first: Option<&FrameHeader>,
        headers: &[FrameHeader],
        (last, name): (Stage, &'static str),
        each: impl Fn(&Self, Commands, usize),
        end: impl FnOnce(Commands),
    ) -> Result<()> {
        let context = self.filters.context.clone();
        let mut frame = frame.clone();
        let mut inputs = Vec::new();
        for header in first.into_iter().chain(headers) {
            frame.header = Arc::new(header.clone());
            let layouts = &self.filters.layouts;
            inputs.push(FilterInput::with_lists(&frame, layouts, Some(self.counts)));
        }
        // The headers only differ in the side information. Deblocking uses its start, which is the
        // same with and without the parameters of the other filters.
        let shared = inputs.last().expect("there is a header");
        self.filters.frame.write(0, &[shared.frame]);
        let len = inputs.iter().map(|input| input.side.len()).max().unwrap_or(0);
        let sides =
            Buffer::reserve(&mut self.sides, &context, len * inputs.len(), MemoryUse::Upload)?;
        for (i, input) in inputs.iter().enumerate() {
            sides.write(i * len, &input.side);
        }
        let sides = sides.raw;
        // `prepare` made a buffer for one header, which may lack the strengths of CDEF.
        let old = self.filters.side.as_ref().map(|side| side.raw);
        let side = Buffer::reserve(&mut self.filters.side, &context, len, MemoryUse::Upload)?.raw;
        if old != Some(side) {
            self.filters.set_buffers();
        }

        let this = &*self;
        let (filters, bands) = (&this.filters, Bands::whole(&frame));
        let input = this.input.as_ref().expect("start() comes first").raw;
        let size = filters.sample_count() as u64 * 2;
        let select = |commands: Commands, i: usize, words: usize| {
            let region = vk::BufferCopy::default().src_offset((i * len) as u64 * 4);
            context.copy_regions(commands, sides, side, &[region.size(words as u64 * 4)]);
        };
        let (_, times) = context.run::<1>(None, |commands| {
            context.write_timestamp(commands, 0);
            if !this.has_units {
                filters.record_units(commands);
            }
            if let Some(header) = first {
                select(commands, 0, inputs[0].side.len());
                context.copy_buffer(commands, input, filters.input(), size);
                filters.record_stages(commands, header, Stage::Deblocking, (bands, 0), None);
            }
            for (i, header) in headers.iter().enumerate() {
                let at = i + usize::from(first.is_some());
                select(commands, at, inputs[at].side.len());
                if header.deblock.contains(&true) {
                    context.copy_buffer(commands, input, filters.input(), size);
                }
                filters.record_stages(commands, header, last, (bands, 0), None);
                each(this, commands, i);
            }
            end(commands);
            context.write_timestamp(commands, 1);
        })?;
        if let Some([time]) = times {
            crate::stages::add(name, time);
        }
        self.has_units = true;
        Ok(())
    }
}
