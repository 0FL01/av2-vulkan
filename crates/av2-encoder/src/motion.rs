//! Motion vectors: the reference frame between its samples, and the search in it. All vectors
//! are rows and columns in units of 1/8 sample.
use crate::transform::satd;
use crate::{Error, SUPERBLOCK, lock};
use av2_bitstream::ref_frame::TIP;
use av2_bitstream::{Motion, WarpParams};
use av2_dsp::inter::SUBPEL_FILTERS;
use av2_dsp::plane::Plane;
use av2_gpu::{MeBlock, MotionPass, NOWHERE, RADIUS, SMALL_RADIUS, STEP, stored_len};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::sync::{Mutex, OnceLock};

pub type Mv = [i32; 2];

/// Where a block comes from: one reference, or the average of two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Vectors {
    /// Indices in the list of the frame. The second is -1 if there is only one, or else more than
    /// the first.
    pub refs: [i8; 2],
    pub mvs: [Mv; 2],
    /// Replaces the vector of a single reference
    pub warp: Option<WarpParams>,
}

impl Vectors {
    pub fn single(reference: usize, mv: Mv) -> Self {
        Self { refs: [reference as i8, -1], mvs: [mv, [0; 2]], warp: None }
    }

    /// The references with their vectors
    pub fn iter(&self) -> impl Iterator<Item = (usize, Mv)> {
        self.refs.into_iter().zip(self.mvs).filter(|(r, _)| *r >= 0).map(|(r, mv)| (r as usize, mv))
    }
}

/// The ways to code vectors, and those that take few bits instead of them. `find` returns the
/// candidates for references. Each choice has what it takes in bits. New vectors are multiples of
/// `step`.
pub fn options(
    wanted: &Vectors,
    step: i32,
    find: impl Fn([i8; 2]) -> Vec<[Mv; 2]>,
) -> Vec<(Motion, Vectors, f32)> {
    let refs = wanted.refs;
    let mut options: Vec<(Motion, Vectors, f32)> = Vec::new();
    // Nothing is better than fewer bits for the same prediction.
    let mut add = |candidates: [usize; 2], predicted: [Mv; 2], is_new: [bool; 2]| {
        let mut motion = Motion { refs, candidates, differences: [None; 2], warp: None };
        let mut vectors = Vectors { refs, mvs: predicted, warp: None };
        let mut bits = NEAR_BITS[candidates[0]];
        if refs[1] >= 0 {
            bits += NEAR_BITS[candidates[1]];
        }
        for list in (0..2).filter(|&list| is_new[list]) {
            let difference =
                [0, 1].map(|c| (wanted.mvs[list][c] - predicted[list][c]) / step * step);
            motion.differences[list] = Some(difference);
            vectors.mvs[list] = [0, 1].map(|c| predicted[list][c] + difference[c]);
            bits += NEW_BITS + self::bits(difference, step) - NEAR_BITS[0];
        }
        match options.iter_mut().find(|(_, known, _)| *known == vectors) {
            Some(known) if known.2 <= bits => {}
            Some(known) => *known = (motion, vectors, bits),
            None => options.push((motion, vectors, bits)),
        }
    };
    if refs[1] < 0 {
        for (i, predicted) in find(refs).into_iter().enumerate() {
            add([i, 0], predicted, [false; 2]);
            add([i, 0], predicted, [true, false]);
        }
    } else {
        for (i, predicted) in find(refs).into_iter().enumerate() {
            add([i, 0], predicted, [true, false]);
            add([i, 0], predicted, [true; 2]);
        }
        let [first, second] = refs.map(|reference| find([reference, -1]));
        for (i, a) in first.iter().enumerate() {
            for (j, b) in second.iter().enumerate() {
                add([i, j], [a[0], b[0]], [false; 2]);
                add([i, j], [a[0], b[0]], [false, true]);
            }
        }
    }
    // Of the new vectors, only the one that takes the fewest bits
    let is_wanted = |vectors: &Vectors| vectors == wanted;
    if options.iter().any(|(_, vectors, _)| is_wanted(vectors)) {
        options.retain(|(motion, vectors, _)| {
            is_wanted(vectors) || refs[1] >= 0 || motion.differences == [None; 2]
        });
    }
    options
}

/// The positions next to one: those that share a side with it come first.
const AROUND: [[i32; 2]; 8] =
    [[0, -1], [0, 1], [-1, 0], [1, 0], [-1, -1], [-1, 1], [1, -1], [1, 1]];

/// How many bits it takes to take over a warp
pub const WARP_BITS: [f32; 4] = [3.5, 4.5, 5.5, 6.0];

/// How many bits it takes to say that a block has a new warp and a new vector
pub const NEW_WARP_BITS: f32 = 3.5;

/// How many positions of a vector are between two samples
const PHASES: usize = 8;
/// Blocks can start this far outside of the picture.
const MARGIN: i32 = 8;
/// How many samples around the picture are stored
const BORDER: usize = 80;
/// Size of the blocks of the picture with a quarter of the width and height, and how far they
/// are moved
const COARSE_BLOCK: usize = SUPERBLOCK / 4;
const COARSE_RADIUS: i32 = SMALL_RADIUS as i32;

/// Samples with a border of copies
struct Extended {
    stride: usize,
    data: Vec<u16>,
}

impl Extended {
    fn new((width, height): (usize, usize)) -> Self {
        let stride = width + 2 * BORDER;
        Self { stride, data: vec![0; stride * (height + 2 * BORDER)] }
    }

    fn index(&self, x: i32, y: i32) -> usize {
        let at = |v: i32| (v + BORDER as i32) as usize;
        at(y) * self.stride + at(x)
    }
}

fn sad(a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (w, h): (usize, usize)) -> u32 {
    let rows = a.chunks(a_stride).zip(b.chunks(b_stride)).take(h);
    rows.map(|(a, b)| {
        a[..w].iter().zip(&b[..w]).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>()
    })
    .sum()
}

/// The squared errors of 8 bits of the samples
fn squares(
    a: &[u16],
    a_stride: usize,
    b: &[u16],
    b_stride: usize,
    (w, h): (usize, usize),
    shift: u32,
) -> u32 {
    let rows = a.chunks(a_stride).zip(b.chunks(b_stride)).take(h);
    let square = |(&a, &b): (&u16, &u16)| u32::from((a >> shift).abs_diff(b >> shift)).pow(2);
    rows.map(|(a, b)| a[..w].iter().zip(&b[..w]).map(square).sum::<u32>()).sum()
}

/// The filter for a fraction in units of 1/8
fn filter(phase: usize) -> [i32; 8] {
    SUBPEL_FILTERS[0][16 / PHASES * phase].map(i32::from)
}

/// How many samples are filtered at the same time. Widths are multiples of this.
const LANES: usize = 8;

/// Filters a row, which has seven samples more than the result. The result has four fractional bits.
fn filter_row(samples: &[u16], taps: &[i32; 8], out: &mut [i16]) {
    for (x, out) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
        let samples: &[u16; LANES + 7] = samples[x * LANES..].first_chunk().expect("seven more");
        let mut sums = [4i32; LANES];
        for (t, tap) in taps.iter().enumerate() {
            for i in 0..LANES {
                sums[i] += tap * i32::from(samples[t + i]);
            }
        }
        *out = sums.map(|sum| (sum >> 3) as i16);
    }
}

/// Filters the columns of eight filtered rows.
fn filter_columns(rows: [&[i16]; 8], taps: &[i32; 8], max: i32, out: &mut [u16]) {
    let rows = rows.map(|row| row.as_chunks::<LANES>().0);
    for (x, out) in out.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
        let mut sums = [1i32 << 10; LANES];
        for (row, tap) in rows.iter().zip(taps) {
            let row = &row[x];
            for i in 0..LANES {
                sums[i] += tap * i32::from(row[i]);
            }
        }
        *out = sums.map(|sum| (sum >> 11).clamp(0, max) as u16);
    }
}

/// Space for a block that is predicted, and for its rows before the columns are filtered
#[derive(Clone, Default)]
pub struct Scratch {
    rows: Vec<i16>,
    samples: Vec<u16>,
    /// The samples around a block that are not all stored
    area: Vec<u16>,
}

/// A luma plane at all positions that motion vectors can have.
pub struct Reference {
    size: (usize, usize),
    /// The largest sample
    max: i32,
    /// The samples themselves
    whole: Extended,
    small: OnceLock<Vec<u16>>,
    /// The rows between the samples of each, before the columns are filtered, by the fraction of the
    /// column in units of 1/8
    rows: [OnceLock<Vec<i16>>; PHASES],
    /// All predictions by the fraction of the row and of the column, as far as they were needed, or
    /// nothing if each block is predicted on its own
    phases: Vec<OnceLock<Extended>>,
}

impl Reference {
    /// Block inter prediction of section 7.13.3.18 for every position. Blocks with more than
    /// four rows and columns all have the same filters.
    pub fn new(plane: &Plane, bit_depth: u32) -> Self {
        let phases = (0..PHASES * PHASES).map(|_| OnceLock::new()).collect();
        Self { phases, ..Self::of_few_blocks(plane, bit_depth) }
    }

    /// The same with much less memory. This is better if each area is only predicted a few times.
    pub fn of_few_blocks(plane: &Plane, bit_depth: u32) -> Self {
        let size = (plane.width, plane.height);
        let mut whole = Extended::new(size);
        let last = plane.height - 1;
        for (y, out) in whole.data.chunks_exact_mut(whole.stride).enumerate() {
            let row = &plane.row(y.saturating_sub(BORDER).min(last))[..plane.width];
            out[..BORDER].fill(row[0]);
            out[BORDER..][..plane.width].copy_from_slice(row);
            out[BORDER + plane.width..].fill(row[plane.width - 1]);
        }
        let max = (1 << bit_depth) - 1;
        let (small, rows) = Default::default();
        Self { size, max, whole, small, rows, phases: Vec::new() }
    }

    /// How many bits samples have besides 8
    fn shift(&self) -> u32 {
        (self.max + 1).ilog2() - 8
    }

    /// A quarter of the size, with a border
    fn small(&self) -> &[u16] {
        self.small.get_or_init(|| {
            let size = (small_stride(self.size.0), self.size.1 / 4 + 2 * SMALL_BORDER);
            smaller(&self.whole.data, self.whole.stride, size)
        })
    }

    fn rows(&self, phase: usize) -> &[i16] {
        self.rows[phase].get_or_init(|| {
            let (taps, stride) = (filter(phase), self.whole.stride);
            let mut rows = vec![0; stride * self.size.1];
            let mut line = vec![0; stride + 7];
            let samples = self.whole.data.chunks_exact(stride).skip(BORDER);
            for (row, out) in samples.zip(rows.chunks_exact_mut(stride)) {
                line[..3].fill(row[0]);
                line[3..][..stride].copy_from_slice(row);
                line[stride + 3..].fill(row[stride - 1]);
                filter_row(&line, &taps, out);
            }
            rows
        })
    }

    fn interpolate(&self, phase: usize) -> Extended {
        let (taps, rows) = (filter(phase / PHASES), self.rows(phase % PHASES));
        let mut result = Extended::new(self.size);
        let stride = result.stride;
        let last = self.size.1 as i32 - 1;
        let row = |y: i32| &rows[y.clamp(0, last) as usize * stride..][..stride];
        for (y, out) in result.data.chunks_exact_mut(stride).enumerate() {
            let first = y as i32 - BORDER as i32 - 3;
            filter_columns(std::array::from_fn(|t| row(first + t as i32)), &taps, self.max, out);
        }
        result
    }

    /// The prediction of a luma block that starts at (`x`, `y`), and its stride. It may be in
    /// `scratch`.
    pub fn block<'b>(
        &'b self,
        (x, y): (usize, usize),
        mv: Mv,
        (w, h): (usize, usize),
        scratch: &'b mut Scratch,
    ) -> (&'b [u16], usize) {
        let phase = (PHASES as i32 * (mv[0] & 7) + (mv[1] & 7)) as usize;
        let (left, top) = (x as i32 + (mv[1] >> 3), y as i32 + (mv[0] >> 3));
        let Scratch { rows, samples, area } = scratch;
        // The filters read three samples before the block and four after it.
        let is_stored = |at: i32, size: usize, end: usize| {
            let border = BORDER as i32;
            at - 3 >= -border && at + size as i32 + 4 <= end as i32 + border
        };
        let is_stored = is_stored(left, w, self.size.0) && is_stored(top, h, self.size.1);
        let (whole, start, stride) = if is_stored {
            let (start, stride) = (self.whole.index(left, top), self.whole.stride);
            if let Some(plane) = self.phases.get(phase).filter(|_| phase != 0) {
                return (&plane.get_or_init(|| self.interpolate(phase)).data[start..], stride);
            }
            (&self.whole.data, start, stride)
        } else {
            // Candidates can point farther away, where the samples at the edge go on.
            let inside = |at: i32, end: usize| at.clamp(0, end as i32 - 1);
            area.clear();
            for y in top - 3..top + h as i32 + 4 {
                let row = &self.whole.data[self.whole.index(0, inside(y, self.size.1))..];
                let columns = left - 3..left + w as i32 + 4;
                area.extend(columns.map(|x| row[inside(x, self.size.0) as usize]));
            }
            (&*area, 3 * (w + 7) + 3, w + 7)
        };
        if phase == 0 {
            return (&whole[start..], stride);
        }
        rows.resize((h + 7) * w, 0);
        let taps = filter(phase % PHASES);
        for (y, out) in rows.chunks_exact_mut(w).enumerate() {
            filter_row(&whole[start + y * stride - 3 * stride - 3..], &taps, out);
        }
        let taps = filter(phase / PHASES);
        samples.resize(w * h, 0);
        for (y, out) in samples.chunks_exact_mut(w).enumerate() {
            let rows = std::array::from_fn(|t| &rows[(y + t) * w..][..w]);
            filter_columns(rows, &taps, self.max, out);
        }
        (samples, w)
    }

    /// The nearest vector that does not leave the stored samples.
    fn limited(&self, (x, y): (usize, usize), (w, h): (usize, usize), mv: Mv) -> Mv {
        let limit = |v: i32, at: usize, size: usize, end: usize| {
            let (at, size, end) = (at as i32, size as i32, end as i32);
            v.clamp((-size - MARGIN - at) * 8, (end + MARGIN - at) * 8)
        };
        [limit(mv[0], y, h, self.size.1), limit(mv[1], x, w, self.size.0)]
    }
}

/// How many bits it takes to say that a vector is new, or which candidate it is
pub const NEW_BITS: f32 = 2.1;
pub const NEAR_BITS: [f32; 6] = [1.4, 2.4, 3.4, 4.4, 5.4, 6.0];

/// About how many bits it takes to say which references a block has. This depends on those of the
/// blocks around.
pub struct ReferenceBits {
    /// To have one reference or two
    compound: [f32; 2],
    /// Not to have a reference, and to have it
    flags: Vec<[f32; 2]>,
    /// Not to have the interpolation between references, and to have it
    tip: [f32; 2],
}

impl ReferenceBits {
    /// `near` are the references of the blocks at the lower left and the upper right. `count` is
    /// that of the frame.
    pub fn new(near: [[i8; 2]; 2], count: usize, reference_select: bool, has_tip: bool) -> Self {
        let uses = |r: usize| near.iter().flatten().filter(|&&near| near == r as i8).count();
        let flag = |r: usize| match uses(r).cmp(&(r + 1..count).map(uses).sum()) {
            Ordering::Less => [0.5, 1.8],
            Ordering::Equal => [1.0, 1.0],
            Ordering::Greater => [1.8, 0.5],
        };
        let compound = match near.iter().filter(|refs| refs[1] >= 0).count() {
            _ if !reference_select => [0.0; 2],
            0 => [0.3, 2.4],
            1 => [0.8, 1.2],
            _ => [1.6, 0.6],
        };
        let tip = match near.iter().filter(|refs| refs[0] == TIP).count() {
            _ if !has_tip => [0.0; 2],
            0 => [0.3, 2.4],
            1 => [0.8, 1.2],
            _ => [1.6, 0.6],
        };
        Self { compound, flags: (0..count - 1).map(flag).collect(), tip }
    }

    /// For a block with one reference
    pub fn single(&self, reference: usize) -> f32 {
        let before: f32 = self.flags.iter().take(reference).map(|flag| flag[0]).sum();
        self.tip[0]
            + self.compound[0]
            + before
            + self.flags.get(reference).map_or(0.0, |flag| flag[1])
    }

    /// For a block that is an interpolation
    pub fn tip(&self) -> f32 {
        self.tip[1]
    }

    /// For a block with two references
    pub fn pair(&self, [first, second]: [usize; 2]) -> f32 {
        let bits = |(r, flag): (usize, &[f32; 2])| flag[usize::from(r == first || r == second)];
        self.tip[0]
            + self.compound[1]
            + self.flags.iter().enumerate().take(second + 1).map(bits).sum::<f32>()
    }
}

/// About how many bits a difference of motion vectors takes, if all are multiples of `step`.
pub fn bits(difference: Mv, step: i32) -> f32 {
    match difference.map(|v| (v / step).abs()).iter().sum::<i32>() {
        0 => 1.0,
        sum => 4.0 + 2.5 * (sum as f32).log2(),
    }
}

/// What the search of a frame knows before it looks at blocks.
pub struct Search<'a> {
    pub reference: &'a Reference,
    source: &'a Plane,
    /// Good vectors for each superblock
    starts: Vec<[Mv; 2]>,
    columns: usize,
    /// How many absolute differences a bit is worth
    pub lambda: f32,
    /// The vectors that it finds are multiples of this.
    pub step: i32,
}

impl<'a> Search<'a> {
    /// `pass` searches on the device, with the same result.
    pub fn new(
        reference: &'a Reference,
        source: &'a Plane,
        lambda: f32,
        step: i32,
        pass: Option<&Mutex<MotionPass>>,
    ) -> Result<Self, Error> {
        let searches = Self::of_all(&[reference], source, lambda, step, pass)?;
        Ok(searches.into_iter().next().expect("one for each reference"))
    }

    /// The same for several references, which takes a device less time.
    pub fn of_all(
        references: &[&'a Reference],
        source: &'a Plane,
        lambda: f32,
        step: i32,
        pass: Option<&Mutex<MotionPass>>,
    ) -> Result<Vec<Self>, Error> {
        let (columns, rows) = (source.width / SUPERBLOCK, source.height / SUPERBLOCK);
        let count = columns * rows;
        let starts = match pass {
            Some(pass) => starts_on_device(pass, references, source)?,
            None => {
                let starts = |reference: &&Reference| {
                    let near = |(i, far): (usize, Mv)| {
                        let at = (i % columns * SUPERBLOCK, i / columns * SUPERBLOCK);
                        [([0; 2], STEP), (far, 1)].map(|around| near(reference, source, at, around))
                    };
                    let far = far(reference, source).into_par_iter().take(count);
                    far.enumerate().map(near).collect()
                };
                references.iter().map(starts).collect()
            }
        };
        let search = |(&reference, starts): (&&'a Reference, _)| Self {
            reference,
            source,
            starts,
            columns,
            lambda,
            step,
        };
        Ok(references.iter().zip(starts).map(search).collect())
    }

    /// The vectors to begin with in a superblock
    pub fn starts(&self, (x, y): (usize, usize)) -> [Mv; 2] {
        self.starts[y / SUPERBLOCK * self.columns + x / SUPERBLOCK]
    }

    /// Finds a vector near one of `starts` for a block, and its cost. The first of them is what the difference
    /// will be coded to.
    pub fn block(&self, at: (usize, usize), size: (usize, usize), starts: &[Mv]) -> (f32, Mv) {
        let source = &self.source.data[at.1 * self.source.stride + at.0..];
        let predicted = starts[0];
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (reference, stride) = self.reference.block(at, mv, size, &mut scratch);
            let difference = [mv[0] - predicted[0], mv[1] - predicted[1]];
            sad(source, self.source.stride, reference, stride, size) as f32
                + self.lambda * bits(difference, self.step)
        };
        let mut best = (f32::INFINITY, [0; 2]);
        let mut consider = |best: &mut (f32, Mv), mv: Mv| {
            let mv = self.reference.limited(at, size, mv);
            if mv != best.1 || best.0.is_infinite() {
                let cost = cost(mv);
                if cost < best.0 {
                    *best = (cost, mv);
                    return true;
                }
            }
            false
        };
        for &start in starts {
            consider(&mut best, start);
        }
        consider(&mut best, [0; 2]);
        for (step, rounds) in [(16, 4), (8, 8), (4, 2), (2, 2)] {
            for _ in 0..rounds {
                let [row, col] = best.1;
                let mut found = false;
                for [y, x] in [[0, -1], [0, 1], [-1, 0], [1, 0]] {
                    found |= consider(&mut best, [row + y * step, col + x * step]);
                }
                if step < 8 {
                    for [y, x] in [[-1, -1], [-1, 1], [1, -1], [1, 1]] {
                        found |= consider(&mut best, [row + y * step, col + x * step]);
                    }
                }
                if !found {
                    break;
                }
            }
        }
        self.refined(at, size, starts, best.1)
    }

    /// Finds the best vector near `best` and `starts`, with the cost of transformed differences.
    fn refined(
        &self,
        at: (usize, usize),
        size: (usize, usize),
        starts: &[Mv],
        best: Mv,
    ) -> (f32, Mv) {
        let source = &self.source.data[at.1 * self.source.stride + at.0..];
        let mut residual = vec![0.0; size.0 * size.1];
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (reference, stride) = self.reference.block(at, mv, size, &mut scratch);
            let rows = source.chunks(self.source.stride).zip(reference.chunks(stride));
            for (out, (a, b)) in residual.chunks_mut(size.0).zip(rows) {
                for (out, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
                    *out = f32::from(*a) - f32::from(*b);
                }
            }
            let difference = [0, 1].map(|c| mv[c] - starts[0][c]);
            satd(&residual, size.0) + self.lambda * bits(difference, self.step)
        };
        let mut known: Vec<Mv> = Vec::new();
        let mut best = (f32::INFINITY, best);
        let mut consider = |best: &mut (f32, Mv), mv: Mv| {
            let mv = self.reference.limited(at, size, mv);
            if known.contains(&mv) {
                return false;
            }
            known.push(mv);
            let cost = cost(mv);
            let is_better = cost < best.0;
            if is_better {
                *best = (cost, mv);
            }
            is_better
        };
        for start in [best.1].into_iter().chain(starts.iter().copied()) {
            consider(&mut best, start);
        }
        for step in [4, 2, 1].into_iter().filter(|&step| step >= self.step) {
            for _ in 0..2 {
                let [row, col] = best.1;
                let around = AROUND.map(|[y, x]| [row + y * step, col + x * step]);
                let found = around.map(|mv| consider(&mut best, mv));
                if found == [false; 8] {
                    break;
                }
            }
        }
        best
    }
}

impl Search<'_> {
    /// Improves a vector of a block that is the average of two predictions. `other` is the other
    /// one, and `candidates` are what the difference can be coded to.
    pub fn with_other(
        &self,
        at: (usize, usize),
        (w, h): (usize, usize),
        other: &[u16],
        candidates: &[Mv],
        start: Mv,
    ) -> Mv {
        let source =
            self.source.data[at.1 * self.source.stride + at.0..].chunks(self.source.stride);
        // The error is half of the difference to this.
        let target = source.zip(other.chunks(w)).take(h);
        let target: Vec<i32> = target
            .flat_map(|(source, other)| {
                source[..w].iter().zip(other).map(|(&s, &o)| 2 * i32::from(s) - i32::from(o))
            })
            .collect();
        let mut scratch = Scratch::default();
        let mut cost = |mv: Mv| {
            let (samples, stride) = self.reference.block(at, mv, (w, h), &mut scratch);
            let rows = target.chunks(w).zip(samples.chunks(stride));
            let row = |(a, b): (&[i32], &[u16])| {
                a.iter().zip(b).map(|(a, &b)| (a - i32::from(b)).unsigned_abs()).sum::<u32>()
            };
            let bits = |candidate: &Mv| bits([0, 1].map(|c| mv[c] - candidate[c]), self.step);
            let bits = candidates.iter().map(bits).fold(f32::INFINITY, f32::min);
            0.5 * rows.map(row).sum::<u32>() as f32 + self.lambda * bits
        };
        let mut best = (cost(start), start);
        for step in [8, 4, 2, 1].into_iter().filter(|&step| step >= self.step) {
            for _ in 0..2 {
                let [row, col] = best.1;
                let before = best.0;
                for [y, x] in AROUND {
                    let mv = [row + y * step, col + x * step];
                    let mv = self.reference.limited(at, (w, h), mv);
                    let cost = cost(mv);
                    if cost < best.0 {
                        best = (cost, mv);
                    }
                }
                if best.0 == before {
                    break;
                }
            }
        }
        best.1
    }
}

/// The best whole vector of a superblock up to [`RADIUS`] times `distance` around one
fn near(
    reference: &Reference,
    source: &Plane,
    at: (usize, usize),
    (around, distance): (Mv, u32),
) -> Mv {
    let block = &source.data[at.1 * source.stride + at.0..];
    // Every fourth row is enough to compare.
    let (step, size) = (SUPERBLOCK / 16, (SUPERBLOCK, 16));
    let center = around.map(|v| v >> 3);
    let error = |[row, col]: [i32; 2]| {
        let (x, y) = (at.0 as i32 + center[1] + col, at.1 as i32 + center[0] + row);
        let samples = &reference.whole.data[reference.whole.index(x, y)..];
        let strides = (step * source.stride, step * reference.whole.stride);
        squares(block, strides.0, samples, strides.1, size, reference.shift())
    };
    let [row, col] = best_movement(RADIUS as i32, distance as i32, error);
    [(center[0] + row) * 8, (center[1] + col) * 8]
}

/// The movement with the smallest error, among those with up to `radius` times `distance`. Small ones are better if nothing else differs.
fn best_movement(radius: i32, distance: i32, error: impl Fn([i32; 2]) -> u32) -> [i32; 2] {
    let row = |row| (-radius..radius).map(move |col| [row * distance, col * distance]);
    let rows = (-radius..radius).flat_map(row);
    let cost = |by: &[i32; 2]| 16 * error(*by) + by[0].unsigned_abs() + by[1].unsigned_abs();
    rows.min_by_key(cost).unwrap_or_default()
}

/// [`near`] and [`far`] for all superblocks
fn starts_on_device(
    pass: &Mutex<MotionPass>,
    references: &[&Reference],
    source: &Plane,
) -> Result<Vec<Vec<[Mv; 2]>>, Error> {
    let small_stride = small_stride(source.width);
    let small = small_source(source);
    let mut planes = vec![&source.data[..], &small[..]];
    // Where the planes of each reference begin
    let mut starts = Vec::new();
    let small_start = stored_len(source.data.len());
    let mut end = small_start + stored_len(small.len());
    for reference in references {
        let of_reference = [&reference.whole.data[..], reference.small()];
        starts.push(end);
        end += of_reference.iter().map(|plane| stored_len(plane.len())).sum::<usize>();
        planes.extend(of_reference);
    }
    let index = SMALL_BORDER * small_stride + SMALL_BORDER;
    let in_frame = source.height / SUPERBLOCK * (source.width / SUPERBLOCK);
    let count = references.len() * in_frame;
    let mut blocks: Vec<MeBlock> = Vec::with_capacity(3 * count);
    // Small pictures, then around no movement and around what small pictures have
    for part in 0..3 {
        let is_small = part == 0;
        for (reference, start) in references.iter().zip(&starts) {
            let samples = &reference.whole;
            let (size, cur, reference, strides) = if is_small {
                let start = start + stored_len(samples.data.len()) + index;
                (COARSE_BLOCK, small_start, start, (source.width / 4, small_stride))
            } else {
                (SUPERBLOCK, 0, start + samples.index(0, 0), (source.stride, samples.stride))
            };
            // The rows of the source begin at words on the device.
            assert!(strides.0.is_multiple_of(4));
            for row in 0..source.height / SUPERBLOCK {
                for column in 0..source.width / SUPERBLOCK {
                    let i = blocks.len();
                    blocks.push(MeBlock {
                        cur_base: cur as u32,
                        ref_base: reference as u32,
                        bx: (column * size) as u32,
                        by: (row * size) as u32,
                        cur_stride: strides.0 as u32,
                        ref_stride: strides.1 as u32,
                        dst: 2 * i as u32,
                        around: if part == 2 { 2 * (i - 2 * count) as u32 } else { NOWHERE },
                    });
                }
            }
        }
    }
    let mut results = vec![0; 2 * blocks.len()];
    let shift = references.first().map_or(0, |reference| reference.shift());
    // Nothing else happens while this is locked, so that no thread waits for itself.
    lock(pass).run(&planes, shift, &blocks, &mut results)?;
    let (near, far) = results.as_chunks::<2>().0[count..].split_at(count);
    let start = |(near, far): (&[i32; 2], &[i32; 2])| [near, far].map(|mv| mv.map(|v| v * 8));
    let near = near.chunks(in_frame.max(1)).zip(far.chunks(in_frame.max(1)));
    Ok(near.map(|(near, far)| near.iter().zip(far).map(start).collect()).collect())
}

/// The averages of squares of 4x4 samples
fn smaller(data: &[u16], stride: usize, (width, height): (usize, usize)) -> Vec<u16> {
    let mut small = Vec::with_capacity(width * height);
    let mut sums = vec![0u16; 4 * width];
    for rows in data.chunks(4 * stride).take(height) {
        let [a, b, c, d]: [&[u16]; 4] = std::array::from_fn(|i| &rows[i * stride..][..4 * width]);
        // Samples have up to 10 bits.
        for (i, sum) in sums.iter_mut().enumerate() {
            *sum = a[i] + b[i] + c[i] + d[i];
        }
        small.extend(sums.as_chunks::<4>().0.iter().map(|[a, b, c, d]| (a + b + c + d) >> 4));
    }
    small
}

const SMALL_BORDER: usize = BORDER / 4;

fn small_stride(width: usize) -> usize {
    width / 4 + 2 * SMALL_BORDER
}

fn small_source(source: &Plane) -> Vec<u16> {
    smaller(&source.data, source.stride, (source.width / 4, source.height / 4))
}

/// The best vector of each superblock in a wide area, from smaller pictures.
fn far(reference: &Reference, source: &Plane) -> Vec<Mv> {
    let (width, height) = (source.width / 4, source.height / 4);
    let (source, stride) = (small_source(source), small_stride(source.width));
    let (samples, shift) = (reference.small(), reference.shift());
    let (columns, rows) = (width / COARSE_BLOCK, height / COARSE_BLOCK);
    let best = |i: usize| {
        let (x, y) = (i % columns * COARSE_BLOCK, i / columns * COARSE_BLOCK);
        let block = &source[y * width + x..];
        let error = |[row, col]: [i32; 2]| {
            let at = |at: usize, v: i32| (at + SMALL_BORDER).wrapping_add_signed(v as isize);
            let samples = &samples[at(y, row) * stride + at(x, col)..];
            // Every other row
            let size = (COARSE_BLOCK, COARSE_BLOCK / 2);
            squares(block, 2 * width, samples, 2 * stride, size, shift)
        };
        best_movement(COARSE_RADIUS, 1, error).map(|v| v * 32)
    };
    (0..columns * rows).into_par_iter().map(best).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use av2_dsp::inter::{Bounds, Position, Precision, translate};

    fn noise(width: usize, height: usize) -> Plane {
        let mut plane = Plane::new(width, height);
        let mut state = 1u32;
        for y in 0..height {
            for x in 0..width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                plane.block_mut(x, y)[0] = (state >> 24) as u16;
            }
        }
        plane
    }

    #[test]
    fn has_the_predictions_of_the_decoder() {
        let plane = noise(128, 64);
        let references = [Reference::new(&plane, 8), Reference::of_few_blocks(&plane, 8)];
        let near = [((0, 0), [0, 0]), ((64, 32), [-30, 14]), ((112, 48), [70, 190])];
        // At the end of what is stored on each side, and far outside
        let far = [
            [0, -76],
            [0, -80],
            [0, -77],
            [0, 188],
            [0, 192],
            [-76, 0],
            [-80, 0],
            [124, 0],
            [125, 0],
            [128, 0],
            [-300, -400],
            [500, 600],
        ];
        for (at, mv) in near.into_iter().chain(far.map(|mv| ((0, 0), mv.map(|v| v * 8)))) {
            for fraction in 0..64 {
                let mv = [mv[0] + fraction / 8, mv[1] + fraction % 8];
                let position = Position::new(at, mv.map(|v| 2 * v), [1 << 14; 2]);
                let bounds = Bounds::of(&plane);
                let expected =
                    translate(&plane, &bounds, &position, (16, 16), 0, Precision::Single);
                for reference in &references {
                    let mut scratch = Scratch::default();
                    let (block, stride) = reference.block(at, mv, (16, 16), &mut scratch);
                    for (y, row) in expected.chunks(16).enumerate() {
                        for (x, value) in row.iter().enumerate() {
                            assert_eq!(i32::from(block[y * stride + x]), (*value).clamp(0, 255));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn finds_a_movement() {
        let source = noise(192, 128);
        // The reference has the samples 40 columns to the right and 24 rows up.
        let mut moved = Plane::new(192, 128);
        for y in 0..128usize {
            for x in 0..192usize {
                let from = (x.saturating_sub(40), (y + 24).min(127));
                moved.block_mut(x, y)[0] = source.at(from.0, from.1) as u16;
            }
        }
        let reference = Reference::new(&moved, 8);
        let search = Search::new(&reference, &source, 1.0, 2, None).unwrap();
        let starts = search.starts((64, 64));
        assert_eq!(search.block((64, 64), (32, 32), &starts).1, [-24 * 8, 40 * 8]);
    }

    #[test]
    fn the_device_finds_the_same_vectors() {
        let context = av2_gpu::Context::new().expect("this test needs a Vulkan device");
        let pass = Mutex::new(MotionPass::new(&context).unwrap());
        let [source, mut flat] = [(); 2].map(|_| noise(192, 128));
        flat.data.fill(90);
        let references = [&source, &flat].map(|other| Reference::new(other, 8));
        let expected = references.each_ref().map(|reference| {
            let near = |(i, far): (usize, Mv)| {
                let at = (i % 3 * 64, i / 3 * 64);
                [([0; 2], STEP), (far, 1)].map(|around| near(reference, &source, at, around))
            };
            far(reference, &source).into_iter().enumerate().map(near).collect::<Vec<_>>()
        });
        assert_eq!(starts_on_device(&pass, &references.each_ref(), &source).unwrap(), expected);
    }
}
