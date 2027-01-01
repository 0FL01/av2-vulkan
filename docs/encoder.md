# Encoder

`av2enc` encodes a Y4M file with 4:2:0 chroma and 8 or 10 bits, of any size:

    cargo run --release --bin av2enc -- in.y4m out.obu <q> [frames] [key frame interval] [group]

`q` is base_q_idx of the inter frames: 1 to 255, or 303 with 10 bits. 24 more double the
distance between levels. Without an interval, only the first frame is a key frame.
`group` is the number of pictures that are coded together, 1 to 16. With 1 there is no delay;
more take less data. The library has the same as `Encoder` in `crates/av2-encoder`.

To convert whole files with their sound, see [convert.md](convert.md).

## How it works

The stages are made for a device that works on many blocks at the same time. With
`AV2_ENC_GPU=1` all that looks at whole pictures runs there: how much pictures depend on each other, the
noise filter, the motion search, the plan of all blocks, and the trials of the filters. The CPU compares
the few ways that are left for each block, quantizes, and writes the symbols.

0. `schedule.rs` orders the pictures. In a group, the last picture is coded first, then the middle
   of each part. Pictures that others refer to have a lower quantizer index, and are hidden until
   it is their turn (`implicit_output_frame`). A frame has up to 5 references.
   The stream has the last picture of a group before the other pictures of the group before it.
   Each frame starts as soon as a fixed part of the stream before it is done: the last picture of a
   group needs the last one of the group before, and the others need the references of the step before
   theirs, but not its frames that no other refers to. Key frames need nothing. Up to
   5 frames are coded at the same time. The headers list the references, because a decoder would
   else also use frames that were not known. This does not depend on how long each frame takes, so
   the stream is the same on every run. The next group is prepared in the meantime. An encoder
   with groups returns pictures up to three groups later.
   For groups, `importance.rs` first searches where each 16x16 block comes from, and adds up
   how much later pictures save because of it. The quantizer of each frame follows from the
   average: if errors count twice as much, its index is 13 lower. Doing the same for each
   superblock took 3 to 4% more data, so all blocks of a frame have the same quantizer.
   `denoise.rs` averages the key frame, the last and the middle picture of a group with
   up to 8 pictures around or after them, along their motion. At high quality this saves about
   10% of the data. A frame that no other needs is replaced by
   the interpolation of its neighbors (a TIP frame of about 5 bytes) if that costs less.
   Only pictures of the same scene are averaged: their noise differs little, while those
   beyond a cut seem to have a hundred times as much.
   `scene.rs` compares very small versions of the pictures to find cuts, and makes the
   first picture of a scene a key frame, which ends the group before it. As the last picture
   of a group it would get a coarse quantizer, because nothing tells yet that the scene needs it.
   In two minutes of a cartoon with a cut every 60 pictures this saves about 6% of the data at the
   same PSNR. It costs a quarter of the speed there,
   because the trials of a key frame take as long as about ten other frames.
1. `motion.rs` interpolates each reference between its samples, and finds two
   vectors for each superblock: the best of a dense search within 8 samples, and that of a
   wider search in pictures with a quarter of the width and height. The interpolation of the
   whole frame (TIP) is searched like another reference. Vectors have 1/8 sample up to a
   quantizer index of 130, and 1/4 sample above it. A device does the same in `plan_search.comp`, but
   searches blocks in the interpolation without these vectors, because there is little movement left.
   `warp.rs` fits warps to blocks: from the gradients of the prediction and what is left of the
   source, it solves for the movement and either zoom and rotation, or four free parameters. It
   starts from the vector and from the warp of a neighbor. A difference of brightness is left out
   of the model, since it takes few bits as a coefficient.
2. `analysis.rs` divides each superblock into blocks of 64x64 to 8x8 samples, by halves (and where these
   help, by three or four parts) in
   both directions, and chooses intra modes, one motion vector, the average of two
   references, or the interpolation along the motion field (TIP). Costs are squared errors plus an estimate of the bits. All decisions use decoded
   neighbors and the candidate vectors that the decoder will have, so a superblock needs those to
   the left, above, and above to the right, and starts as soon as these are done. With
   source samples instead, which would need no order, key frames took about 25% more data.
   With a GPU, `plan.rs` first lets it look at all blocks that a frame can have at once
   (`PlanPass` in `crates/av2-gpu`): each of the areas that a superblock can be divided into
   gets the best vector in each reference and in the interpolation (which `plan_tip.comp` makes), the best pair of vectors, warps
   in the two best references, and an estimate of what each of these costs, from the number and size
   of the coefficients. It also estimates the intra modes from the samples around each area: all 13 in key frames, and
   the 5 most useful ones in others. The estimate is within 5% of the exact cost of the same prediction. No area waits for
   its neighbors, only parts for the vector of the whole. Where the squared error of the whole is
   worth less than 160 bits, its parts are skipped, which are 70% of the samples of all areas in
   small film clips. Between the passes, `plan_select.comp` lists the areas and references that are
   left, so that the skipped ones take no workgroups. Small areas share a workgroup: up to 8 units
   of 4x4 samples get 8 of its 64 invocations, and up to 16 units get 16. Chroma comes after luma,
   and only for the kinds that can still be among the best.
   Before all that, `plan_still.comp` compares each superblock with the
   same place of its references. Where a reference differs by less than what 160 bits are worth, the
   superblock is still: it is one block that copies that reference, and nothing else of it is planned
   or compared. The comparison is between the source and the decoded reference, so
   small changes in a row cannot add up. Smaller areas whose source is nearly that of a reference before
   it was coded (`fixed_cells`) do not search there: what differs is only what coding has changed.
   This looks at two samples of each row and column of 8x8 blocks, which are kept for each picture.
   The CPU then adds up the best way to divide
   each area, and the analysis codes it that way with the best kind of motion. Only where intra modes
   are good, it tries the ways within 5% of the best (not the whole area if it is not one of them), up
   to two divisions, because the estimates do not know the decoded samples around these. Of all vectors
   and warps that a kind of motion leads to for a block, only the two with the least transformed luma differences
   are coded to compare them, with DCTs, and then the best one with all transform types.
   This takes about 6 to 8% more data in
   groups of 16 pictures. Whole superblocks are only
   divided in the best way. Trying only the best way takes about 10% more, for a small part of
   the work. The streams therefore differ from those without a GPU.

   The device keeps the pictures that it has seen (`PlanPicture::id`), so each is only copied to it
   once. The same pass finds the vectors for `importance.rs` and `denoise.rs` and does their work with
   samples (`PlanGoal`).

   Intra modes predict from the samples around a block, which are not decoded yet. `ModePass`
   (`modes.comp`, planned by `trial.rs`) therefore takes samples that are close to them. In inter
   frames these are those of the source. For key frames it first decodes the picture roughly, with DC
   prediction of 32x32 blocks: all blocks in one step, next to the source. This is much better than the
   source, and all blocks of the plan can then be compared at the same time. For each block that may be
   worth intra modes it compares all 61 luma modes, and for chroma the mode of luma with the prediction
   from luma. The CPU gets the best four modes, and with them the costs for up to two ways to
   divide a square, and compares these next to the samples that it has really
   decoded, with the exact costs.
3. `recon.rs` transforms and quantizes. Blocks with intra modes try the DCT and the three other types
   of transforms that are most likely for the mode, and others all of their types. The two that
   seem best by a simple sum over their coefficients get levels. Each level is the one with the least cost, by a table of
   bits that was measured with streams of this encoder. The squared errors of chroma count more,
   because its quantizer is finer.
4. `coder.rs` and `TileSymbols` in the bitstream crate turn the decisions into symbols. The tile parser of
   the decoder runs on these to find their contexts, while an arithmetic encoder writes them
   (`tile_writer.rs`, `symbol_writer.rs`).
5. `filters.rs` tries strengths of CDEF for the whole frame, and keeps the best ones. With a GPU,
   these trials run on it. Deblocking has its normal strength.
6. The next frames refer to the filtered samples. The CPU decoder only follows the headers and the
   motion of the frame.

The host and the device share memory where they can: pictures are written to where the device reads
them if the host can write there, and results are read where the device wrote them.

Used of AV2: all angles and smooth modes of intra prediction with edge filters and IBP, chroma
from luma of all kinds, a quantizer of its own for chroma, CDFs from the last frame, up
to 5 reference frames, compound prediction by averages, TIP frames and blocks, warps (those of
neighbors, or with two or four new parameters), vectors of 1/4 or 1/8 sample with candidates from
the motion of the references, transforms with 4 to 64 samples (DCT
and both directions of the ADST, with a secondary transform for intra blocks), deblocking, and CDEF
with one strength per frame. The sequence turns all other tools off.

`ForwardPass` in `crates/av2-gpu`, the forward DCT and quantization on the GPU, has the scale
that the decoder expects, but the encoder does not use it yet.

## Quality

Measured on 2026-12-31 with three parts of the film Tears of Steel (`q` 80 to 200, no
frames ahead of time for both). The numbers say how much more data than AVM v1.0.0
(`avmenc --cpu-used=9 --end-usage=q --lag-in-frames=0`) is needed for the same PSNR, over the
range that both reach. The clips are small and short, because this build of AVM has no SIMD.

| 320x192, 6 frames | luma | chroma |
| --- | --- | --- |
| a | -15% | -34% |
| b | -18% | -4% |
| c | -20% | -12% |

With `--cpu-used=5` AVM itself needs about 1% less luma data than with 9, and with 2 about 12%
less for luma and 14% less for chroma.

With pictures ahead of time both are about the same: with `--lag-in-frames=19` against groups of 16,
25 frames of the parts b and c of the film take 3% more luma data, part d 4% less (0.3% more on
average), and all of them on average 5% less chroma data than AVM with `--cpu-used=9`. Before
the blocks with more than two parts, single key frames (5 pictures of the film) took 4% more for
luma and 22% less for chroma.

Earlier versions of this encoder had a wrong scale of the forward transform, which limited
luma to about 34 dB on key frames of the same film.

## Speed

With `AV2_ENC_GPU=1` on a Radeon 7900 XT and 12 CPU threads, on 2026-12-31: 33 pictures of the
same film with 1920x856 samples (`q` 140, groups of 8) take 9.2 seconds, or 3.6 pictures per
second, and 1.9 GB of memory. The CPU still does most of the work after the plan of the GPU, but
about half of its threads are idle on average.

Then the plans became cheaper: the fixed half of a pair is predicted once, first steps of the vector
search look at half of the samples of large areas, warps take one round and only the best
reference, and inter frames have fewer intra modes. On a Radeon 780M (integrated, power profile
`low-power`), 17 pictures of 1920x1080 samples (`q` 150, groups of 16, with the key frame):

| Clip | Before | After | Data at the same luma PSNR |
|---|---|---|---|
| cartoon 1 | 49.8 s | 18.6 s | +1.7% |
| cartoon 2 | 101.2 s | 22.9 s | -1.2% |
| film | 93.7 s | 26.0 s | +0.8% |

These are single runs. "Before" already has its plans in many short submissions, since Linux resets
queues of AMD devices whose commands take too long (after about two seconds), and the encoder failed
there without them. `PlanPass` therefore limits the workgroups of a submission.

After that, the dense search compares every fourth row, parts of an area skip the references that
cost more than twice the best one in the whole, the last steps of the search look at four vectors
instead of eight, and warps need an error that is worth 20 bits. The device needs about a quarter less
time for an inter frame, and the clips above 10 to 15% less in total with the key frame, for -0.6 to
+0.5% data.

Then the plans got lists of what is worth a workgroup, small areas share workgroups, the search does
not try vectors again that it knows, and warps keep the sums of the best model instead of measuring
it again. The device needs 240 instead of 370 ms for the plan of an inter frame on the 780M, and the
clips above with the key frame:

| Clip | Before | After | Data at the same luma PSNR |
|---|---|---|---|
| cartoon 1 | 17.6 s | 14.5 s | +0.9% |
| cartoon 2 | 20.4 s | 14.3 s | +1.0% |
| film | 24.9 s | 20.0 s | 0.0% |

With `q` 130 these took 0.2 to 0.6% more data. The three clips at the same time, 33 pictures each:
2.0 instead of 1.5 pictures per second.

With a faster GPU, the CPU is the limit. It now relies more on the plan: the best kind of motion and
the best way to divide an area without intra modes, warps as the device fitted them, two instead of
four trials, and other transform types than DCTs only for the best vector. An inter frame needs 9.9
instead of 17.9 billion instructions of the CPU (the average of the three clips), for 1.0 to 2.6% more
data. That is 7.1 billion
since searches for the state of a superblock only look at its neighbours, the device searches all references of
a picture at once, and the CPU tries fewer angles after a plan (0.4% more data). Count instructions (`perf stat -e instructions:u`) to compare such changes: times of the CPU vary
by 10% and more with its clock. The streams are the same each time, also when several encoders run.

The device then took 231 ms for an inter frame. A smaller dense search, every other row in the wider one, and only
DC and smooth prediction of chroma in the plans of inter frames make that 215 ms, for 0.2% more data.

Then (2027-01-01) the shaders themselves became faster. An inter frame needs 160 to 170 instead of
320 ms of the same device (two cartoons and a film, `AV2_ENC_FRAMES=1`), and three files at the same
time 4.7 instead of 3.3 pictures per second, for 0.5 to 0.8% more data:

- Samples of 8 bits are bytes on the device, and the horizontal filters are integer dot products of
  four bytes, which Vulkan 1.3 always has (`plan.glsl`).
- The costs of coefficients stop at the last level that is not 0, and blocks with so little energy
  that they cannot have a level get no transform. Neither changes the result.
- Warps add up the products of gradients for each unit of 4x4 samples, and multiply these with the
  position of the unit.
- `cdef_trials.comp` tries all strengths of CDEF at once, in some of the 8x8 blocks, and only adds up
  the errors. Before, each strength filtered and compared the whole picture.
- The first search compares squared errors of bytes: in the small picture, and then around the best
  vector of that and around no movement in the whole one.
- Only squares search with large steps. Other areas start from the vectors of those around them.
- The last steps to quarters and eighths of a sample are one vector, where a parabola through the
  errors around the best one has its minimum. This saves another 7 to 10 ms for 0.02% more data.
- Intra modes of inter frames start with DC. The others follow where that is not much too expensive.

What did not help: skipping the areas that are no squares where a square and its quarters have very
different costs. This only works for 3 to 5% of the samples at 0.2% more data, because the
differences are small in real pictures. Fewer rounds of the search with large steps save 15 ms, but
take 1.2% more data in groups of 16, and only tests with at least 17 pictures show that.

One file alone does not keep the device busy, because the CPU and the device wait for each other. So
`av2enc` encodes several files at the same time if they have commas between them, with one device for
all. Use that instead of several processes. With one output it gets the streams of all files one after
another. Each begins with a key frame, so cut a long video every 240 pictures, where it gets a key
frame anyway, and encode the parts together (they can be pipes). `AV2_ENC_JOBS` are at work at once.
Five are 21% faster than three on the 780M, whose load goes from 86 to 98%, and eight are no faster
than five. Five together need up to 11 GB, with what the device shares with the host. `AV2_ENC_TRACE=1` prints how long each stage takes.

With all changes up to here, the 780M encodes five parts of cartoons and a film at the same time with
9.6 pictures per second (1316 pictures of 1920x1080 samples, a key frame every 240), at a limit of
about 30 W for the whole chip.

These changes leave work out where its result hardly ever matters. Together they bring the device
from 152 to 81 ms for an inter frame of the 780M, for about 1.2% more data:

- Inter frames have no areas for partitions into four parts, and for three parts only in squares of up
  to 32x32. This is a third of the time of the device, for 0.6% more data. Key frames have none either,
  and compare up to 2 instead of 4 ways for squares of 16, and 3 instead of 8 for larger ones. Their
  trials take 1.2 instead of 2.7 s for the same data.
- Of the best two references and the interpolation, only those whose sums of transformed differences
  are within 5% of the least get costs, and only kinds within 10% of the least cost get chroma.
- CDEF is tried in one of eight blocks instead of one of four.
- The costs of the best simple motion and of DC come first. Pairs and warps are only searched where
  that motion costs less than 1.2 times DC, and other intra modes only where DC itself is good enough.
- Three deblocking strengths are as good as six.
- The plan, cost and trial shaders ask for subgroups of 32, which are faster for them on AMD devices.

Where the device finds intra modes as good as motion, the encoder does not try motion any more: nine of
ten such areas ended with intra modes anyway. The CPU needs 11% fewer cycles, for 0.2% more data.

Not worth it (1% of data should buy 17% of speed): fewer intra modes or transform types on the CPU,
fewer ways to divide an area, and no search in the second reference.

The CPU needs 3.4 instead of 4.0 billion cycles for an inter frame since the inverse transform,
chroma from luma and directional prediction work with whole rows of 32-bit values, and motion
candidates are compared as samples. The streams are the same. Another sixth went away in the work for
whole pictures: the noise filter adds up integer differences in bands of rows, parts of the
interpolation that move together are predicted together, the results of a plan are read where the
device wrote them, and a frame that only shows the interpolation is not decoded if that of the
blocks is much worse than the coded frame. This takes no more data.

Two minutes of a real episode (H.264 with 1920x1080 samples, a cut about every 60 pictures, 2880
pictures through pipes) take 338 s with `q` 150: 8.5 pictures per second. The stream has 25.7 instead of
86.4 MB, with a luma PSNR of 42.7 dB, a VMAF of 95.7, and 35.6 dB for the worst picture.

In the end, the power of the chip is the limit: with five parts at the same time and 30 W, the 780M
runs at 1.5 of its 2.7 GHz, because the cores of the CPU need their share. So less work for either
of them makes the encoder faster, and a higher limit does too. Looking at only half of the blocks in
`importance.rs` is not worth it: 2% fewer cycles of the CPU for 0.4% more data. Neither are fewer rows
in the wide search, a quarter of the samples in the vector search of large areas, and no intra modes
in areas above 32x32 (1.4% more data).

Then key frames became cheaper. Where scenes change every two seconds, they took half of the time of
the device. The trials of a key frame now wait for blocks instead of whole superblocks, which needs fewer
steps, compare two instead of ten ways to predict chroma, and put up to 8 small blocks into a
workgroup. The first round looks at 5 instead of 13 modes for its estimates, and tries only one. 20 key
frames of different scenes take 17.5 instead of 30.3 s with the 780M, for 0.5% more data of theirs, and
240 pictures with four cuts 30.7 instead of 36.2 s for 0.2% more. Fewer angles (every second one, and then
those next to the best) save 8% of the time of a key frame for 0.9% of its data, which is not worth it.
Neither are sums of transformed differences instead of costs: the prediction takes most of the time.

### Without waves

On 2027-01-01 more of the work moved to the device, and what made it wait went away. Two minutes of an
episode as above (2917 pictures, `q` 150, five parts of 240 pictures at the same time, 780M in the
power profile `low-power`):

| | Time | Pictures per second | Data | Luma PSNR |
|---|---|---|---|---|
| before | 274 s | 10.7 | 25.90 MB | 42.78 dB |
| after | 174 s | 16.7 | 26.32 MB | 42.74 dB |

Five different clips with 49 pictures each: 11.6 instead of 7.5 pictures per second, for 1.6% more data
at the same PSNR on average (0.7% to 2.6%). The host needs 2.6 instead of 4.5 billion instructions for
an inter frame. What did this, in the order of the gain:

- The trials of intra modes do not wait for decoded neighbors any more. Before, blocks
  became ready in hundreds of steps, each too small to fill the device, and it decoded all ways of a
  key frame. Modes that are compared next to a rough picture are as good, because the CPU compares the
  best four again. 20 key frames take 7.2 instead of 17.5 s. This is cheap enough for inter frames,
  where the CPU does not search intra modes on its own any more.
- `importance.rs` and `denoise.rs` were a fifth of the work of the CPU.
- The dense search is a part of the plan instead of a pass of its own, which copied all references
  again for each frame.
- The normal strength of deblocking instead of the best of three: 3 ms of the device for each frame,
  for less than 0.1% of data.
- Two instead of all types of transforms get levels (0.25% more data), and half of the secondary ones
  are compared (0.2%). Both were 18% of the instructions.
- Frames do not wait for others that nobody refers to, and key frames for none. This matters for
  one file alone: 15.6 instead of 12.5 pictures per second.
- Each superblock copied the four superblocks around it, but only needs their edges.

Not worth it: decoded neighbors also in inter frames, fewer angles of intra modes (2.5% more data on key
frames), only vectors that the plan wants, fewer starts or rounds of the vector search, fewer candidates in the small
pictures, lower limits for warps and pairs, more than five files at once.

### Still areas and cheaper shaders

Later on 2027-01-01, on the same device with the same power (`low-power`, 30 W for the whole chip):

| | Before | After | Data | Luma PSNR |
|---|---|---|---|---|
| episode as above, 2917 pictures | 16.7 | 27.7 pictures per second | +0.4% | -0.03 dB |
| five clips of 33 pictures with their key frames | 14.2 | 24.3 | +0.2% | |
| film with much grain, 33 pictures, `q` 130, one file | 2.3 | 4.0 | -0.5% | 0.00 dB |

- Still superblocks, see above. They help cartoons, and hardly a film with grain.
- One way to divide a whole superblock, and two instead of three for smaller squares. This is 20 and
  7% faster, for 0.5 and 0.3% more data.
- `modes.comp` takes 32 instead of 88 ms for a key frame. It predicts whole rows or columns instead
  of finding the place of each sample, and has the sums for DC, smooth and angular modes in
  common. Divisions of integers and large shared memory are slow on this device: shifts, products with
  reciprocals and levels that are packed as bytes do the same.
- The filters for eighths of a sample have only 6 taps that are not 0. So a block needs 5 rows more
  than its own and not 7, and three instead of four words of each.

The device has work for about 80% of the time. More passes, files, frames in flight, or threads do not
change that, and neither do fewer: six threads are as fast as 16. What the chip may draw is
fixed, so only less work makes this faster.

Not worth it: leaving out ways to divide an area after a sum of transformed differences (46% more data) or
after the costs of simple motion (0.4 to 0.7% for 4% of speed), every second angle of inter frames
(0.9%), one type of transform (1.0%), a first round with fast DCTs (0.3 to 1.0%, no faster), and no
trials of CDEF for frames that no other refers to (0.2%, no faster).

### Less work of the host

Then only the CPU got less to do. The stream has the same quality. Both machines encode an episode as
above in parts of 240 pictures through pipes:

| | Before | After | Data | Luma PSNR |
|---|---|---|---|---|
| 780M, `low-power`, 2917 pictures, 5 parts at once | 27.9 | 31.5 pictures per second | -0.1% | -0.01 dB |
| Ryzen 7 5700X and Radeon RX 6700 XT, 2400 pictures, 12 at once | 46.2 | 57.5 | -0.1% | |

The second machine had 32.4 before "Still areas". It has 53.5 with 5 parts at once, which need 6.5 instead of 13.7 GB.
The CPU needs a fifth fewer cycles. What did this:

- The state of a superblock (samples, modes, candidates of vectors) is made from the edges of its four neighbors.
  Before, it was a copy of the state of a neighbor with everything that this had seen.
- Nothing is predicted or coded twice: a trial keeps its prediction and its levels for the final block.
- `plan_least.comp` finds the least costs of each area on the device. The host read all costs for that.
- No copies between the memory of the host and that of the device where one buffer does for both, no buffers
  that are cleared before they are filled, and no second upload of the same picture.
- `fixed_cells` compares a part of the samples.
- Three types of transforms besides the DCT for intra blocks: 3% fewer instructions for the same data.

Not worth it: huge pages, other thresholds of the allocator, fewer threads, bands of other sizes (2% of the
time of the CPU at most, mostly nothing), AVX-512, link time optimization and profiles for the compiler (the same
or slower), fewer intra modes on the CPU (two instead of four take 17% fewer instructions, but 0.7% more data), and the
second trial of motion only where it is close.

Vectors and skipped blocks of the H.264 file as hints: the search for vectors has become so cheap that they have
nothing to save. With no wide search at all, an inter frame takes 1 of 41 ms less on the 780M. That is the most that perfect
vectors could bring, and bad ones took 6% more data. Decoding H.264 and the pipe are 3% of the CPU.

The final choice of blocks on the device: what is left for the CPU are mostly small blocks with intra modes, which are a tenth of the
samples of inter frames, and need the decoded samples of their neighbors. The device can only rank their modes. If it knew
the best two of the four with all types of transforms (tried with the exact samples on the host), this would take
0.2% more data, for about 15% less work of the CPU. But the device has no time for that: it is busy for 90% of the
time on the 780M, and for 77% on the RX 6700 XT, which could not do more than 75 pictures per second now. Both are in balance
with the CPU, so moving work from one to the other brings little. Only less work for both does.

## What is missing

- transforms with an identity, and transform partitions
- blocks with sides of 4 samples, and separate blocks for chroma
- warps that are fitted to neighbors or continue them, and compound types other than averages
- no gain in the comparison with AVM: brightness of blocks from their neighbors (BAWP), and data
  driven transforms (DDT)
- on the GPU: the final choice and the quantization of blocks, which depend on those before them (see "Less work of the
  host" for why)
- not tried here yet: superblocks of 128x128 samples (with AVM at 320x192 they made one of three
  clips better, one worse, and one the same), and palettes for screen recordings
- speed: without a GPU, a 320x192 picture takes about a second of CPU time

## Tests

`cargo test --release -p av2-encoder` compares the reconstruction of the encoder with that of
the decoder, sample by sample, for sizes that are no multiple of a superblock, 8 and 10 bits,
and the whole range of quantizers. To compare with AVM, build it with
`-DENABLE_EXAMPLES=1 -DAVM_TARGET_CPU=generic -DCONFIG_TENSORFLOW_LITE=0
-DCONFIG_ML_PART_SPLIT=0 -DCONFIG_DIP_EXT_PRUNING=0`, and decode the stream with
`avmdec --rawvideo -o out.yuv out.obu`.
