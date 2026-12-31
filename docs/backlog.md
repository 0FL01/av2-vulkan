# Backlog

Ordered by current plan.

1. **Decoder: `av2-gpu` motion-wait chain.** PARTIAL: `1a9901c` defaults
   `AV2_MOTION_THREADS=2`, cutting the reported tears1080 motion wait from ~28 ms to
   ~18 ms with fps unchanged (`av2-gpu` tests/clippy pass). Still open: the structural
   share→derive→refine→readback chain is not removed by default.

   Findings from a validated default-off `AV2_MOTION_HOST=1` prototype (unpushed in a
   worktree): it really breaks the chain — 0 `SaveTask` GPU readbacks, 118/118 tears1080
   slices host-shared, 59 streams bit-exact across `av2dec`/`avmdec`/GPU/GPU-host — but on
   the idle RX 7900 XT the inline CPU refine/optical-flow is far slower than the GPU path:
   `thr tears1080` default motion-wait median ~23.3 ms / ~460 fps vs host ~897 ms / ~12 fps.
   So keep `AV2_MOTION_HOST` off and unpushed. The earlier "neutral" prototype numbers were
   an artifact: its env gate used `env_usize(...).max(1)`, i.e. always on, plus a loaded PC.
   Remaining ideas if revisited: run CPU refine on the saver threads instead of inline in
   `MotionWorker`, growable/partial row copies in the host cache, and an
   `AV2_MOTION_HOST=1` regression test over `tests/data/inter`. Only enable when the GPU is
   the bottleneck, after interleaved `tears1080` `thr` benches.

   Update (2026-12-30): `bench_decode` on `clips/tears1080.obu` (RX 7900 XT) shows GPU
   compute is ~1.0 ms/frame on typical inter frames, while CPU `motion` (~1.8–3.0 ms),
   `prep` (~0.9–1.7 ms; ~17 ms on key frames), and `save` (~0.4–0.9 ms) drive the wait
   chain. Landed: wait-any timeline semaphore `Savers` (1 waiter + up to 4 workers instead
   of 8 blocking FIFO threads), zero-copy `RwLock<Option<Buffer>>` `RefinedMotion`,
   narrowed `SHADER_WRITE -> HOST_READ` barriers, thread-local `SampledField` scratch +
   unrolled 2×2 `Band::fill_gaps` in `motion/field.rs`, stack-allocated `SmallBank` in
   `motion/mod.rs`, and single-pass `all_band_blends` + dense `BlendedSet` bitset in
   `frame.rs`/`predict.rs`. All 34 `tears1080` frames match the CPU decoder; single-frame
   `bench_decode` `call` time dropped across most inter frames (e.g. 11.09→5.32 ms on
   frame 3, 8.76→4.03 ms on frame 10, 10.88→4.12 ms on frame 14, 8.51→5.45 ms on frame 27).
   Next lever if pursued further: decouple motion-wait from `Slot` ownership so frames
   waiting on earlier frames' motion do not hold GPU slots idle.

   Update 2 (2026-12-30): landed slice-0 motion pre-projection before GPU slot
   acquisition (`bcef2e8`, undone on 31 December: frames started later, which made 1080p
   9 to 24% slower on the 7900 XT), plus
   CPU-prep optimizations in `predict.rs` (pre-allocated dependency vectors, 4×4
   `Writers::write` fast path, hoisted `row_start` in `Writers::find`, single-pass
   `Blocks::runs`, per-band piece grouping), `filters.rs` (deduplicated/clamped
   deblocking threshold tables and pre-allocated `side`), and `frame.rs` (skip
   `all_band_blends` on key frames without intrabc). `bench_decode` on
   `clips/tears1080.obu` (all 34 frames match CPU): key-frame `prep` 16.67→16.04 ms;
   inter-frame `prep` trimmed across the clip (e.g. frame 2 1.35→1.22, frame 11
   1.24→1.08, frame 12 1.11→0.83, frame 20 1.66→1.20 ms).

   Update 3 (2026-12-30): stack-allocated `Stack::derived`/`singles` in
   `motion/stack.rs` and `warp_samples` in `motion/mod.rs`, and added fixed-tap
   `Levels::sum_fixed<const N: usize>` in `tile_data/coefs.rs` (`29c6106`).
   `bench_decode` (RX 7900 XT, all frames match CPU):
   `clips/tears1080.obu` 471.2 fps on-device / 485.8 fps to host (`device` wait
   0.1 ms); `clips/tears4k.obu` baseline 153.8 / 137.4 fps → 148.6 / 153.0 fps
   (`device` wait 0.2 ms; inter `parse` e.g. frame 6 1.9→1.4, frame 12 3.0→1.9,
   frame 14 2.0→1.5 ms).

   Update 4 (2026-12-30): in `predict.rs`, added leading-zero `Dependencies::ends`,
   fused `Dependencies::add_tx` (avoiding `self.around` copies), specialized
   `find_row`/`find_col` fast paths in `Writers::find`, and hoisted `my_run` in
   `Blocks::runs`; in `frame.rs`, overlapped key-frame `FilterInput::new` with
   `PredictInput::new` via `context.team.scope`. `bench_decode` (all 34
   `tears1080` and 18 `tears4k` frames match CPU): key-frame `prep` dropped
   16.04→14.39 ms on `clips/tears1080.obu` (under shared-PC load: 362.3/376.4 fps
   1080p, 124.9/132.9 fps 4K).

   **Remaining decoder GPU migration roadmap:**
   - **Temporal motion-field projection & MV storage (`motion` + `save`):** move
     the 8×8 projection (`motion/field.rs`) and refined-MV storage onto Vulkan
     compute / keep MV fields resident in VRAM to break the CPU↔GPU motion-wait
     ping-pong (~1.5–2.7 ms `motion` + ~0.5–0.8 ms `save` at 1080p; ~6–8 ms +
     ~2–3 ms at 4K).
   - **In-loop filter edge/parameter prep (`FilterInput`):** generate per-edge
     deblocking levels and filter masks directly on the GPU from compact parsed
     block records to trim CPU `prep`.

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** PARTIAL: at the fastest
   setting of AVM without lookahead, luma needs 15 to 20% less data and chroma 4 to 34% less on
   small parts of a film. With lookahead, AVM's fastest setting is still 6% ahead for luma, and 12% behind for chroma. Numbers and the next steps are in docs/encoder.md.

3. **FFmpeg integration & real-world transcode test.** DONE:
   FFmpeg 7.1 builds and links against `libav2` via
   `contrib/ffmpeg-av2/build-ffmpeg.sh` + `ffmpeg-7.1-av2.patch` (adds
   `AV_CODEC_ID_AV2`, `AV02` IVF tags, Temporal-Unit-framed `av2obu` demuxer,
   `av2obu` muxer, zero-copy `AVBufferRef` + packed 8-bit `libav2dec.c`, and
   `libav2enc.c` wrapping `av2-ffi`'s `av2_encoder_*` API). Verified bit-exact
   vs `av2dec`/`av2dec-gpu` on `coarse.obu` (CPU & GPU), `10bit.obu` (CPU & GPU),
   `clips/tears1080.obu` (33 shown frames + remuxed `AV02` IVF), and 3
   representative transcoded clips (H.264 1080p edge-padded `1920x800→1920x832`
   to `.ivf`, HEVC 10-bit 4K HDR scaled to `1280x576` to `.ivf`, and animated
   HEVC 10-bit 1080p scaled to `1280x704` to `.obu`; all 3 decode bit-exact
   across FFmpeg GPU, FFmpeg CPU, and `av2dec-gpu`). Those clips came from the
   encoder that `main` had before 31 December. The combined one passed the same check with
   two small clips (contrib/ffmpeg-av2/README.md); real films are still to do, and so are
   10 bits in the C encoder API and an AV2 parser for keyframe flags in IVF.

## Unexplained: driver resets on the Radeon 7900 XT

The device was lost three times in `shown_pictures_match_the_cpu_decoder` (25, 26 and 31 December
2026), at least twice while other GPU tests or programs ran. Alone, the test passes every time. Checked
without a result: no picture is freed while the device can still read it, and damaged streams
decode without a reset. GPU-assisted validation (layer 1.3.275) reports device addresses out of
bounds now and then; those are inside live buffers, so they are false alarms. Not checked: the
loop in `predict.comp` in which a workgroup waits for another one, with several devices at once.
