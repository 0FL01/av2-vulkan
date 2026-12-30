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
   acquisition (`bcef2e8`, dropping per-frame `device` wait to ~0.1 ms), plus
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

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** PARTIAL: at the fastest
   setting of AVM, luma needs 6 to 13% more data and chroma 48 to 92% on small parts of a
   film. Numbers and the next steps are in docs/encoder.md.

3. **FFmpeg integration & real-world transcode test.** PARTIAL (decoder done):
   FFmpeg 7.1 builds and links against `libav2` via
   `contrib/ffmpeg-av2/build-ffmpeg.sh` + `ffmpeg-7.1-av2.patch` (adds
   `AV_CODEC_ID_AV2`, `AV02` IVF tags, `av2obu` demuxer, and `libav2dec.c`),
   verified bit-exact vs `av2dec`/`av2dec-gpu` on `coarse.obu` (CPU & GPU) and
   `clips/tears1080.obu` (33 shown frames on GPU with `-fps_mode passthrough`).
   Still open: add an FFI encoder API + `libav2enc.c` wrapper once encoder parity
   is ready, then transcode representative local movies to AV2 via FFmpeg with our
   codec to validate end-to-end encoding, muxing, and playback.

## Unexplained: driver resets on the Radeon 7900 XT

The device was lost three times in `shown_pictures_match_the_cpu_decoder` (25, 26 and 31 December
2026), at least twice while other GPU tests or programs ran. Alone, the test passes every time. Checked
without a result: no picture is freed while the device can still read it, and damaged streams
decode without a reset. GPU-assisted validation (layer 1.3.275) reports device addresses out of
bounds now and then; those are inside live buffers, so they are false alarms. Not checked: the
loop in `predict.comp` in which a workgroup waits for another one, with several devices at once.
