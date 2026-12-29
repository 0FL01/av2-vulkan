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

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** PARTIAL: adaptive
   tile CDFs are now on by default (25-39% fewer bits, bit-identical decode;
   `AV2_CDF_UPDATE=0` restores the old streams) and `AV2_RECT_PART=1` opts into
   HORZ/VERT partitions in the key-frame search (13x smaller at +6.9 dB on gen512
   qp220; see the table in docs/encoder.md). `av2enc` is still a simple RDO and AVM
   full RDO is stronger per bit, especially on noise-like/high-qp content. Ideas:
   inter rect partitions and stronger MV RDO, better rate models, CfL/palette/warp
   where useful. Quarter-pel MVs (`AV2_MV_PRECISION=5`) measured slightly worse
   per bit than the half-pel default and stay opt-in. Gate every change on
   bit-identical streams + AVM SHA-256 equality.
