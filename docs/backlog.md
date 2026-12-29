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
   tile CDFs are on by default (25-39% fewer bits, bit-identical decode;
   `AV2_CDF_UPDATE=0` restores the old streams), `AV2_RECT_PART=1` opts into
   HORZ/VERT partitions in the key-frame search, and the default search now also
   offers inter HORZ/VERT partitions (`AV2_INTER_RECT`) and the extra luma tx
   partitions (`AV2_TX_PART`), with the per-symbol RD costs at scale 4
   (`AV2_RD_SCALE`). On the bench clips that is 91-95% smaller at +2 to +8 dB on
   gen512 qp220/255 and 76-82% smaller at +1.8 to +5.8 dB on tex256 qp220/255
   (table in docs/encoder.md); `AV2_TX_PART=0;AV2_INTER_RECT=0;AV2_RD_SCALE=1`
   reproduces the previous default byte-for-byte. `av2enc` is still a simple RDO
   and AVM full RDO is stronger per bit (gen512 at AVM qp220: 548 B at 34.3 dB vs
   our 2616 B at 31.6 dB). Remaining ideas: a real rate model (CDF-estimated bits
   and a quantizer-derived lambda instead of fixed SSE-per-symbol costs), more
   intra modes/angles and non-DCT tx types for small blocks, CfL/palette/warp where
   they win. Quarter-pel MVs (`AV2_MV_PRECISION=5`) measured slightly worse per
   bit than the half-pel default and stay opt-in. Gate every change on
   bit-identical streams + AVM SHA-256 equality.
