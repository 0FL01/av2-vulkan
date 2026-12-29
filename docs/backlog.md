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
   HORZ/VERT partitions in the key-frame search, the default search offers inter
   HORZ/VERT partitions (`AV2_INTER_RECT`) and the extra luma tx partitions
   (`AV2_TX_PART`), and the RDO now uses a real rate model: bits estimated from the
   default CDFs (coefficient set by qp, contexts approximated) times a lambda from
   AVM's own rdmult formula (`rdmult/2048` SSE per bit, qp-scaled) — `AV2_RD_MODEL=0`
   plus `AV2_FULL_CANDIDATES=3;AV2_FULL_CANDIDATES_LOSSY=5` reproduces the
   pre-model default byte-for-byte; `AV2_RD_SCALE` multiplies the lambda (default 1.0)
   or the legacy per-symbol costs. 8 luma candidates are fully evaluated per block
   (default; `AV2_FULL_CANDIDATES*`). Effects (table in docs/encoder.md): tex256
   qp64 and noise2f qp220/255 dominate the old default, gen512 qp64 +3.7 dB for
   2.4x bits; at qp220/255 sizes now match AVM almost exactly (tex256 61 B vs AVM
   59 B) but PSNR does not — the remaining gap is intra prediction/search depth
   (prediction-only is ~17 dB on gen512 vs AVM's ~33 dB), not the rate model. AVM
   full RDO is still stronger per bit (gen512 at AVM qp220: 548 B at 34.3 dB vs our
   1558 B at 19.4 dB). Remaining ideas: more intra modes/angles (wide angles) and
   deeper partitions at high qp where they win under the real lambda, non-DCT tx
   types for small blocks, CfL/palette/warp where they win. Quarter-pel MVs
   (`AV2_MV_PRECISION=5`) measured slightly worse per bit than the half-pel default
   and stay opt-in. Gate every change on bit-identical streams + AVM SHA-256
   equality.

   Findings from a validated default-off experiment bundle (kept unpushed): opt-in
   AV2_FWD_CALIB=1 fixes a forward-transform scale bug (levels were 2-8x off at small
   tx sizes) and closes tex256 qp220 on quality (199 B @ 27.08 dB vs AVM 59 B @
   27.17 dB) but costs PSNR on smooth multi-SB gen512, so it is not default;
   AV2_WIDE_ANGLE=1, AV2_TX_TYPES=1, AV2_MV_RDO=1 are also validated opt-in.
   Headline remaining gap is gen512 high qp (AVM qp220 10f: 635 B @ 34.36 dB vs our
   2616 B @ 31.65 dB); leading root cause is cross-superblock intra prediction using
   the unfiltered reconstruction while the decoder loop-filters between superblocks.
   Next lever: model/apply the loop filter in the encoder cross-SB prediction, then
   wider high-qp candidate search under AV2_RD_MODEL=1.
