# Backlog

Ordered by current plan.

1. **Decoder: `av2-gpu` motion-wait chain.** PARTIAL: `1a9901c` defaults
   `AV2_MOTION_THREADS=2`, cutting the reported tears1080 motion wait from ~28 ms to
   ~18 ms with fps unchanged (`av2-gpu` tests/clippy pass). Still open: the structural
   share→derive→refine→readback chain is not removed — `project_motion` still blocks
   until a reference slice's refined MVs are shared after the GPU refine readback.
   Remaining attack: host-available reference samples and/or CPU refined-MV computation
   implemented on current `main` (the old `AV2_MOTION_HOST` prototype conflicts with the
   landed SSE2/format commits and measured neutral on the loaded dev PC). Validate with
   `av2-decoder` AVM hash tests, `cargo test --release -p av2-gpu --tests`,
   `av2dec`-vs-`avmdec` SHA-256, and interleaved `tears1080` `thr` benches before
   enabling anything by default.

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
