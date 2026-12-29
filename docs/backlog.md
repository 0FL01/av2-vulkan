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

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** Current `av2enc` is a
   deliberately simple RDO (key + inter, ME, per-block lossless at qp >= 128) and is
   bit-exact under `av2dec`/`avmdec`, but AVM full RDO is much stronger per bit,
   especially on noise-like/high-qp content (docs/encoder.md has the comparison).
   Ideas: stronger partition/MV RDO, better rate models, CfL/palette/warp where
   useful, and only then opt-in quarter-pel MVs (`AV2_MV_PRECISION=5`) if they win
   on the RD curve. Gate every change on bit-identical streams + AVM SHA-256 equality.
