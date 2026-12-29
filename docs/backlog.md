# Backlog

Ordered by current plan.

1. **Decoder: `av2-gpu` motion-wait chain.** The ~26 ms/frame wait on `tears1080`
   comes from `project_motion` blocking until a reference slice's refined MVs are
   shared, which today happens after the GPU refine readback. Planned attack:
   host-available reference samples and/or CPU refined-MV computation
   (`AV2_MOTION_HOST` prototype exists unpushed in a worktree; bit-exact but neutral
   on the loaded dev PC). Validate with `av2-decoder` AVM hash tests,
   `cargo test --release -p av2-gpu --tests`, `av2dec`-vs-`avmdec` SHA-256, and
   interleaved `tears1080` `thr` benches before enabling anything by default.

2. **Encoder: reach at least parity with AVM `avmenc` per bit.** Current `av2enc` is a
   deliberately simple RDO (key + inter, ME, per-block lossless at qp >= 128) and is
   bit-exact under `av2dec`/`avmdec`, but AVM full RDO is much stronger per bit,
   especially on noise-like/high-qp content (docs/encoder.md has the comparison).
   Ideas: stronger partition/MV RDO, better rate models, CfL/palette/warp where
   useful, and only then opt-in quarter-pel MVs (`AV2_MV_PRECISION=5`) if they win
   on the RD curve. Gate every change on bit-identical streams + AVM SHA-256 equality.
