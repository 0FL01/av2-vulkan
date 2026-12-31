# Encoder

`av2enc` encodes a Y4M file with 4:2:0 chroma and 8 or 10 bits, of any size:

    cargo run --release --bin av2enc -- in.y4m out.obu <q> [frames] [key frame interval]

`q` is base_q_idx of the inter frames: 1 to 255, or 303 with 10 bits. 24 more double the
distance between levels. Without an interval, only the first frame is a key frame. The
library has the same as `Encoder` in `crates/av2-encoder`.

## How it works

The stages are made for a device that works on many blocks at the same time. Most of them
still run on the CPU, with one task per superblock.

1. `motion.rs` interpolates the last frame at all quarter sample positions, and finds two
   vectors for each superblock: the best of a dense search within 16 samples, and that of a
   wider search in pictures with a quarter of the width and height. With `AV2_ENC_GPU=1` the
   dense search runs on the GPU (`MotionPass`); the stream is the same.
2. `analysis.rs` divides each superblock into blocks of 64x64 to 8x8 samples, by halves in
   both directions, and chooses intra modes or a motion vector. Intra prediction uses the
   source instead of decoded samples, so that superblocks do not depend on each other.
   Costs are squared errors plus an estimate of the bits. Inter frames get two passes: in the
   second one, blocks can take over the vectors that the first found around each superblock.
3. `recon.rs` goes through the blocks in order, predicts them from decoded samples, quantizes
   the residual, and chooses how to code each motion vector now that its neighbors are known.
   Each level is the one with the least cost, by a table of bits that was measured with streams
   of this encoder. The squared errors of chroma count more, because its quantizer is finer.
4. `TileSymbols` in the bitstream crate turns the decisions into symbols. The tile parser of
   the decoder runs on these to find their contexts, while an arithmetic encoder writes them
   (`tile_writer.rs`, `symbol_writer.rs`).
5. The CPU decoder decodes the frame, and the next one refers to its output.

Used of AV2: all angles and smooth modes of intra prediction with edge filters and IBP, chroma
from luma of all kinds, a quantizer of its own for chroma, CDFs from the last frame, one
reference frame, vectors of 1/4 sample, transforms with 4 to 64 samples (DCT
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
| a | -2% | -24% |
| b | -6% | -1% |
| c | -9% | -6% |

With `--cpu-used=5` AVM itself needs about 1% less luma data than with 9, and with 2 about 12%
less for luma and 14% less for chroma. So this encoder is between those two.

Earlier versions of this encoder had a wrong scale of the forward transform, which limited
luma to about 34 dB on key frames of the same film.

## What is missing

- transforms with an identity, and transform partitions
- blocks with three or four parts, or with sides of 4 samples
- more reference frames, compound prediction, and warped motion
- the analysis and the reconstruction on the GPU

## Tests

`cargo test --release -p av2-encoder` compares the reconstruction of the encoder with that of
the decoder, sample by sample, for sizes that are no multiple of a superblock, 8 and 10 bits,
and the whole range of quantizers. To compare with AVM, build it with
`-DENABLE_EXAMPLES=1 -DAVM_TARGET_CPU=generic -DCONFIG_TENSORFLOW_LITE=0
-DCONFIG_ML_PART_SPLIT=0 -DCONFIG_DIP_EXT_PRUNING=0`, and decode the stream with
`avmdec --rawvideo -o out.yuv out.obu`.
