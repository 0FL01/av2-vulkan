//! Compares the GPU forward transform and quantization with a scalar reference that
//! mirrors the encoder's CPU path. Needs a Vulkan device; a software driver such as
//! lavapipe is enough.
use av2_dsp::{testing::Rng, transform::Tx1d};
use av2_gpu::{Context, ForwardBlock, ForwardPass, AVERAGE_2X2, CODED, DCT_SHIFT};

/// round2() of the specification.
fn round2(v: i64, shift: u32) -> i32 {
    ((v + (1 << (shift - 1))) >> shift) as i32
}

/// Forward 1D DCT with the kernel table, transposed relative to the inverse.
fn forward_1d(x: &[i32], kernel: &[i8], shift: u32) -> Vec<i32> {
    let n = x.len();
    (0..n)
        .map(|i| {
            let sum: i64 = (0..n).map(|j| i64::from(x[j]) * i64::from(kernel[i * n + j])).sum();
            round2(sum, shift)
        })
        .collect()
}

/// The levels the encoder's CPU path computes for one block.
fn reference_levels(plane: &[u16], stride: usize, base: u32, b: &ForwardBlock, out: &mut [i32]) {
    let kernel = Tx1d::Dct.kernel(32).unwrap();
    let sample = |x: usize, y: usize| plane[base as usize + y * stride + x] as i32;
    let mut residual = vec![0i32; CODED];
    for cy in 0..32 {
        for cx in 0..32 {
            residual[cy * 32 + cx] = if b.flags & AVERAGE_2X2 != 0 {
                let s = |dx: usize, dy: usize| {
                    sample(b.bx as usize + 2 * cx + dx, b.by as usize + 2 * cy + dy) - b.pred
                };
                (s(0, 0) + s(1, 0) + s(0, 1) + s(1, 1) + 2) / 4
            } else {
                sample(b.bx as usize + cx, b.by as usize + cy) - b.pred
            };
        }
    }
    // Row pass, then column pass, like forward_dct() of the encoder.
    let rows: Vec<Vec<i32>> =
        residual.chunks(32).map(|row| forward_1d(row, kernel, DCT_SHIFT)).collect();
    for x in 0..32 {
        let column: Vec<i32> = rows.iter().map(|row| row[x]).collect();
        let column = forward_1d(&column, kernel, DCT_SHIFT);
        for (y, &c) in column.iter().enumerate() {
            let level = ((i64::from(c) << b.shift) + i64::from(b.q) / 2) / i64::from(b.q);
            out[y * 32 + x] = level.clamp(-i64::from(b.cap), i64::from(b.cap)) as i32;
        }
    }
}

#[test]
fn gpu_matches_scalar_model() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = ForwardPass::new(&context).unwrap();

    // Two planes in one buffer, with different strides.
    let stride0: usize = 130;
    let stride1: usize = 70;
    let base1 = (200 * stride0) as u32;
    let mut rng = Rng(11);
    let plane: Vec<u16> =
        (0..base1 as usize + 300 * stride1).map(|_| (rng.next_u32() & 0xff) as u16).collect();

    let mut blocks = Vec::new();
    let mut expected = vec![0i32; 0];
    let mut place = |b: ForwardBlock| {
        let dst = expected.len();
        expected.resize(dst + CODED, 0);
        let stride = if b.base == 0 { stride0 } else { stride1 };
        reference_levels(&plane, stride, b.base, &b, &mut expected[dst..]);
        ForwardBlock { dst: dst as u32, ..b }
    };
    // Plain 32x32 blocks in both planes, with various quantizers and predictions.
    for i in 0..6u32 {
        let (base, bx, by) = if i % 2 == 0 { (0, 0, i * 33) } else { (base1, 5, i * 17) };
        blocks.push(place(ForwardBlock {
            base,
            bx,
            by,
            stride: (if base == 0 { stride0 } else { stride1 }) as u32,
            dst: 0,
            pred: -40 + 30 * i as i32,
            q: 40 + 37 * i as i32,
            shift: 4,
            cap: 1000,
            flags: 0,
        }));
    }
    // 64x64 blocks that average 2x2 samples.
    for i in 0..4u32 {
        let (base, bx, by) = if i % 2 == 0 { (0, 64, i * 65) } else { (base1, 33, i * 40) };
        blocks.push(place(ForwardBlock {
            base,
            bx,
            by,
            stride: (if base == 0 { stride0 } else { stride1 }) as u32,
            dst: 0,
            pred: 128 - i as i32,
            q: 70,
            shift: 5,
            cap: 4096,
            flags: AVERAGE_2X2,
        }));
    }

    let mut actual = vec![0i32; blocks.len() * CODED];
    pass.run(&plane, &blocks, &mut actual).unwrap();
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a, e, "level {i} of block {}", i / CODED);
    }
    println!("{} blocks match on {}", blocks.len(), context.device_name());
    assert_eq!(context.validation_errors(), 0);
}
