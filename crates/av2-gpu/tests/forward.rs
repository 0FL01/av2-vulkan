//! Compares the GPU forward transform and quantization with a scalar reference that
//! has the same rounding, and checks that the inverse transform undoes it. Needs a Vulkan device; a software driver such as
//! lavapipe is enough.
use av2_dsp::{
    testing::Rng,
    transform::{Tx1d, TxKind, TxSize, inverse_add},
};
use av2_gpu::{Context, ForwardBlock, ForwardPass, coded, dct_shifts};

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

/// The levels of one block of residuals.
fn reference_levels(residuals: &[i32], b: &ForwardBlock, out: &mut [i32]) {
    let n = 1usize << b.log2_n;
    let kernel = Tx1d::Dct.kernel(n).unwrap();
    let (row_shift, col_shift) = dct_shifts(b.log2_n);
    let rows: Vec<Vec<i32>> =
        residuals.chunks(n).map(|row| forward_1d(row, kernel, row_shift)).collect();
    for x in 0..n {
        let column: Vec<i32> = rows.iter().map(|row| row[x]).collect();
        let column = forward_1d(&column, kernel, col_shift);
        for (y, &c) in column.iter().enumerate() {
            let level = ((c.abs() << b.shift) + b.rounding) / b.q;
            out[y * n + x] = level.min(b.cap) * c.signum();
        }
    }
}

#[test]
fn gpu_matches_scalar_model() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = ForwardPass::new(&context).unwrap();

    let mut rng = Rng(11);
    // Blocks of residuals at every coded size, with various quantizers and caps.
    let mut residuals = Vec::new();
    let mut blocks = Vec::new();
    let mut expected = Vec::new();
    for (i, &log2_n) in [5u32, 4, 3, 5, 4].iter().enumerate() {
        let n = coded(log2_n);
        let src = residuals.len();
        residuals.extend((0..n).map(|_| (rng.next_u32() % 511) as i32 - 255));
        let b = ForwardBlock {
            src: src as u32,
            dst: expected.len() as u32,
            q: 40 + 37 * i as i32,
            shift: if i % 2 == 0 { 5 } else { 4 },
            cap: 1000 + 500 * i as i32,
            log2_n,
            rounding: 10 + 13 * i as i32,
        };
        let mut levels = vec![0; n];
        reference_levels(&residuals[src..src + n], &b, &mut levels);
        expected.extend_from_slice(&levels);
        blocks.push(b);
    }

    let mut actual = vec![0i32; expected.len()];
    pass.run(&residuals, &blocks, &mut actual).unwrap();
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(a, e, "level {i}");
    }
    println!("{} blocks match on {}", blocks.len(), context.device_name());
    assert_eq!(context.validation_errors(), 0);
}

#[test]
fn the_decoder_undoes_the_transform() {
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = ForwardPass::new(&context).unwrap();
    for log2_n in av2_gpu::LOG2_SIZES {
        let n = 1usize << log2_n;
        let mut rng = Rng(5);
        let residuals: Vec<i32> = (0..n * n).map(|_| (rng.next_u32() % 511) as i32 - 255).collect();
        let block = ForwardBlock { q: 1, cap: i32::MAX, log2_n, ..Default::default() };
        let mut coefs = vec![0; n * n];
        pass.run(&residuals, &[block], &mut coefs).unwrap();
        let size = TxSize::all().find(|size| size.dims() == (n, n)).unwrap();
        let mut samples = vec![500; n * n];
        let kind = TxKind::Lossy { row: Tx1d::Dct, col: Tx1d::Dct };
        inverse_add(size, kind, 10, &coefs, &mut samples, n);
        let error = |(sample, residual): (&u16, &i32)| {
            f64::from(i32::from(*sample) - 500 - residual).powi(2)
        };
        let sum: f64 = samples.iter().zip(&residuals).map(error).sum();
        // The residuals have about 147. The kernels, with 8 bits, are not exactly orthogonal.
        let deviation = (sum / (n * n) as f64).sqrt();
        assert!(deviation < 2.0, "{n}x{n}: {deviation}");
    }
}
