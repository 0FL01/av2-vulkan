//! The encoder's lossless forward WHT must invert the decoder's `Wht` inverse
//! transform bit-exactly: for any 4x4 residual, decoding `lossless_forward(r)` with
//! the dequantizer of a lossless block (q = 64, shift 3, so 8 * level) must return r.
use av2_dsp::transform::{TxKind, TxSize, inverse_2d, lossless_forward};

#[test]
fn wht_lossless_roundtrip() {
    // deterministic pseudo-random residuals in [-255, 255]
    let mut seed = 0x12345678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as i32 % 511 - 255
    };
    for _ in 0..10000 {
        let r: [i32; 16] = std::array::from_fn(|_| next());
        let l = lossless_forward(&r);
        // The decoder: dequant (level * 64 + 4) >> 3 == 8 * level, then inverse_2d Wht.
        let c: Vec<i32> = l.iter().map(|&v| (v * 64 + 4) >> 3).collect();
        let out = inverse_2d(TxSize::TX_4X4, TxKind::Wht, 8, &c);
        assert_eq!(&out[..], &r[..], "roundtrip failed for r={r:?} l={l:?}");
    }
    // Edge cases: all min/max, single pixels.
    for v in [-255i32, -1, 0, 1, 255] {
        for p in 0..16 {
            let mut r = [0i32; 16];
            r[p] = v;
            let l = lossless_forward(&r);
            let c: Vec<i32> = l.iter().map(|&x| (x * 64 + 4) >> 3).collect();
            let out = inverse_2d(TxSize::TX_4X4, TxKind::Wht, 8, &c);
            assert_eq!(&out[..], &r[..], "roundtrip failed for r={r:?}");
        }
    }
}
