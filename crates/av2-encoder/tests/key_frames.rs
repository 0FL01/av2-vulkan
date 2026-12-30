//! Checks that the decoder reconstructs what the encoder expects.
use av2_bitstream::ObuIter;
use av2_decoder::{Decoder, Stage};
use av2_dsp::plane::Plane;
use av2_encoder::{Encoder, Picture, Settings};

/// Waves, edges and noise
fn picture(width: usize, height: usize, bit_depth: u8) -> Picture {
    let mut state = 1u32;
    let plane = |i: usize| {
        let ss = usize::from(i > 0);
        let mut plane = Plane::new(width.div_ceil(1 << ss), height.div_ceil(1 << ss));
        for y in 0..plane.height {
            for x in 0..plane.width {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let (fx, fy) = ((x << ss) as f32, (y << ss) as f32);
                let wave = (fx / 17.0 + fy / 31.0 + i as f32).sin() * 40.0;
                let edge =
                    if ((fx * 2.0 + fy) as usize / 90).is_multiple_of(2) { 30.0 } else { -20.0 };
                let noise = if x < plane.width / 2 { (state >> 24) as f32 / 16.0 } else { 0.0 };
                let value = 110.0 + wave + edge + noise;
                let row = &mut plane.block_mut(0, y)[x];
                *row = (value * (1u32 << (bit_depth - 8)) as f32) as u16;
            }
        }
        plane
    };
    Picture { width, height, planes: [0, 1, 2].map(plane) }
}

#[test]
fn the_decoder_gets_the_same_samples() {
    for (width, height, bit_depth) in [(64, 64, 8), (200, 136, 8), (322, 190, 10)] {
        let picture = picture(width, height, bit_depth);
        for q_index in [40, 110, 160, 230] {
            let settings = Settings { q_index };
            let mut encoder = Encoder::new((width, height), bit_depth, settings).unwrap();
            let mut decoder = Decoder::default();
            for _ in 0..2 {
                let encoded = encoder.encode(&picture).unwrap();
                let mut count = 0;
                for obu in ObuIter::new(&encoded.data) {
                    let inspect = &mut |_: &_, stage: Stage, planes: &[Plane]| {
                        if stage != Stage::Reconstruction {
                            return;
                        }
                        count += 1;
                        for (i, (actual, expected)) in
                            planes.iter().zip(&encoded.planes).enumerate()
                        {
                            for y in 0..expected.height {
                                let rows = (actual.row(y), expected.row(y));
                                let x = (0..expected.width).find(|&x| rows.0[x] != rows.1[x]);
                                assert_eq!(
                                    x, None,
                                    "{width}x{height} q {q_index} plane {i} row {y}"
                                );
                            }
                        }
                    };
                    decoder.decode_with(&obu.unwrap(), inspect).unwrap();
                }
                assert_eq!(count, 1);
            }
        }
    }
}
