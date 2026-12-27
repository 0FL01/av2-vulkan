//! Encodes a key frame and decodes it with the decoder of this repository.
use av2_bitstream::ObuIter;
use av2_decoder::Decoder;

#[test]
fn encoded_key_frame_decodes() {
    let (width, height) = (64, 64);
    let stream = av2_encoder::encode_key_frame_stream(width, height, 100, av2_encoder::Flat)
        .expect("encode");
    let mut decoder = Decoder::default();
    let mut frames = 0;
    for obu in ObuIter::new(&stream) {
        for frame in decoder.decode(&obu.expect("obu")).expect("decode") {
            assert_eq!((frame.width, frame.height), (width, height));
            frames += 1;
        }
    }
    assert_eq!(frames, 1);
}
