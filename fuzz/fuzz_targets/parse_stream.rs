#![no_main]

use av2_bitstream::{ObuIter, StreamParser};
use av2_decoder::Decoder;
use libfuzzer_sys::fuzz_target;

const MAX_PIXELS: u64 = 256 * 256;

fuzz_target!(|data: &[u8]| {
    let mut parser = StreamParser::default();
    parser.set_max_frame_pixels(MAX_PIXELS);
    for obu in ObuIter::new(data) {
        if parser.parse(&obu).is_err() {
            break;
        }
    }

    let mut decoder = Decoder::default();
    decoder.set_max_frame_pixels(MAX_PIXELS);
    for obu in ObuIter::new(data) {
        if decoder.decode(&obu).is_err() {
            break;
        }
    }
    let _ = decoder.finish();
});
