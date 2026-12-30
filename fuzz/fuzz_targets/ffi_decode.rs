#![no_main]

use av2::{
    AV2_OK, Av2Picture, Av2Settings, av2_decoder_close, av2_decoder_open, av2_default_settings,
    av2_get_picture, av2_picture_unref, av2_send_data,
};
use libfuzzer_sys::fuzz_target;
use std::mem::MaybeUninit;
use std::ptr;

const MAX_PIXELS: u64 = 256 * 256;

fuzz_target!(|data: &[u8]| {
    unsafe {
        let mut settings = MaybeUninit::<Av2Settings>::uninit();
        av2_default_settings(settings.as_mut_ptr());
        let mut settings = settings.assume_init();
        settings.use_gpu = 0;
        settings.max_frame_pixels = MAX_PIXELS;

        let mut dec = ptr::null_mut();
        if av2_decoder_open(&mut dec, &settings) != AV2_OK {
            return;
        }

        let mut pic = MaybeUninit::<Av2Picture>::uninit();
        let _ = av2_send_data(dec, data.as_ptr(), data.len());
        while av2_get_picture(dec, pic.as_mut_ptr()) == AV2_OK {
            let mut initialized = pic.assume_init();
            av2_picture_unref(&mut initialized);
        }

        let _ = av2_send_data(dec, ptr::null(), 0);
        while av2_get_picture(dec, pic.as_mut_ptr()) == AV2_OK {
            let mut initialized = pic.assume_init();
            av2_picture_unref(&mut initialized);
        }

        av2_decoder_close(dec);
    }
});
