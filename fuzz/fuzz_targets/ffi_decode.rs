#![no_main]

use av2::{
    AV2_OK, Av2Picture, Av2Settings, av2_decoder_close, av2_decoder_flush, av2_decoder_open,
    av2_default_settings, av2_get_picture, av2_picture_unref, av2_send_data,
    av2_send_data_with_pts,
};
use libfuzzer_sys::fuzz_target;
use std::mem::MaybeUninit;
use std::ptr;

const MAX_PIXELS: u64 = 256 * 256;

fuzz_target!(|data: &[u8]| {
    let Some((&flags, payload)) = data.split_first() else {
        return;
    };
    let pack_8bit = i32::from(flags & 1 != 0);
    let mid = payload.len() / 2;
    let (first, second) = payload.split_at(mid);

    unsafe {
        let mut settings = MaybeUninit::<Av2Settings>::uninit();
        av2_default_settings(settings.as_mut_ptr());
        let mut settings = settings.assume_init();
        settings.use_gpu = 0;
        settings.max_frame_pixels = MAX_PIXELS;
        settings.pack_8bit = pack_8bit;

        let mut dec = ptr::null_mut();
        if av2_decoder_open(&mut dec, &settings) != AV2_OK {
            return;
        }

        let mut pic = MaybeUninit::<Av2Picture>::uninit();
        let _ = av2_send_data_with_pts(dec, first.as_ptr(), first.len(), 1, ptr::null_mut());
        while av2_get_picture(dec, pic.as_mut_ptr()) == AV2_OK {
            let mut initialized = pic.assume_init();
            assert!(initialized.sample_bytes == 1 || initialized.sample_bytes == 2);
            av2_picture_unref(&mut initialized);
        }

        if flags & 2 != 0 {
            av2_decoder_flush(dec);
        }

        let _ = av2_send_data_with_pts(dec, second.as_ptr(), second.len(), 2, ptr::null_mut());
        let _ = av2_send_data(dec, ptr::null(), 0);
        while av2_get_picture(dec, pic.as_mut_ptr()) == AV2_OK {
            let mut initialized = pic.assume_init();
            assert!(initialized.sample_bytes == 1 || initialized.sample_bytes == 2);
            av2_picture_unref(&mut initialized);
        }

        av2_decoder_close(dec);
    }
});
