//! C API for the av2-vulkan encoder (8-bit YUV 4:2:0, length-delimited Temporal Units).

#[cfg(not(feature = "encoder"))]
use crate::AV2_ERROR;
#[cfg(not(feature = "encoder"))]
use std::marker::PhantomData;
use std::{
    ffi::{c_char, c_int, c_void},
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
};

/// Settings for [`av2_encoder_open`]. Initialize with [`av2_default_encoder_settings`].
#[repr(C)]
pub struct Av2EncoderSettings {
    /// Visible luma width (must be positive).
    pub width: c_int,
    /// Visible luma height (must be positive).
    pub height: c_int,
    /// Quantizer index in `1..=255` (default `120`). More is worse and smaller.
    pub qp: c_int,
    /// Keyframe interval in frames (default `30`), or `0` for only one at the start.
    pub keyint: c_int,
    /// 0: CPU. 1 (default): GPU if available, else CPU. 2: GPU only.
    pub use_gpu: c_int,
    /// Optional Vulkan device name substring, or NULL.
    pub gpu_name: *const c_char,
}

/// An encoded Temporal Unit (leb128 length-delimited OBUs).
/// Release with [`av2_packet_unref`].
#[repr(C)]
pub struct Av2Packet {
    /// Encoded bytes.
    pub data: *mut u8,
    /// Number of bytes in `data`.
    pub size: usize,
    /// Presentation timestamp copied from input.
    pub pts: i64,
    /// `1` for keyframe Temporal Units, `0` for inter.
    pub is_keyframe: c_int,
    /// Owned by the library.
    pub internal: *mut c_void,
}

#[cfg(feature = "encoder")]
mod imp {
    use super::{Av2EncoderSettings, Av2Packet};
    use crate::{AV2_ERROR, AV2_OK};
    use av2_dsp::plane::Plane;
    use av2_encoder::{Encoder, Picture, Settings};
    use av2_gpu::Context;
    use std::{
        any::Any,
        ffi::{CStr, CString, c_char, c_int, c_void},
        marker::PhantomData,
        panic::{AssertUnwindSafe, catch_unwind},
        ptr,
    };

    pub struct Av2Encoder {
        encoder: Encoder,
        picture: Picture,
        error: Option<CString>,
        _single_thread: PhantomData<*const ()>,
    }

    fn set_error(enc: &mut Av2Encoder, msg: String) {
        let sanitized = msg.replace('\0', " ");
        enc.error = Some(CString::new(sanitized).expect("interior NULs were replaced"));
    }

    fn panic_message(payload: Box<dyn Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "internal panic".to_string()
        }
    }

    impl Av2Encoder {
        fn open(settings: &Av2EncoderSettings) -> Result<Self, String> {
            let size = |size: c_int| usize::try_from(size).ok().filter(|&size| size > 0);
            let (Some(width), Some(height)) = (size(settings.width), size(settings.height)) else {
                return Err("width and height must be positive".into());
            };
            let key_interval = u32::try_from(settings.keyint);
            let key_interval = key_interval.map_err(|_| "keyint must not be negative")?;
            let own = Settings { q_index: settings.qp, key_interval, ..Default::default() };
            let mut encoder = Encoder::new((width, height), 8, own).map_err(|e| e.to_string())?;
            let use_device = |encoder: &mut Encoder| {
                let name = settings.gpu_name;
                let name = (!name.is_null())
                    .then(|| unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned());
                let context = Context::with_device_filter(name).map_err(|e| e.to_string())?;
                encoder.use_device(&context).map_err(|e| e.to_string())
            };
            match settings.use_gpu {
                0 => {}
                // The stream is the same without a device.
                1 => drop(use_device(&mut encoder)),
                2 => use_device(&mut encoder)?,
                _ => return Err("invalid use_gpu setting".into()),
            }
            let (w, h) = (width.div_ceil(2), height.div_ceil(2));
            let planes = [Plane::new(width, height), Plane::new(w, h), Plane::new(w, h)];
            let picture = Picture { width, height, planes };
            Ok(Self { encoder, picture, error: None, _single_thread: PhantomData })
        }

        unsafe fn encode_i420(
            &mut self,
            planes: [(*const u8, isize); 3],
            pts: i64,
            force_keyframe: bool,
        ) -> Result<Av2Packet, String> {
            for (&(data, stride), plane) in planes.iter().zip(&self.picture.planes) {
                if data.is_null() {
                    return Err("input plane pointer is NULL".into());
                }
                if stride < plane.width as isize {
                    return Err("input plane stride is smaller than visible width".into());
                }
            }
            for ((data, stride), plane) in planes.into_iter().zip(&mut self.picture.planes) {
                let width = plane.width;
                for y in 0..plane.height {
                    // The caller promises that all rows are readable.
                    let row = unsafe {
                        std::slice::from_raw_parts(data.offset(y as isize * stride), width)
                    };
                    let target = &mut plane.block_mut(0, y)[..width];
                    target.iter_mut().zip(row).for_each(|(to, &from)| *to = from.into());
                }
            }
            if force_keyframe {
                self.encoder.force_key_frame();
            }
            let encoded = self.encoder.encode(&self.picture).map_err(|e| e.to_string())?;
            let mut bytes = Box::new(encoded.data);
            Ok(Av2Packet {
                data: bytes.as_mut_ptr(),
                size: bytes.len(),
                pts,
                is_keyframe: encoded.is_key.into(),
                internal: Box::into_raw(bytes) as *mut c_void,
            })
        }
    }

    pub unsafe fn open(out: *mut *mut Av2Encoder, settings: *const Av2EncoderSettings) -> c_int {
        if out.is_null() {
            return AV2_ERROR;
        }
        unsafe { *out = ptr::null_mut() };
        if settings.is_null() {
            return AV2_ERROR;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let settings = unsafe { &*settings };
            match Av2Encoder::open(settings) {
                Ok(enc) => {
                    unsafe { *out = Box::into_raw(Box::new(enc)) };
                    AV2_OK
                }
                Err(_) => AV2_ERROR,
            }
        }));
        match result {
            Ok(code) => code,
            Err(_) => {
                unsafe { *out = ptr::null_mut() };
                AV2_ERROR
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub unsafe fn encode_i420(
        enc: *mut Av2Encoder,
        y: *const u8,
        y_stride: isize,
        u: *const u8,
        u_stride: isize,
        v: *const u8,
        v_stride: isize,
        pts: i64,
        force_keyframe: c_int,
        out: *mut Av2Packet,
    ) -> c_int {
        if enc.is_null() || out.is_null() {
            return AV2_ERROR;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            let enc = unsafe { &mut *enc };
            enc.error = None;
            let planes = [(y, y_stride), (u, u_stride), (v, v_stride)];
            match unsafe { enc.encode_i420(planes, pts, force_keyframe != 0) } {
                Ok(pkt) => {
                    unsafe { out.write(pkt) };
                    AV2_OK
                }
                Err(e) => {
                    set_error(enc, e);
                    AV2_ERROR
                }
            }
        }));
        match result {
            Ok(code) => code,
            Err(payload) => {
                let enc = unsafe { &mut *enc };
                set_error(enc, panic_message(payload));
                AV2_ERROR
            }
        }
    }

    pub unsafe fn packet_unref(pkt: *mut Av2Packet) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if let Some(pkt) = unsafe { pkt.as_mut() }
                && !pkt.internal.is_null()
            {
                drop(unsafe { Box::from_raw(pkt.internal as *mut Vec<u8>) });
                pkt.data = ptr::null_mut();
                pkt.size = 0;
                pkt.is_keyframe = 0;
                pkt.internal = ptr::null_mut();
            }
        }));
    }

    pub unsafe fn close(enc: *mut Av2Encoder) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !enc.is_null() {
                drop(unsafe { Box::from_raw(enc) });
            }
        }));
    }

    pub unsafe fn last_error(enc: *mut Av2Encoder) -> *const c_char {
        catch_unwind(AssertUnwindSafe(|| {
            unsafe { enc.as_ref() }
                .and_then(|e| e.error.as_ref())
                .map_or(ptr::null(), |s| s.as_ptr())
        }))
        .unwrap_or(ptr::null())
    }
}

#[cfg(feature = "encoder")]
pub use imp::Av2Encoder;

#[cfg(not(feature = "encoder"))]
pub struct Av2Encoder {
    _private: PhantomData<*const ()>,
}

/// Initializes `*settings` to default encoder values.
///
/// # Safety
/// If not NULL, `settings` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_default_encoder_settings(settings: *mut Av2EncoderSettings) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !settings.is_null() {
            unsafe {
                settings.write(Av2EncoderSettings {
                    width: 0,
                    height: 0,
                    qp: 120,
                    keyint: 30,
                    use_gpu: 1,
                    gpu_name: ptr::null(),
                });
            }
        }
    }));
}

/// Opens an encoder. Returns [`AV2_OK`] and stores it in `*out`, or [`AV2_ERROR`].
///
/// # Safety
/// `out` must be valid for writes and `settings`, if not NULL, must point to a
/// valid `Av2EncoderSettings` whose `gpu_name` is a valid C string or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_open(
    out: *mut *mut Av2Encoder,
    settings: *const Av2EncoderSettings,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::open(out, settings) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = settings;
        if !out.is_null() {
            unsafe { *out = ptr::null_mut() };
        }
        AV2_ERROR
    }
}

/// Encodes one 8-bit YUV 4:2:0 frame into a Temporal Unit [`Av2Packet`].
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`], plane pointers must be readable
/// for the visible height and stride, and `out` must be valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_encode_i420(
    enc: *mut Av2Encoder,
    y: *const u8,
    y_stride: isize,
    u: *const u8,
    u_stride: isize,
    v: *const u8,
    v_stride: isize,
    pts: i64,
    force_keyframe: c_int,
    out: *mut Av2Packet,
) -> c_int {
    #[cfg(feature = "encoder")]
    {
        unsafe {
            imp::encode_i420(enc, y, y_stride, u, u_stride, v, v_stride, pts, force_keyframe, out)
        }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = (enc, y, y_stride, u, u_stride, v, v_stride, pts, force_keyframe, out);
        AV2_ERROR
    }
}

/// Releases a packet returned by [`av2_encoder_encode_i420`].
///
/// # Safety
/// `pkt` must come from a successful [`av2_encoder_encode_i420`] and not be unref'd twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_packet_unref(pkt: *mut Av2Packet) {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::packet_unref(pkt) };
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = pkt;
    }
}

/// Closes and frees an encoder. Outstanding packets stay valid until unref'd.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`] and must not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_close(enc: *mut Av2Encoder) {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::close(enc) };
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = enc;
    }
}

/// Returns the error of the last failed call on this encoder, or NULL.
///
/// # Safety
/// `enc` must come from [`av2_encoder_open`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn av2_encoder_last_error(enc: *mut Av2Encoder) -> *const c_char {
    #[cfg(feature = "encoder")]
    {
        unsafe { imp::last_error(enc) }
    }
    #[cfg(not(feature = "encoder"))]
    {
        let _ = enc;
        ptr::null()
    }
}
