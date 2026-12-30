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
    /// Visible luma width (must be positive and even).
    pub width: c_int,
    /// Visible luma height (must be positive and even).
    pub height: c_int,
    /// Quantizer index in `0..=255` (default `100`).
    pub qp: c_int,
    /// Keyframe interval in frames (`1..=60`, default `30`).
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
    use av2_bitstream::{ChromaFormat, ObuIter, ObuType, SequenceHeader, write_obu};
    use av2_decoder::Decoder as CpuReconDecoder;
    use av2_gpu::{Context, ForwardPass};
    use std::{
        any::Any,
        ffi::{CStr, CString, c_char, c_int, c_void},
        marker::PhantomData,
        panic::{AssertUnwindSafe, catch_unwind},
        ptr,
        sync::Arc,
    };

    pub struct Av2Encoder {
        width: usize,
        height: usize,
        coded_w: u32,
        coded_h: u32,
        qp: i32,
        keyint: usize,
        gop_pos: usize,
        seq: SequenceHeader,
        seq_obu: Vec<u8>,
        gpu_context: Option<Arc<Context>>,
        forward: Option<ForwardPass>,
        recon_dec: CpuReconDecoder,
        prev_recon: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
        cur_y: Vec<u8>,
        cur_u: Vec<u8>,
        cur_v: Vec<u8>,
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

    /// Copies a plane with arbitrary positive byte stride into a tightly packed
    /// `coded_w x coded_h` buffer, edge-replicating right and bottom borders.
    unsafe fn copy_padded_plane(
        dst: &mut [u8],
        src: *const u8,
        src_stride: isize,
        vis_w: usize,
        vis_h: usize,
        coded_w: usize,
        coded_h: usize,
    ) {
        for y in 0..vis_h {
            let src_row = unsafe { src.offset(y as isize * src_stride) };
            let src_slice = unsafe { std::slice::from_raw_parts(src_row, vis_w) };
            let dst_row = &mut dst[y * coded_w..(y + 1) * coded_w];
            dst_row[..vis_w].copy_from_slice(src_slice);
            if coded_w > vis_w {
                let edge = src_slice[vis_w - 1];
                dst_row[vis_w..coded_w].fill(edge);
            }
        }
        if coded_h > vis_h {
            let last_start = (vis_h - 1) * coded_w;
            for y in vis_h..coded_h {
                dst.copy_within(last_start..last_start + coded_w, y * coded_w);
            }
        }
    }

    impl Av2Encoder {
        fn open(settings: &Av2EncoderSettings) -> Result<Self, String> {
            if settings.width <= 0
                || settings.height <= 0
                || settings.width % 2 != 0
                || settings.height % 2 != 0
            {
                return Err("width and height must be positive even integers".into());
            }
            if !(0..=255).contains(&settings.qp) {
                return Err("qp must be in [0, 255]".into());
            }
            if !(0..=2).contains(&settings.use_gpu) {
                return Err("invalid use_gpu setting".into());
            }
            let width = settings.width as usize;
            let height = settings.height as usize;
            let coded_w = (width as u32).next_multiple_of(64);
            let coded_h = (height as u32).next_multiple_of(64);
            // Keep keyint strictly < 64 so 7-bit order_hint never wraps within a GOP.
            let keyint =
                if settings.keyint <= 0 { 30 } else { settings.keyint.clamp(1, 60) } as usize;
            let gpu_name = if settings.gpu_name.is_null() {
                None
            } else {
                Some(unsafe { CStr::from_ptr(settings.gpu_name) }.to_string_lossy().into_owned())
            };

            let (gpu_context, forward) = match settings.use_gpu {
                0 => (None, None),
                1 | 2 => match Context::with_device_filter(gpu_name) {
                    Ok(ctx) => match ForwardPass::new(&ctx).map_err(|e| e.to_string()) {
                        Ok(fwd) => (Some(ctx), Some(fwd)),
                        Err(e) if settings.use_gpu == 2 => return Err(e),
                        Err(_) => (None, None),
                    },
                    Err(e) if settings.use_gpu == 2 => return Err(e.to_string()),
                    Err(_) => (None, None),
                },
                _ => unreachable!(),
            };

            let seq = SequenceHeader::simple((coded_w, coded_h), 8, ChromaFormat::Yuv420);
            let seq_obu =
                write_obu(ObuType::SequenceHeader, &seq.write().map_err(|e| e.to_string())?);
            let luma_len = coded_w as usize * coded_h as usize;
            let chroma_len = (coded_w as usize / 2) * (coded_h as usize / 2);

            Ok(Self {
                width,
                height,
                coded_w,
                coded_h,
                qp: settings.qp,
                keyint,
                gop_pos: 0,
                seq,
                seq_obu,
                gpu_context,
                forward,
                recon_dec: CpuReconDecoder::default(),
                prev_recon: None,
                cur_y: vec![0u8; luma_len],
                cur_u: vec![0u8; chroma_len],
                cur_v: vec![0u8; chroma_len],
                error: None,
                _single_thread: PhantomData,
            })
        }

        fn update_recon(&mut self, bytes: &[u8]) -> Result<(), String> {
            for obu in ObuIter::new(bytes) {
                let obu = obu.map_err(|e| e.to_string())?;
                for decoded in self.recon_dec.decode(&obu).map_err(|e| e.to_string())? {
                    let (w, h) = (decoded.width as usize, decoded.height as usize);
                    let mut planes = Vec::with_capacity(3);
                    for (pi, plane) in decoded.planes.iter().enumerate() {
                        let (pw, ph) = if pi == 0 { (w, h) } else { (w / 2, h / 2) };
                        let mut v = vec![0u8; pw * ph];
                        for yy in 0..ph {
                            let row = &plane.row(yy)[..pw];
                            for xx in 0..pw {
                                v[yy * pw + xx] = row[xx] as u8;
                            }
                        }
                        planes.push(v);
                    }
                    self.prev_recon =
                        Some((planes[0].clone(), planes[1].clone(), planes[2].clone()));
                }
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn encode_i420(
            &mut self,
            y: *const u8,
            y_stride: isize,
            u: *const u8,
            u_stride: isize,
            v: *const u8,
            v_stride: isize,
            pts: i64,
            force_keyframe: bool,
        ) -> Result<Av2Packet, String> {
            if y.is_null() || u.is_null() || v.is_null() {
                return Err("input plane pointer is NULL".into());
            }
            let (cw, ch) = (self.coded_w as usize, self.coded_h as usize);
            let (uv_w, uv_h) = (self.width / 2, self.height / 2);
            let (uv_cw, uv_ch) = (cw / 2, ch / 2);
            if y_stride < self.width as isize
                || u_stride < uv_w as isize
                || v_stride < uv_w as isize
            {
                return Err("input plane stride is smaller than visible width".into());
            }

            unsafe {
                copy_padded_plane(&mut self.cur_y, y, y_stride, self.width, self.height, cw, ch);
                copy_padded_plane(&mut self.cur_u, u, u_stride, uv_w, uv_h, uv_cw, uv_ch);
                copy_padded_plane(&mut self.cur_v, v, v_stride, uv_w, uv_h, uv_cw, uv_ch);
            }

            let frame = av2_encoder::intra::Frame {
                y: &self.cur_y,
                u: &self.cur_u,
                v: &self.cur_v,
                width: cw,
                height: ch,
            };

            let is_key = self.gop_pos == 0 || force_keyframe || self.prev_recon.is_none();
            let mut tu = write_obu(ObuType::TemporalDelimiter, &[]);
            let recon_bytes = if is_key {
                self.gop_pos = 0;
                self.recon_dec = CpuReconDecoder::default();
                let key_q = av2_encoder::rate::key_frame_qindex(
                    self.qp,
                    self.coded_w,
                    self.coded_h,
                    self.keyint,
                );
                let header =
                    av2_encoder::key_header(&self.seq, self.coded_w, self.coded_h, key_q, 0);
                let payload = match &mut self.forward {
                    Some(pass) => {
                        av2_encoder::encode_frame_on_gpu(&self.seq, &header, &frame, pass)
                            .map_err(|e| e.to_string())?
                    }
                    None => {
                        let chooser = av2_encoder::intra::frame_chooser(&frame, &self.seq, &header)
                            .map_err(|e| e.to_string())?;
                        av2_encoder::encode_frame(&self.seq, &header, chooser)
                            .map_err(|e| e.to_string())?
                    }
                };
                let frame_obu = write_obu(ObuType::ClosedLoopKey, &payload);
                tu.extend_from_slice(&self.seq_obu);
                tu.extend_from_slice(&frame_obu);
                let mut r = Vec::with_capacity(self.seq_obu.len() + frame_obu.len());
                r.extend_from_slice(&self.seq_obu);
                r.extend_from_slice(&frame_obu);
                r
            } else {
                let header = av2_encoder::inter_header(
                    &self.seq,
                    self.coded_w,
                    self.coded_h,
                    self.qp,
                    self.gop_pos as i32,
                    1,
                );
                let (py, pu, pv) = self.prev_recon.as_ref().expect("checked above");
                let ref_frame =
                    av2_encoder::intra::Frame { y: py, u: pu, v: pv, width: cw, height: ch };
                let payload = av2_encoder::encode_inter_frame_me(
                    &self.seq, &header, &frame, &ref_frame,
                    // Keep inter ME on the multi-threaded CPU path: me.comp lacks
                    // bounds checking / penalty for negative/edge ref coordinates.
                    None,
                )
                .map_err(|e| e.to_string())?;
                let frame_obu = write_obu(ObuType::RegularTileGroup, &payload);
                tu.extend_from_slice(&frame_obu);
                frame_obu
            };

            let _ = &self.gpu_context;
            self.update_recon(&recon_bytes)?;
            self.gop_pos = (self.gop_pos + 1) % self.keyint;

            let mut boxed = Box::new(tu);
            let data = boxed.as_mut_ptr();
            let size = boxed.len();
            Ok(Av2Packet {
                data,
                size,
                pts,
                is_keyframe: c_int::from(is_key),
                internal: Box::into_raw(boxed) as *mut c_void,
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
            match enc.encode_i420(y, y_stride, u, u_stride, v, v_stride, pts, force_keyframe != 0) {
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
                    qp: 100,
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
