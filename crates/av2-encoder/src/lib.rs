//! A key-frame-only AV2 encoder.
//!
//! The bitstream crate writes the headers ([`SequenceHeader::write`],
//! [`FrameHeader::write_key_frame`]) and the tile data ([`encode_tile`]) with the
//! arithmetic encoder; the tile parser finds the contexts and this crate chooses
//! the symbols. So far the choice is always the most probable one, which gives
//! a flat frame of DC predictions without residuals.
use av2_bitstream::*;

pub mod intra;

/// Chooses the most probable symbol for everything.
#[derive(Default)]
pub struct Flat;

impl Symbols for Flat {
    fn symbol<const LEN: usize>(&mut self, _cdf: &mut [u16; LEN]) -> usize {
        0
    }

    fn bit(&mut self) -> bool {
        false
    }

    fn finish(&self) -> Result<()> {
        Ok(())
    }
}

/// The frame header of a key frame with one tile, no filters and no segmentation.
pub fn key_header(
    seq: &SequenceHeader,
    width: u32,
    height: u32,
    base_q_idx: i32,
    order_hint: i32,
) -> FrameHeader {
    let mi = |v: u32| 2 * ((v + 7) >> 3);
    FrameHeader {
        frame_type: FrameType::Key,
        immediate_output: true,
        implicit_output: false,
        order_hint,
        long_term_id_plus_1: 0,
        refresh_frame_flags: 0xff,
        width,
        height,
        mi_cols: mi(width),
        mi_rows: mi(height),
        superblock_size: seq.superblock_size,
        allow_screen_content_tools: false,
        intrabc: None,
        force_integer_mv: false,
        disable_cdf_update: false,
        tiles: TileInfo::single(seq.superblock_size),
        context_update_tile_id: 0,
        tile_size_bytes: 4,
        quant: QuantParams { base_q_idx, dc_delta: [0; 3], ac_delta: [0; 3], max_q: 255 },
        segmentation: None,
        segmentation_update_map: false,
        segmentation_temporal_update: false,
        qm: None,
        delta_q_present: false,
        delta_q_res: 0,
        coded_lossless: false,
        lossless: [false; 16],
        allow_tcq: false,
        allow_parity_hiding: false,
        deblock: [false; 4],
        deblock_delta_q: [0; 4],
        gdf: None,
        cdef: None,
        lr: std::array::from_fn(|_| LrPlane::default()),
        num_filter_classes: 0,
        subclass_lookup: None,
        ccso: [None, None, None],
        ccso_luma_size_log2: 6,
        tx_mode_select: false,
        reduced_tx_set: 0,
        film_grain: None,
        inter: None,
    }
}

/// Encodes one key frame as a stream: a sequence header OBU, then the frame OBU.
/// `chooser` picks each symbol of the tile data.
pub fn encode_key_frame_stream<S: Symbols>(
    width: u32,
    height: u32,
    base_q_idx: i32,
    chooser: S,
) -> Result<Vec<u8>> {
    let seq = SequenceHeader::simple((width, height), 8, ChromaFormat::Yuv420);
    let header = key_header(&seq, width, height, base_q_idx, 0);
    let frame = encode_frame(&seq, &header, chooser)?;
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    out.extend(write_obu(ObuType::ClosedLoopKey, &frame));
    Ok(out)
}

/// Encodes the frame OBU payload (header + tile group) of one key frame.
pub fn encode_frame<S: Symbols>(
    seq: &SequenceHeader,
    header: &FrameHeader,
    chooser: S,
) -> Result<Vec<u8>> {
    let (tile, _ends) =
        encode_tile(seq, header, 0, true, TileEncoder::new(!header.disable_cdf_update, chooser))?;
    let mut payload = header.write_key_frame(seq)?;
    write_tiles(header, &mut payload, &[tile]);
    Ok(payload)
}

/// Like [`encode_frame`], but builds the chooser of an intra frame on the GPU with
/// `forward` (see [`intra::frame_chooser_with`]).
pub fn encode_frame_on_gpu(
    seq: &SequenceHeader,
    header: &FrameHeader,
    frame: &intra::Frame,
    forward: &mut av2_gpu::ForwardPass,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let chooser = intra::frame_chooser_with(frame, seq, header, Some(forward))?;
    Ok(encode_frame(seq, header, chooser)?)
}

/// Encodes one key frame of a YUV 4:2:0 frame with residuals: DC prediction, one DCT
/// per block. `frame` holds the planes: Y `width*height`, then U and V `width*height/4`.
/// The forward transform and quantization run on the CPU.
pub fn encode_intra_frame(
    frame: intra::Frame,
    base_q_idx: i32,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    encode_intra_frame_with(frame, base_q_idx, None)
}

/// Like [`encode_intra_frame`], but computes the forward transform and quantization of
/// each superblock on the GPU with `forward`.
pub fn encode_intra_frame_on_gpu(
    frame: intra::Frame,
    base_q_idx: i32,
    forward: &mut av2_gpu::ForwardPass,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    encode_intra_frame_with(frame, base_q_idx, Some(forward))
}

fn encode_intra_frame_with(
    frame: intra::Frame,
    base_q_idx: i32,
    forward: Option<&mut av2_gpu::ForwardPass>,
) -> std::result::Result<Vec<u8>, Box<dyn std::error::Error>> {
    let seq =
        SequenceHeader::simple((frame.width as u32, frame.height as u32), 8, ChromaFormat::Yuv420);
    let header = key_header(&seq, frame.width as u32, frame.height as u32, base_q_idx, 0);
    let payload = match forward {
        Some(forward) => encode_frame_on_gpu(&seq, &header, &frame, forward)?,
        None => encode_frame(&seq, &header, intra::frame_chooser(&frame, &seq, &header)?)?,
    };
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    out.extend(write_obu(ObuType::ClosedLoopKey, &payload));
    Ok(out)
}

/// Encodes a stream of key frames: a sequence header OBU, then one OBU per frame.
/// `make_chooser` builds the symbol chooser of each frame, which picks each symbol of
/// its tile data.
pub fn encode_stream<S: Symbols>(
    seq: &SequenceHeader,
    headers: &[FrameHeader],
    mut make_chooser: impl FnMut(usize) -> S,
) -> Result<Vec<u8>> {
    let mut out = write_obu(ObuType::SequenceHeader, &seq.write()?);
    for (i, header) in headers.iter().enumerate() {
        let chooser = make_chooser(i);
        let (tile, _ends) = encode_tile(
            seq,
            header,
            0,
            true,
            TileEncoder::new(!header.disable_cdf_update, chooser),
        )?;
        let mut payload = header.write_key_frame(seq)?;
        write_tiles(header, &mut payload, &[tile]);
        out.extend(write_obu(ObuType::ClosedLoopKey, &payload));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let y =
            (0..width * height).map(|i| ((i % width) * 2 + i / width) as u8).collect::<Vec<_>>();
        let c = vec![128u8; width * height / 4];
        (y, c.clone(), c)
    }

    /// The GPU forward transform must produce the same stream as the CPU one.
    /// Skipped when there is no Vulkan device.
    #[test]
    fn gpu_forward_matches_cpu() {
        let Ok(context) = av2_gpu::Context::new() else { return };
        for (width, height, qp) in [(64, 64, 100), (128, 128, 60), (128, 64, 160)] {
            let (y, u, v) = gradient(width, height);
            let frame = intra::Frame { y: &y, u: &u, v: &v, width, height };
            let cpu = encode_intra_frame(frame, qp).unwrap();
            let frame = intra::Frame { y: &y, u: &u, v: &v, width, height };
            let mut pass = av2_gpu::ForwardPass::new(&context).unwrap();
            let gpu = encode_intra_frame_on_gpu(frame, qp, &mut pass).unwrap();
            assert_eq!(cpu, gpu, "{width}x{height} qp {qp}");
        }
        assert_eq!(context.validation_errors(), 0);
    }
}
