//! Decodes whole frames on the GPU and compares them with the CPU decoder, which
//! is itself tested against the reference decoder on the same streams.
use av2_bitstream::ObuIter;
use av2_decoder::{Decoder as CpuDecoder, FrameStore, Stage};
use av2_gpu::{Context, Decoder, Downloader, Error, FramePass};
use common::{differences, frames, streams};
use std::sync::{Mutex, MutexGuard};

mod common;

/// The driver of a Radeon 7900 XT was reset while several of these tests ran at the same time
/// (see docs/backlog.md), so each has the device for itself.
fn turn() -> MutexGuard<'static, ()> {
    static DEVICE: Mutex<()> = Mutex::new(());
    DEVICE.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn frames_match_the_cpu_decoder() {
    let _turn = turn();
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut pass = FramePass::new(&context, 1).unwrap();
    let mut wrong = Vec::new();
    let mut count = 0;
    for path in streams() {
        let mut frames = frames(&path).into_iter();
        let mut store = FrameStore::default();
        for obu in ObuIter::new(&std::fs::read(&path).unwrap()) {
            let decode = |coded: &_, refs: &[_]| {
                let expected = frames.next().unwrap();
                count += 1;
                let mut result = None;
                for (stage, planes) in &expected.stages {
                    if matches!(stage, Stage::Reconstruction | Stage::Restoration) {
                        let decoded = pass.run(coded, refs, *stage)?;
                        let found = differences(&decoded.picture.read()?, planes);
                        let name = &expected.name;
                        wrong.extend(found.iter().map(|d| format!("{name}: {stage:?} {d}")));
                        result = Some(decoded);
                    }
                }
                Ok::<_, Error>(result.unwrap())
            };
            store.decode(Some(&obu.unwrap()), decode).unwrap();
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
    println!("{count} frames match on {}", context.device_name());
}

/// A cut of `Wikipedia_1920x1080p30_screen` from the public AV2 sample streams, up to
/// its frame 19: the first of many inter frames with intra block copy. Until the input
/// of the prediction stage was planned with the motion of all blocks, the GPU decoder
/// copied from the wrong samples from that frame on. The output of the CPU decoder has
/// the FNV-1a hash below, which is also that of the output of AVM's decoder.
#[test]
fn copies_in_inter_frames_match_the_cpu_decoder() {
    let _turn = turn();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/intrabc_inter.obu");
    let data = std::fs::read(path).unwrap();
    let mut model = CpuDecoder::default();
    let (mut shown, mut raw) = (Vec::new(), Vec::new());
    let mut keep = |frame: &std::sync::Arc<av2_decoder::Frame>| {
        frame.write_raw(frame.bit_depth > 8, &mut raw);
        shown.push(frame.clone());
    };
    for obu in ObuIter::new(&data) {
        for frame in model.decode(&obu.unwrap()).unwrap() {
            keep(&frame);
        }
    }
    for frame in model.finish().unwrap() {
        keep(&frame);
    }
    let hash = raw.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    assert_eq!(
        hash,
        0x7d73_0fb5_721b_1029,
        "the CPU decoder changed on this stream ({hash:016x}, {} bytes)",
        raw.len()
    );

    let context = Context::new().expect("this test needs a Vulkan device");
    let mut decoder = Decoder::new(&context).unwrap();
    let mut actual = Vec::new();
    for obu in ObuIter::new(&data) {
        actual.extend(decoder.decode(&obu.unwrap()).unwrap());
    }
    actual.extend(decoder.finish().unwrap());
    assert_eq!(actual.len(), shown.len());
    let mut wrong = Vec::new();
    for (i, (actual, expected)) in actual.iter().zip(&shown).enumerate() {
        let found = differences(&actual.read().unwrap(), &expected.planes);
        wrong.extend(found.iter().map(|d| format!("picture {i}: {d}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}

/// The decoder with threads and several frames in flight shows the same pictures.
#[test]
fn shown_pictures_match_the_cpu_decoder() {
    let _turn = turn();
    let context = Context::new().expect("this test needs a Vulkan device");
    let downloader = Downloader::new(&context);
    let mut wrong = Vec::new();
    for path in streams() {
        let data = std::fs::read(&path).unwrap();
        let mut model = CpuDecoder::default();
        let mut decoder = Decoder::new(&context).unwrap();
        let (mut expected, mut actual) = (Vec::new(), Vec::new());
        for obu in ObuIter::new(&data) {
            let obu = obu.unwrap();
            expected.extend(model.decode(&obu).unwrap());
            actual.extend(decoder.decode(&obu).unwrap());
        }
        expected.extend(model.finish().unwrap());
        actual.extend(decoder.finish().unwrap());
        assert_eq!(actual.len(), expected.len(), "{}", path.display());
        let copies: Vec<_> = actual.iter().map(|p| downloader.start(p).unwrap()).collect();
        for (i, (copy, expected)) in copies.iter().zip(&expected).enumerate() {
            for (plane, expected) in copy.planes().unwrap().iter().zip(&expected.planes) {
                assert_eq!((plane.width, plane.height), (expected.width, expected.height));
                let row = |y: usize| {
                    let row = &plane.data[y * plane.stride..];
                    let sample = |x: usize| match copy.bit_depth {
                        ..=8 => row[x].into(),
                        _ => u16::from_le_bytes([row[2 * x], row[2 * x + 1]]),
                    };
                    (0..plane.width).map(sample).collect::<Vec<_>>()
                };
                let y = (0..plane.height).find(|&y| row(y) != expected.row(y));
                wrong.extend(y.map(|y| format!("{} copy {i}, row {y}", path.display())));
            }
        }
        for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            let found = differences(&actual.read().unwrap(), &expected.planes);
            wrong.extend(found.iter().map(|d| format!("{} picture {i}: {d}", path.display())));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}

#[test]
fn shared_present_context_and_zero_copy_picture_accessors() {
    let _turn = turn();
    use ash::vk;

    let context = Context::with_present(None, &[], &[])
        .expect("this test needs a Vulkan compute+graphics GPU");
    let _entry = context.entry();
    let instance = context.instance();
    let physical = context.physical_device();
    assert_ne!(physical, vk::PhysicalDevice::null());
    let _device = context.device();
    assert!(context.memory_properties().memory_type_count > 0);
    let (family, _queue) = context.graphics_queue();
    let props = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let flags = props[family as usize].queue_flags;
    assert!(
        flags.contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS),
        "expected COMPUTE | GRAPHICS queue, got {flags:?}"
    );

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/intrabc_inter.obu");
    let data = std::fs::read(path).unwrap();
    let mut decoder = Decoder::new(&context).unwrap();
    let mut pictures = Vec::new();
    for obu in ObuIter::new(&data) {
        pictures.extend(decoder.decode(&obu.unwrap()).unwrap());
    }
    pictures.extend(decoder.finish().unwrap());
    assert!(!pictures.is_empty());

    let pic = &pictures[0];
    pic.wait_ready().unwrap();
    assert_ne!(pic.raw_buffer(), vk::Buffer::null());
    let (strides, offsets) = pic.plane_strides_and_offsets();
    let planes = pic.read().unwrap();
    let mut expected_offset = 0i32;
    for (i, plane) in planes.iter().take(3).enumerate() {
        assert_eq!(strides[i], plane.stride as i32, "plane {i} stride mismatch");
        assert_eq!(offsets[i], expected_offset, "plane {i} offset mismatch");
        expected_offset += plane.data.len() as i32;
    }
    assert_eq!(context.validation_errors(), 0);
}

fn rewrite_seq_bit_depth_12(stream: &[u8]) -> Vec<u8> {
    use av2_bitstream::{BitReader, ObuType, write_obu};
    let mut out = Vec::with_capacity(stream.len() + 2);
    for obu in ObuIter::new(stream) {
        let obu = obu.unwrap();
        if obu.header.obu_type != ObuType::SequenceHeader {
            out.extend(write_obu(obu.header.obu_type, obu.payload));
            continue;
        }
        let mut r = BitReader::new(obu.payload);
        let _seq_header_id = r.uvlc().unwrap();
        let _profile_idc = r.f(5).unwrap();
        let single = r.flag().unwrap();
        let level_idx = r.f(5).unwrap();
        if level_idx > 3 && !single {
            let _tier = r.flag().unwrap();
        }
        let _chroma_idc = r.uvlc().unwrap();
        let idc_start = r.position();
        let _old_idc = r.uvlc().unwrap();
        let idc_end = r.position();

        let mut bits = Vec::new();
        let mut reader = BitReader::new(obu.payload);
        for _ in 0..idc_start {
            bits.push(reader.flag().unwrap());
        }
        // uvlc(2) = 011
        bits.extend([false, true, true]);
        reader.skip(idc_end - idc_start).unwrap();
        while reader.remaining() > 0 {
            bits.push(reader.flag().unwrap());
        }
        while bits.last() == Some(&false) {
            bits.pop();
        }
        while !bits.len().is_multiple_of(8) {
            bits.push(false);
        }
        let mut payload = vec![0u8; bits.len() / 8];
        for (i, b) in bits.into_iter().enumerate() {
            if b {
                payload[i / 8] |= 1 << (7 - i % 8);
            }
        }
        out.extend(write_obu(ObuType::SequenceHeader, &payload));
    }
    out
}

#[test]
fn twelve_bit_stream_matches_cpu_decoder() {
    let _turn = turn();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../av2-decoder/tests/data/10bit.obu");
    let data = rewrite_seq_bit_depth_12(&std::fs::read(path).unwrap());

    let mut cpu = CpuDecoder::default();
    let mut expected = Vec::new();
    for obu in ObuIter::new(&data) {
        expected.extend(cpu.decode(&obu.unwrap()).unwrap());
    }
    expected.extend(cpu.finish().unwrap());
    assert!(!expected.is_empty());
    assert_eq!(expected[0].bit_depth, 12);

    let context = Context::new().expect("this test needs a Vulkan device");
    let mut gpu = Decoder::new(&context).unwrap();
    let mut actual = Vec::new();
    for obu in ObuIter::new(&data) {
        actual.extend(gpu.decode(&obu.unwrap()).unwrap());
    }
    actual.extend(gpu.finish().unwrap());
    assert_eq!(actual.len(), expected.len());
    let mut wrong = Vec::new();
    for (i, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert_eq!(actual.bit_depth, 12);
        let found = differences(&actual.read().unwrap(), &expected.planes);
        wrong.extend(found.iter().map(|d| format!("12-bit frame {i}: {d}")));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(context.validation_errors(), 0);
}

#[test]
fn mutated_streams_do_not_panic_or_fail_validation() {
    let _turn = turn();
    let corpus: Vec<Vec<u8>> = streams().into_iter().map(|p| std::fs::read(p).unwrap()).collect();
    assert!(!corpus.is_empty());
    let context = Context::new().expect("this test needs a Vulkan device");
    let mut state = 0x517c_c1b7_2722_0a95u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    const MAX_PIXELS: u64 = 256 * 256;

    for round in 0..25 {
        let base = &corpus[round % corpus.len()];
        let mut mutated = base.clone();
        let edits = 1 + (next_u64() % 4) as usize;
        for _ in 0..edits {
            if mutated.is_empty() {
                break;
            }
            match next_u64() % 5 {
                0 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated[at] ^= 1u8 << (next_u64() % 8);
                }
                1 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated[at] = next_u64() as u8;
                }
                2 => {
                    let len = (next_u64() as usize) % mutated.len();
                    mutated.truncate(len);
                }
                3 => {
                    let at = (next_u64() as usize) % mutated.len();
                    mutated.remove(at);
                }
                _ => {
                    let other = &corpus[(next_u64() as usize) % corpus.len()];
                    if other.len() > 8 {
                        let start = (next_u64() as usize) % (other.len() - 8);
                        let at = (next_u64() as usize) % mutated.len();
                        mutated.splice(at..at, other[start..start + 8].iter().copied());
                    }
                }
            }
        }

        let mut decoder = Decoder::with_max_frame_pixels(&context, MAX_PIXELS).unwrap();
        for obu in ObuIter::new(&mutated) {
            let Ok(obu) = obu else { break };
            if decoder.decode(&obu).is_err() {
                break;
            }
        }
        let _ = decoder.finish();
    }
    assert_eq!(context.validation_errors(), 0);
}
