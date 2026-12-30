# FFmpeg integration for av2-vulkan

`libav2dec.c` is an FFmpeg `FFCodec` decoder wrapper for AV2 using the
`av2-vulkan` C library (`crates/av2-ffi`, header `crates/av2-ffi/include/av2.h`).
It is modeled on FFmpeg's `libavcodec/libdav1d.c`, supports both GPU (Vulkan
compute) and CPU backends, uses pooled async GPU readback (`Downloader::start_u16`),
preserves PTS across frame reordering via `av2_send_data_with_pts`, propagates CICP
color metadata and SAR, supports 8/10/12-bit layouts, and keeps the Vulkan context
warm across seeks via `av2_decoder_flush`.

This directory includes:
- `libav2dec.c` — `FFCodec` decoder wrapper.
- `ffmpeg-7.1-av2.patch` — patch for FFmpeg `release/7.1` adding `AV_CODEC_ID_AV2`,
  `AV02` IVF tags, the `av2obu` raw length-delimited `.obu` demuxer, and `configure`
  / `Makefile` / `allcodecs.c` wiring.
- `build-ffmpeg.sh` — builds `av2-ffi`, clones/patches FFmpeg 7.1 into
  `target/ffmpeg`, and compiles `ffmpeg` / `ffprobe` (Linux and Windows MinGW-w64).

Verified against a real FFmpeg 7.1 build (Strawberry MinGW-w64 GCC on Windows):
bit-exact rawvideo output vs `av2dec`/`av2dec-gpu` on both `coarse.obu` (CPU & GPU)
and 1080p `clips/tears1080.obu` (33 shown frames on GPU).

## 1. Automated build (FFmpeg 7.1)

```sh
bash contrib/ffmpeg-av2/build-ffmpeg.sh
```

Produces `target/ffmpeg/ffmpeg` (or `ffmpeg.exe` with `av2.dll` next to it).

## 2. Manual installation / integration

```sh
cargo build --release -p av2-ffi
```

Produces `libav2.so` / `av2.dll` and `libav2.a` / `av2.lib` under
`target/release/`, with header `crates/av2-ffi/include/av2.h`, Windows export
list `crates/av2-ffi/av2.def`, and pkg-config template `crates/av2-ffi/av2.pc.in`.

Install into a prefix (e.g. `/usr/local`), apply `ffmpeg-7.1-av2.patch`, and copy
`libav2dec.c` to `libavcodec/libav2dec.c`. Configure FFmpeg with `--enable-libav2`
and build.

## 3. Usage

```sh
# Auto GPU with CPU fallback (default)
ffmpeg -f av2obu -c:v libav2 -i input.obu -fps_mode passthrough output.y4m

# Force CPU or pick a specific Vulkan device, with a custom pixel limit
ffmpeg -f av2obu -c:v libav2 -gpu 0 -i input.obu -fps_mode passthrough output.y4m
ffmpeg -f av2obu -c:v libav2 -gpu 2 -gpu_name "7900" -max_frame_pixels 33177600 -i input.obu -fps_mode passthrough output.y4m

# IVF containers carrying AV02 work directly
ffmpeg -c:v libav2 -i input.ivf output.y4m
```

> Note: Raw `.obu` streams carry one packet per OBU without container timestamps;
> use `-fps_mode passthrough` when writing rawvideo/Y4M so FFmpeg does not duplicate
> frames to fill gaps from hidden reference frames.

### Decoder options

| Option | Default | Description |
| --- | --- | --- |
| `gpu` | `1` | `0`: CPU only, `1`: GPU if available else CPU, `2`: GPU only |
| `gpu_name` | `NULL` | Only use a Vulkan device whose name contains this substring |
| `max_frame_pixels` | `0` | Maximum allowed luma pixels per frame (`0` = library default) |
