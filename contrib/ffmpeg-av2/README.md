# FFmpeg integration for av2-vulkan

`libav2dec.c` is an FFmpeg `FFCodec` decoder wrapper for AV2 using the
`av2-vulkan` C library (`crates/av2-ffi`, header `crates/av2-ffi/include/av2.h`).
It is modeled on FFmpeg's `libavcodec/libdav1d.c`, supports both GPU (Vulkan
compute) and CPU backends, preserves PTS across frame reordering via
`av2_send_data_with_pts`, and keeps the Vulkan context warm across seeks via
`av2_decoder_flush`.

It has been syntax-checked with `gcc -std=c11 -Wall -Wextra -Werror` against
minimal FFmpeg stub headers, but has **not** yet been compiled inside a full
FFmpeg source tree.

## 1. Build and install `libav2`

```sh
cargo build --release -p av2-ffi
```

Produces `libav2.so` / `av2.dll` and `libav2.a` / `av2.lib` under
`target/release/`, with header `crates/av2-ffi/include/av2.h` and pkg-config
template `crates/av2-ffi/av2.pc.in`.

Install into a prefix (e.g. `/usr/local`):

```sh
install -Dm644 crates/av2-ffi/include/av2.h /usr/local/include/av2.h
install -Dm755 target/release/libav2.so /usr/local/lib/libav2.so
sed 's|^prefix=.*|prefix=/usr/local|' crates/av2-ffi/av2.pc.in > /usr/local/lib/pkgconfig/av2.pc
```

## 2. Wire `libav2dec.c` into FFmpeg

1. Copy `libav2dec.c` to `libavcodec/libav2dec.c`.
2. In `configure`:
   - Add `libav2` to `EXTERNAL_LIBRARY_LIST`.
   - Add `libav2_decoder_select="av2_parser"` (if your tree has an AV2 parser)
     and `enabled libav2 && require_pkg_config libav2 "av2 >= 0.1.0" av2.h av2_decoder_open`.
3. In `libavcodec/Makefile`:
   ```make
   OBJS-$(CONFIG_LIBAV2_DECODER) += libav2dec.o
   ```
4. In `libavcodec/allcodecs.c`:
   ```c
   extern const FFCodec ff_libav2_decoder;
   ```
5. Ensure `AV_CODEC_ID_AV2` is defined in `libavcodec/codec_id.h` and described
   in `libavcodec/codec_desc.c`.
6. Configure FFmpeg with `--enable-libav2` and build.

## 3. Usage

```sh
# Auto GPU with CPU fallback (default)
ffmpeg -c:v libav2 -i input.obu output.y4m

# Force CPU or pick a specific Vulkan device, with a custom pixel limit
ffmpeg -c:v libav2 -gpu 0 -i input.obu output.y4m
ffmpeg -c:v libav2 -gpu 2 -gpu_name "7900" -max_frame_pixels 33177600 -i input.obu output.y4m
```

### Decoder options

| Option | Default | Description |
| --- | --- | --- |
| `gpu` | `1` | `0`: CPU only, `1`: GPU if available else CPU, `2`: GPU only |
| `gpu_name` | `NULL` | Only use a Vulkan device whose name contains this substring |
| `max_frame_pixels` | `0` | Maximum allowed luma pixels per frame (`0` = library default) |
