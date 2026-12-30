# VLC integration for av2-vulkan

`av2.c` is a VLC video decoder module for AV2, modeled on VLC's own
`modules/codec/dav1d.c`, but decoding through the av2-vulkan C library
(`crates/av2-ffi`, header `crates/av2-ffi/include/av2.h`) instead of libdav2d.
The module feeds demuxed blocks to `av2_send_data_with_pts`, takes pictures with
`av2_get_picture`, and copies them into VLC pictures (our samples are always
16-bit; the module narrows to 8-bit for 8-bit streams). On seek/flush it calls
`av2_decoder_flush` so the Vulkan context and compiled pipelines stay warm.

A `pkg-config` template is provided at `crates/av2-ffi/av2.pc.in`.

It is written against the VLC 4.x codec API but has **not** been compiled
against a VLC tree yet — treat it as a ready-to-test starting point.

## Applying to a VLC source tree

1. Build the static library and note the paths:

       cargo build --release -p av2-ffi
       # -> target/release/av2.lib (Windows) or libav2.a (Linux)
       # header: crates/av2-ffi/include/av2.h

2. Copy `av2.c` into `modules/codec/` of a VLC checkout and add a plugin to
   `modules/codec/meson.build`:

       av2_dep = declare_dependency(
         include_directories: include_directories('/path/to/av2-vulkan/crates/av2-ffi/include'),
         link_args: ['/path/to/av2-vulkan/target/release/av2.lib'],  # or -lav2 with -L
       )
       shared_module('av2_plugin', 'av2.c',
         dependencies: [av2_dep],
         name_prefix: 'lib', name_suffix: 'plugin',
         install: true, install_dir: vlc_libdir / 'plugins' / 'codec')

3. The fourcc: if `VLC_CODEC_AV2` is not yet in `include/vlc_fourcc.h`, add

       #define VLC_CODEC_AV2 VLC_FOURCC('a','v','2',' ')

   and register it in `src/misc/fourcc.c` ("av2 " / "V_AV2" descriptions).
   `av2.c` has a fallback define, but demuxers need the real one.

4. Demuxer mapping (upstream work, not in this repo): MP4 `av2C` sample entry
   / `av2 ` sample entry, Matroska `V_AV2`, and the AV2-in-OBU temporal
   delimiter demuxer must set `fmt.i_codec = VLC_CODEC_AV2`. dav2d's own VLC
   module will also want AV2 eventually; this module registers at capability
   190 so an upstream dav2d-based AV2 module (200) wins if both are present.

5. Build VLC with the module and play any `.obu` (annex-B/section 5) file
   or a container with AV2 tracks.

## Longer term

VideoLAN's dav2d already lists "use more GPU decoding when possible" as a
goal. Instead of a separate VLC module, the cleanest upstream path may be to
contribute this Vulkan decode path into dav2d itself behind its API — the C
API in `crates/av2-ffi` is shaped like dav1d's for exactly that reason.
