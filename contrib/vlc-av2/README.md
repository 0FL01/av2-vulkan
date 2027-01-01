# AV2 software playback in VLC 3 (Linux)

One external `libav2_plugin.so` contains a demuxer and a video decoder. It
statically links `av2-ffi` with `--no-default-features --features vlc` (CPU only).
No VLC source changes, FFmpeg patch, Vulkan driver or separate `libav2.so` needed.
The x86-64 build uses the repository's x86-64-v3 baseline.

## Flathub VLC

From the repository root with Rust 1.95+, a C compiler, pkg-config, Flatpak and
`org.videolan.VLC` stable installed:

```sh
contrib/vlc-av2/bundle.sh
flatpak install --user ./target/vlc/org.videolan.VLC.Plugin.av2.flatpak
flatpak run org.videolan.VLC --list | grep ' av2 '
flatpak run org.videolan.VLC /path/to/clip.obu
```

Quit any running VLC instance first. The bundle installs a per-user extension,
not a replacement player. The VLC Flatpak exports its SDK headers and merges
extension plugins into its own search path. The script builds with the host
compiler against these headers, so use a compatible host libc/toolchain; this
is not a cross-distribution SDK build. Tested on Fedora 45 x86-64 with VLC
3.0.23, extension branch `3-5.15-25.08`. Rebuild if the extension branch changes.
Use `flatpak install --user --reinstall ./target/vlc/org.videolan.VLC.Plugin.av2.flatpak`
to replace a local build, or `flatpak uninstall --user org.videolan.VLC.Plugin.av2`
to remove it.

## Native VLC

Install VLC 3 development files (`vlc-devel` on Fedora, `libvlccore-dev` on
Debian/Ubuntu). `pkg-config --modversion vlc-plugin` should return 3.x.

```sh
contrib/vlc-av2/build.sh
export VLC_PLUGIN_PATH="$PWD/target/vlc/plugins${VLC_PLUGIN_PATH:+:$VLC_PLUGIN_PATH}"
vlc /path/to/clip.ivf
```

The native module was tested with libVLC 3.0.24. If `CARGO_TARGET_DIR` is set,
substitute it for `target` in the output paths.

## Formats and timing

- AV2 v1.0.0 length-prefixed raw OBUs with an initial temporal delimiter or
  sequence header, and IVF (`DKIF`/`AV02`) with one complete unit per packet.
  Detection checks the AV2 sequence header, not the filename. No audio,
  MP4/Matroska track mapping or AV2 encoding. VLC's file chooser may require
  **All files**. Drag and drop works independently of file associations.
- Raw OBU has no packet PTS. The decoder dates frames in presentation order,
  not decode order. `--av2-fps=23.976` overrides the initial content timing;
  absent both, the fallback is 25 fps. IVF uses the container clock and PTS
  relative to the first timestamp. Rates from 0.1 to 1000 Hz are supported.
- 8/10/12-bit planar gray, 4:2:0, 4:2:2 and 4:4:4 on little-endian hosts.
  Maximum unit size is 64 MiB, maximum frame area 8192 × 4320 pixels.
- Fast-seek inputs are scanned at open for duration and seek offsets. Seeking
  replays from a closed-loop key with a sequence header, or from the beginning
  if needed. Other inputs play linearly. High resolutions can be slower than
  real time on the scalar CPU decoder; try `--rate=0.4` for slow playback.

## Verification

```sh
cargo test --release -p av2-ffi --no-default-features --features vlc
cargo build --release -p av2-decoder
contrib/vlc-av2/build.sh
python3 contrib/vlc-av2/test.py
```

The Python test uses native `libvlc.so.5` and its `yuv` video output (no Python
VLC bindings). It compares rendered planes byte for byte with `av2dec`, including
reordering, high bit depths and IVF, and exercises duration, pause, seeks and
restart. Run on an unloaded machine: VLC's display clock can repeat or drop
frames independently of the decoder. The Rust scanner tests use both reference
corpora and run without VLC.
