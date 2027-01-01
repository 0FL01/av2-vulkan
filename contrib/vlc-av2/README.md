# AV2 Vulkan and CPU playback in VLC 3 (Linux)

One external `libav2_plugin.so` contains the video decoder, raw/IVF demuxer
and Matroska track adapter. It statically links `av2-ffi` with
`--no-default-features --features vlc,gpu`.
It prefers a hardware Vulkan 1.3 compute device. If the driver or device is
unavailable at open, or only software Vulkan is found, it uses the CPU decoder.
No VLC source changes, FFmpeg patch or separate `libav2.so` are needed.
The x86-64 build uses the repository's x86-64-v3 baseline.

## Flathub VLC

From the repository root with Rust 1.95+, a C compiler, pkg-config, Flatpak and
`org.videolan.VLC` stable installed:

```sh
contrib/vlc-av2/bundle.sh
flatpak install --user ./target/vlc/org.videolan.VLC.Plugin.av2.flatpak
flatpak run org.videolan.VLC --list | grep ' av2 '
flatpak run org.videolan.VLC /path/to/clip.mkv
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

## Decoder selection

```sh
flatpak run org.videolan.VLC -vvv --av2-fps=23.976 clip.obu
flatpak run org.videolan.VLC --av2-device=Radeon clip.ivf
flatpak run org.videolan.VLC --no-av2-gpu clip.obu
```

Look for `AV2 Vulkan compute:` and the device name, or `AV2 CPU decoder` in
verbose logs. `--av2-device` filters by a case-insensitive name substring.
The selection is independent of VLC's video output and hardware codec settings.
The CPU parses the bitstream; Vulkan compute shaders reconstruct the pictures.
The plugin reads back packed YUV to ordinary VLC pictures, not a zero-copy GPU
surface. A device failure during decoding does not switch backends mid-stream.

VLC can start its clock as soon as its decoder FIFO runs dry. The plugin limits
asynchronous GPU work to eight outstanding OBUs, so pictures reach VLC before
that happens. The parser acknowledges all OBUs, including those without a
picture. The same bound applies after seeking. Other GPU clients retain the
normal asynchronous behavior unless they opt in to `with_output_delay`.

## Matroska with audio and subtitles

Open the `.mkv` produced by [av2conv](../../docs/convert.md) directly. No
transcoding, extraction or FPS override is needed. The plugin recognizes one
`V_AV2` video track with `av2C` version 0 and a sequence header in CodecPrivate.
It restores the omitted temporal delimiters and uses the container timestamps,
including variable frame rates and reordered pictures. Audio, subtitles, cues,
chapters, attachments and track selection stay with VLC's native Matroska
module. Use VLC's **Audio Track** and **Subtitle Track** menus as usual.

The Flathub build includes the required `mkv` demuxer. For native installations,
check `vlc --list` for `mkv` and install the distribution's Matroska module if
missing. In verbose logs VLC 3 may print ``unknown codec id=`V_AV2'`` during
its initial scan. The adapter supplies the missing track format at registration;
look for `AV2 Matroska: native demux` and `using video decoder module "av2"`.

The probe reads up to 8 MiB for Tracks before the first Cluster. It declines
other mappings, including ambiguous multiple video tracks. The mapping used
by this project is provisional; this is not support for AV2 in MP4.

## Other formats and timing

- AV2 v1.0.0 length-prefixed raw OBUs with an initial temporal delimiter or
  sequence header, and IVF (`DKIF`/`AV02`) with one complete unit per packet.
  Detection checks the AV2 sequence header, not the filename. These two formats
  carry video only. VLC's file chooser may require
  **All files**. Drag and drop works independently of file associations.
- Raw OBU has no packet PTS. The decoder dates frames in presentation order,
  not decode order. `--av2-fps=23.976` overrides the initial content timing;
  absent both, the fallback is 25 fps. IVF uses the container clock and PTS
  relative to the first timestamp. Rates from 0.1 to 1000 Hz are supported.
- 8/10/12-bit planar gray, 4:2:0, 4:2:2 and 4:4:4 on little-endian hosts.
  Maximum raw/IVF unit size is 64 MiB, maximum frame area 8192 × 4320 pixels.
- Fast-seek raw and IVF inputs are scanned at open for duration and seek offsets. Seeking
  replays from a closed-loop key with a sequence header, or from the beginning
  if needed. Other inputs play linearly. High resolutions can be slower than
  real time on the scalar CPU decoder; try `--rate=0.4` for slow playback.

## Verification

```sh
cargo test --release -p av2-ffi --no-default-features --features vlc,gpu
cargo build --release -p av2-decoder
contrib/vlc-av2/build.sh
python3 contrib/vlc-av2/test.py
python3 contrib/vlc-av2/test.py --cpu
```

The Python test uses native `libvlc.so.5` and its `yuv` video output (no Python
VLC bindings). It compares rendered planes byte for byte with `av2dec`, including
reordering, high bit depths and IVF, and exercises duration, pause, seeks and
restart. Run on an unloaded machine: VLC's display clock can repeat or drop
frames independently of the decoder. The Rust scanner tests run without VLC.

For an installed Flatpak and a constant-size 8-bit 4:2:0 clip, check paced
playback and optionally compare every frame SHA-256 with the CPU output:

```sh
python3 contrib/vlc-av2/realtime.py --fps 23.976 --compare clip.obu
```

This streams VLC's YUV output through a pipe, with normal late-frame dropping
and no GUI. It checks hardware selection, time from first to last frame and VLC
warnings. The CPU reference runs separately, after timing. This measures the
playback path including GPU readback, not peak decoder or GUI rendering speed.

For an `av2conv` MKV with audio and subtitles (at least eight seconds, with
non-silent audio), check PCM callbacks, track selection, pause and seeking:

```sh
flatpak run --command=python3 --env=VLC_PLUGIN_PATH= org.videolan.VLC \
    -B "$PWD/contrib/vlc-av2/tracks.py" "$PWD/clip.mkv"
```

To check paced 8-bit constant-rate MKV playback with decoded audio and compare
video frames, first remux the video alone to IVF using the patched `ffmpeg`
from the conversion image. This extraction is for the test oracle only.

```sh
ffmpeg -i clip.mkv -map 0:v:0 -c copy reference.ivf
python3 contrib/vlc-av2/realtime.py --audio-track 0 --reference reference.ivf clip.mkv
```
