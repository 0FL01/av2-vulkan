# Converting files

`av2conv <input> <output.mkv>` converts a video file to AV2 to store it in less space. It runs
`ffmpeg` and `ffprobe`, which need `docker/ffmpeg-av2.patch`, so it is meant to run in the image:

    docker build -f docker/Dockerfile -t 0fl01/av2-vulkan-encode .
    docker run --rm --init --device /dev/dri -v "$PWD:/w" -w /w 0fl01/av2-vulkan-encode in.mkv out.mkv

`scripts/av2` does that for files and directories. `AV2_IMAGE` and `AV2_GPU` select another image
and device for it.

## Steps

1. `ffprobe` lists the packets of the video. Files without times, like AVI, are first copied to
   Matroska with the times that follow from the order of the pictures.
2. `plan.rs` divides the video into parts of about ten seconds. They begin at key frames of the source
   where there is one near, as these are mostly new scenes, which need a key frame anyway.
3. Up to five parts are encoded at the same time, or fewer if the memory does not suffice (about
   2 GB each at 1080p). Each gets its pictures from an `ffmpeg` of its own, which also tells when each
   is shown, so variable frame rates are kept.
4. Each part is decoded again on the device and compared with the source. Something that cannot be
   decoded is an error. The last line has the PSNR of luma over all pictures and of the worst one,
   which shows damage that an average hides. This takes a few percent of the time.
5. The first five parts are from all over the video. If these do not get smaller than 95% of the
   source (`--least`), the conversion stops with exit status 3. The same holds for the whole video.
6. `mkv.rs` writes the video, and `ffmpeg` adds the other streams. Audio is copied; PCM becomes FLAC,
   which loses nothing. Text subtitles of MP4 become SRT. Pictures of covers are left out.

The parts are in `.<output>.av2parts` next to the output until it is complete. After an interruption
the next run with the same settings uses those that were done.

## Quality

`-q` is the quantizer index for 8 bits, 150 unless it is given. In two minutes of a cartoon in 1080p,
that made the video 3.4 times smaller with a VMAF of 95.7. 10 bits get 48 more, which is the same
distance between levels. 8 bits stay 8 bits. 4:2:2 and 4:4:4 become 4:2:0.

## AV2 in Matroska

The [VLC 3 plugin](../contrib/vlc-av2/README.md) plays the resulting MKV directly,
with the original timing, selectable audio and subtitles. It uses VLC's own
Matroska demuxer; the patched FFmpeg is not needed for playback.

There is no official mapping yet. This one follows that of AV1, with the contents that the
[draft for MP4](https://github.com/AOMediaCodec/av2-isobmff) of the Alliance for Open Media has (as of
December 2026):

- The codec is `V_AV2`.
- `CodecPrivate` is the content of the `av2C` box: a byte with the version (0), the number of OBUs
  minus 1, and the sequence header in the length delimited format. AVM writes an older form.
- A block is one temporal unit in the length delimited format, without the temporal delimiter. Key
  frames also have the sequence header.
- Blocks are in the order of decoding, and have the time at which their frame is shown, as with H.264.
- The colors, their range and the shape of samples are in the track. The draft does not allow the OBU
  for them in the stream.

If the final mapping differs, a file can be changed without encoding it again. The stream in it is
standard AV2. `ffmpeg -i x.mkv -map 0:v -c copy x.ivf` of the image takes it out for `avmdec` or
`av2play`.
