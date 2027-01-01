#!/usr/bin/env python3
"""Check real-time I420 playback in the installed Flatpak without saving raw video."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile
import time
import wave


def frames(stream, size, framed):
    while True:
        if framed:
            marker = stream.readline(7)
            if not marker:
                return
            if marker != b'FRAME\n':
                raise ValueError(f'Unexpected VLC frame marker: {marker!r}')
        data = stream.read(size)
        if not data and not framed:
            return
        if len(data) != size:
            raise ValueError('Partial frame')
        yield hashlib.sha256(data).digest()


def playback(path, fps, audio, track):
    args = ['flatpak', 'run', 'org.videolan.VLC', '--no-one-instance', '-I', 'dummy',
            '--no-video-title-show', '--no-osd', '--no-spu', '--vout=yuv',
            '--yuv-file=/dev/stdout', '--play-and-exit', '-vvv']
    if audio:
        args.extend(['--aout=afile', '--audiofile-format=s16', '--audiofile-channels=2',
                     f'--audiofile-file={audio}', f'--audio-track={track}'])
    else:
        args.append('--no-audio')
    if fps:
        args.append(f'--av2-fps={fps}')
    started = time.monotonic()
    hashes = []
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen([*args, str(path.resolve())], stdout=subprocess.PIPE, stderr=log) as vlc:
            header = vlc.stdout.readline(256)
            match = re.match(rb'I420 W(\d+) H(\d+) F(\d+):(\d+) ', header)
            if not match:
                vlc.kill()
                raise ValueError(f'Expected an I420 VLC stream, got {header!r}')
            w, h, num, den = map(int, match.groups())
            size = w * h + 2 * ((w + 1) // 2) * ((h + 1) // 2)
            for digest in frames(vlc.stdout, size, True):
                last = time.monotonic()
                if not hashes:
                    first = last
                hashes.append(digest)
            if vlc.wait() or len(hashes) < 2:
                raise RuntimeError('VLC playback failed or clip too short')
        log.seek(0)
        text = log.read().decode(errors='replace')
    device = re.search(r'AV2 Vulkan compute: (.+)', text)
    queued = re.search(r'AV2 queued (\d+) pictures', text)
    if not device or not queued:
        raise RuntimeError('VLC did not use the Vulkan AV2 decoder')
    late = text.count('too late to be displayed')
    count = int(queued[1])
    actual = (count - 1) / (last - first)
    print(f'{device[1]}: {w}x{h}, startup {first-started:.3f}s, {actual:.3f}/{num/den:.3f} fps')
    print(f'Queued {queued[1]}, YUV output {len(hashes)}, late drops {late}')
    if audio:
        with wave.open(str(audio)) as pcm:
            seconds = pcm.getnframes() / pcm.getframerate()
            print(f'PCM track {track}: {seconds:.3f}s at {pcm.getframerate()} Hz')
            if not seconds or not any(any(block) for block in iter(lambda: pcm.readframes(4096), b'')):
                raise RuntimeError('No non-silent PCM samples')
    # VLC may repaint the final picture while the audio drains.
    if (late or 'buffer deadlock prevented' in text or actual < .99 * num / den
            or len(hashes) < count or any(h != hashes[count-1] for h in hashes[count:])):
        raise RuntimeError('Playback missed its real-time target')
    return size, hashes[:count], count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--fps', type=float, help='override raw OBU frame rate')
    parser.add_argument('--compare', action='store_true', help='also verify every frame with av2dec')
    parser.add_argument('--reference', type=Path, help='compare MKV against a remuxed IVF file')
    parser.add_argument('--audio-track', type=int, help='decode this zero-based track to temporary PCM')
    args = parser.parse_args()
    if args.audio_track is not None:
        cache = Path.home() / '.var/app/org.videolan.VLC/cache'
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            size, hashes, queued = playback(args.clip, args.fps, Path(tmp) / 'audio.wav', args.audio_track)
    else:
        size, hashes, queued = playback(args.clip, args.fps, None, None)
    if args.compare or args.reference:
        binary = Path(__file__).resolve().parents[2] / 'target/release/av2dec'
        with subprocess.Popen([binary, args.reference or args.clip, '-'], stdout=subprocess.PIPE) as dec:
            expected = list(frames(dec.stdout, size, False))
            if dec.wait() or queued != len(expected) or hashes != expected:
                raise RuntimeError(f'VLC output differs from av2dec ({len(expected)} frames)')
        print(f'All {queued} frame hashes match av2dec')


if __name__ == '__main__':
    main()
