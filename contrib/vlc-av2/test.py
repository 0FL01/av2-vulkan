#!/usr/bin/env python3
"""Exercise the installed VLC 3 core and its real YUV output, without a GUI."""
import argparse
import ctypes as c
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'crates/av2-decoder/tests/data'
os.environ.setdefault('VLC_PLUGIN_PATH', str(ROOT / 'target/vlc/plugins'))
vlc = c.CDLL('libvlc.so.5')
P = c.c_void_p


def api(name, result, *args):
    fn = getattr(vlc, 'libvlc_' + name)
    fn.restype = result
    fn.argtypes = args
    return fn


new = api('new', P, c.c_int, c.POINTER(c.c_char_p))
release = api('release', None, P)
media_new = api('media_new_path', P, P, c.c_char_p)
media_release = api('media_release', None, P)
player_new = api('media_player_new_from_media', P, P)
player_release = api('media_player_release', None, P)
play = api('media_player_play', c.c_int, P)
stop = api('media_player_stop', None, P)
state = api('media_player_get_state', c.c_int, P)
length = api('media_player_get_length', c.c_int64, P)
position = api('media_player_get_time', c.c_int64, P)
seek = api('media_player_set_time', None, P, c.c_int64)
pause = api('media_player_set_pause', None, P, c.c_int)


def wait_for(check):
    deadline = time.monotonic() + 12
    while not check():
        if time.monotonic() > deadline:
            raise TimeoutError('VLC playback stalled')
        time.sleep(.02)


def run(path, dest, chroma, cpu, controls=False):
    opts = ['--no-audio', '--no-osd', '--no-video-title-show', '--no-drop-late-frames',
            '--no-plugins-cache', '--no-skip-frames', '--vout=yuv', '--yuv-chroma=' + chroma,
            '--yuv-file=' + str(dest), '--quiet']
    if cpu:
        opts.append('--no-av2-gpu')
    if not controls:
        opts.append('--av2-fps=30')
    instance = new(len(opts), (c.c_char_p * len(opts))(*(s.encode() for s in opts)))
    assert instance
    media = media_new(instance, os.fsencode(path))
    player = player_new(media)
    try:
        assert play(player) == 0
        if controls:
            wait_for(lambda: position(player) > 100)
            assert length(player) == 6000, length(player)
            pause(player, 1)
            wait_for(lambda: state(player) == 4)
            pause(player, 0)
            seek(player, 4100)
            wait_for(lambda: 4000 <= position(player) < 5000)
            seek(player, 700)
            wait_for(lambda: 700 <= position(player) < 1700)
            stop(player)
            assert play(player) == 0
            wait_for(lambda: 0 < position(player) < 1000)
        else:
            wait_for(lambda: state(player) in (6, 7))
            assert state(player) == 6, path
    finally:
        stop(player)
        player_release(player)
        media_release(media)
        release(instance)


def compare(path, chroma, tmp, cpu):
    ref = tmp / 'av2dec.yuv'
    result = subprocess.run([ROOT / 'target/release/av2dec', path, ref, '--info'],
                            stderr=subprocess.PIPE, text=True, check=True)
    count = int(re.search(r'av2dec: (\d+) frames', result.stderr)[1])
    dest = tmp / 'vlc.yuv'
    dest.unlink(missing_ok=True)
    run(path, dest, chroma, cpu)
    header, data = dest.read_bytes().split(b'\n', 1)
    assert header.startswith(chroma.encode()), header
    raw = ref.read_bytes()
    # The vout may redraw the same frame while waiting for the clock. Check
    # reference frame sequence in order, allowing only byte-identical redraws.
    assert count > 0 and len(raw) % count == 0, (path, count)
    step = len(raw) // count
    i = 0
    for pos in range(0, len(data), step + 6):
        assert data[pos:pos+6] == b'FRAME\n'
        frame = data[pos+6:pos+6+step]
        if frame == raw[i:i+step] and len(frame) == step:
            i += step
        else:
            assert i and frame == raw[i-step:i], (path, i, count)
    assert i == len(raw), (path, i, len(raw), count)
    print(path.name, chroma, count, 'frames bit-exact', flush=True)


def main(tmp, cpu):
    for name, chroma in [('inter/fade', 'I420'), ('inter/pyramid', 'I420'),
                         ('inter/tip_frames', 'I420'), ('inter/odd_size', 'I420'),
                         ('10bit', 'I0AL'), ('422_10bit', 'I2AL'),
                         ('444', 'I444'), ('monochrome', 'GREY')]:
        compare(DATA / (name + '.obu'), chroma, tmp, cpu)
    # Same 10->12 bit sequence-header edit as av2-ffi/tests/api.rs.
    b = (DATA / '10bit.obu').read_bytes()
    assert b[:6] == bytes.fromhex('01080d04820d')
    bits = ''.join(f'{x:08b}' for x in b[4:16])
    bits = bits[:13] + '011' + bits[14:-2]
    twelve = tmp / '12bit.obu'
    twelve.write_bytes(b[:4] + int(bits, 2).to_bytes(12, 'big') + b[16:])
    compare(twelve, 'I0CL', tmp, cpu)
    key = (DATA / 'natural.obu').read_bytes()
    ivf = tmp / 'sample.ivf'
    header = struct.pack('<4sHH4sHHIIII', b'DKIF', 0, 32, b'AV02', 208, 160, 25, 1, 6, 0)
    ivf.write_bytes(header + b''.join(struct.pack('<IQ', len(key), 30+i) + key for i in range(6)))
    compare(ivf, 'I420', tmp, cpu)
    long = tmp / 'seek.obu'
    long.write_bytes((DATA / 'inter/fade.obu').read_bytes() * 25)
    run(long, tmp / 'seek.yuv', 'I420', cpu, controls=True)
    print('duration, pause, forward/back seek, restart OK')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu', action='store_true', help='force the CPU decoder')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        main(Path(work), args.cpu)
