#!/usr/bin/env python3
"""Exercise libVLC track switching on an av2conv file with sound and subtitles."""
import argparse
import ctypes as c
import os
from pathlib import Path

from test import (P, api, length, media_new, media_release, new, pause, play, player_new,
                  player_release, position, release, seek, state, stop, wait_for)


class Track(c.Structure):
    pass


Tracks = c.POINTER(Track)
Track._fields_ = [('id', c.c_int), ('name', c.c_char_p), ('next', Tracks)]
free_tracks = api('track_description_list_release', None, Tracks)
get_size = api('video_get_size', c.c_int, P, c.c_uint, c.POINTER(c.c_uint), c.POINTER(c.c_uint))
set_audio = api('audio_set_track', c.c_int, P, c.c_int)
get_audio = api('audio_get_track', c.c_int, P)
set_spu = api('video_set_spu', c.c_int, P, c.c_int)
get_spu = api('video_get_spu', c.c_int, P)
Audio = c.CFUNCTYPE(None, P, P, c.c_uint, c.c_int64)
audio_callbacks = api('audio_set_callbacks', None, P, Audio, P, P, P, P, P)
audio_format = api('audio_set_format', None, P, c.c_char_p, c.c_uint, c.c_uint)


def tracks(player, name):
    head = api(name + '_description', Tracks, P)(player)
    ids = []
    node = head
    while node:
        if node.contents.id >= 0:
            ids.append(node.contents.id)
        node = node.contents.next
    free_tracks(head)
    return ids


def check(path, cpu):
    samples = 0

    @Audio
    def audio(_, data, count, pts):
        nonlocal samples
        if pts > 0 and any(c.string_at(data, count * 4)):
            samples += count

    opts = [b'--vout=dummy', b'--no-video-title-show', b'--quiet', b'--no-plugins-cache']
    if cpu:
        opts.append(b'--no-av2-gpu')
    instance = new(len(opts), (c.c_char_p * len(opts))(*opts))
    assert instance
    media = media_new(instance, os.fsencode(path.resolve()))
    player = player_new(media)
    media_release(media)
    audio_callbacks(player, audio, None, None, None, None, None)
    audio_format(player, b'S16N', 48000, 2)
    try:
        assert play(player) == 0
        wait_for(lambda: position(player) > 100)
        width, height = c.c_uint(), c.c_uint()
        wait_for(lambda: get_size(player, 0, c.byref(width), c.byref(height)) == 0 and width.value)
        duration = length(player)
        sound = tracks(player, 'audio_get_track')
        subs = tracks(player, 'video_get_spu')
        print(f'{width.value}x{height.value}, {duration} ms, audio {sound}, subtitles {subs}', flush=True)
        assert duration >= 8000 and sound and subs
        pause(player, 1)
        wait_for(lambda: state(player) == 4)
        pause(player, 0)
        for track in sound:
            assert set_audio(player, track) == 0
            wait_for(lambda: get_audio(player) == track)
            before = samples
            wait_for(lambda: samples - before >= 12000)
        for track in [*subs, -1]:
            assert set_spu(player, track) == 0
            wait_for(lambda: get_spu(player) == track)
        for target in [duration * 2 // 3, duration // 4]:
            seek(player, target)
            wait_for(lambda: target <= position(player) < target + 1500)
            before = samples
            wait_for(lambda: samples - before >= 12000)
        print('Audio PCM, track switching, pause and seeks OK')
    finally:
        stop(player)
        player_release(player)
        release(instance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    check(args.clip, args.cpu)
