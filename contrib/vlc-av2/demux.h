/* SPDX-License-Identifier: LGPL-2.1-or-later */
#define VLC_CODEC_AV2 VLC_FOURCC('a','v','0','2')
int OpenDemux(vlc_object_t *);
void CloseDemux(vlc_object_t *);
int OpenMatroska(vlc_object_t *);
void CloseMatroska(vlc_object_t *);
