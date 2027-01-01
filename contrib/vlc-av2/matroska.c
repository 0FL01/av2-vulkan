/* SPDX-License-Identifier: LGPL-2.1-or-later
 * VLC 3 retains unknown Matroska video tracks but discards their CodecID and
 * CodecPrivate. Recover only the probed AV2 format at es_out_Add; leave the
 * stock demux callbacks, stream ownership, clocks and track controls intact. */
#include <vlc_common.h>
#include <vlc_demux.h>
#include <vlc_modules.h>
#include <av2.h>
#include "demux.h"

/* av2-ffi/src/vlc/matroska.rs, Colour */
typedef struct {
    uint8_t matrix, transfer, horizontal, vertical;
} colour_t;
extern int av2_vlc_mkv(const uint8_t *, size_t, const uint8_t **, size_t *, colour_t *);

typedef struct {
    es_out_t out;
    es_out_t *parent;
    module_t *module;
    es_out_id_t *video;
    vlc_tick_t target;
    colour_t colour;
    size_t size;
    uint8_t config[];
} bridge_t;

static es_out_id_t *Add(es_out_t *out, const es_format_t *fmt)
{
    bridge_t *b = (bridge_t *)out;
    if (fmt->i_cat != VIDEO_ES || fmt->i_codec != VLC_CODEC_UNKNOWN)
        return es_out_Add(b->parent, fmt);

    es_format_t video = *fmt;
    video.i_codec = VLC_CODEC_AV2;
    video.b_packetized = true;
    video.p_extra = b->config;
    video.i_extra = b->size;
    /* VLC 3 reads primaries and transfer but not MatrixCoefficients. */
    switch (b->colour.matrix) {
        case 1: video.video.space = COLOR_SPACE_BT709; break;
        case 5: case 6: case 7: video.video.space = COLOR_SPACE_BT601; break;
        case 9: case 10: video.video.space = COLOR_SPACE_BT2020; break;
    }
    switch (b->colour.transfer) {
        case 13: video.video.transfer = TRANSFER_FUNC_SRGB; break;
        case 14: case 15: video.video.transfer = TRANSFER_FUNC_BT2020; break;
    }
    if (b->colour.horizontal == 1 && b->colour.vertical == 2)
        video.video.chroma_location = CHROMA_LOCATION_LEFT;
    else if (b->colour.horizontal == 1 && b->colour.vertical == 1)
        video.video.chroma_location = CHROMA_LOCATION_TOP_LEFT;
    else if (b->colour.horizontal == 2 && b->colour.vertical == 2)
        video.video.chroma_location = CHROMA_LOCATION_CENTER;
    b->video = es_out_Add(b->parent, &video);
    return b->video;
}

static int Send(es_out_t *out, es_out_id_t *id, block_t *block)
{
    bridge_t *b = (bridge_t *)out;
    /* VLC 3 flags preroll by PTS but ends it using the next packet's DTS.
     * Future references can arrive well before the seek target. Do not let
     * their estimated DTS release still-buffered pictures from before it.
     * The native demuxer has already used the original DTS for its PCR. */
    if (id == b->video && block->i_pts >= b->target && block->i_dts < b->target)
        block->i_dts = b->target;
    return es_out_Send(b->parent, id, block);
}

static void Del(es_out_t *out, es_out_id_t *id)
{
    bridge_t *b = (bridge_t *)out;
    if (id == b->video)
        b->video = NULL;
    es_out_Del(b->parent, id);
}

static int Control(es_out_t *out, int query, va_list args)
{
    bridge_t *b = (bridge_t *)out;
    if (query == ES_OUT_SET_NEXT_DISPLAY_TIME) {
        b->target = va_arg(args, vlc_tick_t);
        return es_out_Control(b->parent, query, b->target);
    }
    if (query == ES_OUT_SET_PCR && b->target > VLC_TICK_0) {
        /* A long GOP can start more than VLC's nine-second video clock
         * bound before the seek target. Start the shared buffering clock
         * at the target, not at a keyframe that will never be displayed. */
        vlc_tick_t pcr = va_arg(args, vlc_tick_t);
        return es_out_SetPCR(b->parent, __MAX(pcr, b->target));
    }
    if (query == ES_OUT_RESET_PCR)
        b->target = VLC_TICK_INVALID;
    return es_out_vaControl(b->parent, query, args);
}

int OpenMatroska(vlc_object_t *obj)
{
    demux_t *d = (demux_t *)obj;
    const uint8_t *p, *config;
    size_t size;
    colour_t colour;
    if (vlc_stream_Peek(d->s, &p, 4) != 4 || GetDWBE(p) != 0x1a45dfa3)
        return VLC_EGENERIC;
    for (size_t want = 4096; ; want *= 2) {
        ssize_t n = vlc_stream_Peek(d->s, &p, want);
        if (n <= 0)
            return VLC_EGENERIC;
        int result = av2_vlc_mkv(p, n, &config, &size, &colour);
        if (result == AV2_OK)
            break;
        if (result != AV2_EAGAIN || (size_t)n < want || want == (8u << 20))
            return VLC_EGENERIC;
    }
    /* module_need may clear object resources on a failed probe. Keep the
     * bridge separately owned until after the nested module is unloaded. */
    bridge_t *b = malloc(sizeof(*b) + size);
    if (!b)
        return VLC_ENOMEM;
    b->out = (es_out_t){ .pf_add = Add, .pf_send = Send, .pf_del = Del, .pf_control = Control };
    b->parent = d->out;
    b->video = NULL;
    b->target = VLC_TICK_INVALID;
    b->size = size;
    b->colour = colour;
    memcpy(b->config, config, size);
    d->out = &b->out;
    /* The native Matroska module also registers mka. We deliberately don't. */
    b->module = module_need(d, "demux", "mka", true);
    if (!b->module) {
        d->out = b->parent;
        free(b);
        return VLC_EGENERIC;
    }
    msg_Dbg(d, "AV2 Matroska: native demux, %zu bytes of configuration", size);
    return VLC_SUCCESS;
}

void CloseMatroska(vlc_object_t *obj)
{
    demux_t *d = (demux_t *)obj;
    bridge_t *b = (bridge_t *)d->out;
    module_unneed(d, b->module);
    d->out = b->parent;
    free(b);
}
