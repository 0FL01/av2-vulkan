/* SPDX-License-Identifier: LGPL-2.1-or-later
 * AV2 length-delimited OBU and AV02 IVF demux for VLC 3. */
#include <vlc_common.h>
#include <vlc_demux.h>
#include <vlc_interrupt.h>
#include <math.h>
#include <av2.h>
#include "demux.h"

/* Same layout as Unit in av2-ffi/src/vlc.rs. */
typedef struct {
    size_t size;
    double fps;
    bool sequence, key, frame;
} unit_t;
extern int av2_vlc_scan(const uint8_t *, size_t, bool, bool, unit_t *);

typedef struct {
    uint64_t offset, tick;
} entry_t;

struct demux_sys_t {
    es_out_id_t *es;
    bool ivf;
    double fps;
    uint64_t origin, next;
    vlc_tick_t length;
    uint64_t end;
    entry_t *index;
    size_t count;
};

/* Leave the stream untouched until we know the entire unit is available. */
static int Peek(stream_t *s, bool ivf, unit_t *unit, uint64_t *tick)
{
    const uint8_t *p;
    const size_t limit = 64u << 20;
    if (ivf) {
        ssize_t n = vlc_stream_Peek(s, &p, 12);
        if (n == 0)
            return VLC_DEMUXER_EOF;
        if (n != 12 || !GetDWLE(p) || GetDWLE(p) > limit)
            return VLC_DEMUXER_EGENERIC;
        size_t size = GetDWLE(p);
        *tick = GetQWLE(p + 4);
        if (vlc_stream_Peek(s, &p, size + 12) != (ssize_t)size + 12 ||
            av2_vlc_scan(p + 12, size, true, true, unit) != AV2_OK)
            return VLC_DEMUXER_EGENERIC;
        return VLC_DEMUXER_SUCCESS;
    }
    for (size_t size = 4096; size <= limit; size *= 2) {
        ssize_t n = vlc_stream_Peek(s, &p, size);
        if (n <= 0)
            return n == 0 ? VLC_DEMUXER_EOF : VLC_DEMUXER_EGENERIC;
        int result = av2_vlc_scan(p, n, (size_t)n < size, false, unit);
        if (result == AV2_OK)
            return VLC_DEMUXER_SUCCESS;
        if (result != AV2_EAGAIN)
            break;
    }
    return VLC_DEMUXER_EGENERIC;
}

static vlc_tick_t Time(const demux_sys_t *sys, uint64_t tick)
{
    return llround(tick * (double)CLOCK_FREQ / sys->fps);
}

/* Only closed-loop keys that carry their own sequence header are restartable.
 * Fall back to the beginning for streams with no such keys. */
static int Index(demux_t *d)
{
    demux_sys_t *sys = d->p_sys;
    uint64_t start = vlc_stream_Tell(d->s), next = 0;
    size_t capacity = 0;
    for (;;) {
        if (vlc_killed())
            return VLC_EGENERIC;
        uint64_t offset = vlc_stream_Tell(d->s), tick = next;
        unit_t u;
        int ret = Peek(d->s, sys->ivf, &u, &tick);
        if (ret == VLC_DEMUXER_EOF)
            break;
        if (ret < 0 || tick < sys->origin || tick - sys->origin > UINT32_MAX)
            return VLC_EGENERIC;
        tick -= sys->origin;
        if (!sys->count || u.key) {
            if (sys->count == capacity) {
                if (capacity >= (1u << 20))
                    return VLC_EGENERIC;
                capacity = capacity ? capacity * 2 : 32;
                entry_t *entries = realloc(sys->index, capacity * sizeof(*entries));
                if (!entries)
                    return VLC_ENOMEM;
                sys->index = entries;
            }
            sys->index[sys->count++] = (entry_t){ offset, tick };
        }
        next = __MAX(next, tick + u.frame);
        size_t bytes = u.size + (sys->ivf ? 12 : 0);
        if (vlc_stream_Read(d->s, NULL, bytes) != (ssize_t)bytes)
            return VLC_EGENERIC;
    }
    sys->length = Time(sys, next);
    sys->end = vlc_stream_Tell(d->s);
    return vlc_stream_Seek(d->s, start);
}

static int Demux(demux_t *d)
{
    demux_sys_t *sys = d->p_sys;
    uint64_t tick = sys->next;
    unit_t u;
    int ret = Peek(d->s, sys->ivf, &u, &tick);
    if (ret != VLC_DEMUXER_SUCCESS)
        return ret;
    if (tick < sys->origin || tick - sys->origin > UINT32_MAX)
        return VLC_DEMUXER_EGENERIC;
    tick -= sys->origin;
    if (sys->ivf && vlc_stream_Read(d->s, NULL, 12) != 12)
        return VLC_DEMUXER_EGENERIC;
    block_t *b = vlc_stream_Block(d->s, u.size);
    if (!b)
        return VLC_DEMUXER_EGENERIC;
    if (b->i_buffer != u.size) {
        block_Release(b);
        return VLC_DEMUXER_EGENERIC;
    }
    b->i_dts = VLC_TICK_0 + Time(sys, tick);
    b->i_pts = sys->ivf ? b->i_dts : VLC_TICK_INVALID;
    b->i_length = Time(sys, tick + u.frame) - Time(sys, tick);
    if (sys->end && vlc_stream_Tell(d->s) == sys->end)
        b->i_flags |= BLOCK_FLAG_END_OF_SEQUENCE;
    if (u.key)
        b->i_flags |= BLOCK_FLAG_TYPE_I;
    sys->next = tick + u.frame;
    es_out_SetPCR(d->out, b->i_dts);
    es_out_Send(d->out, sys->es, b);
    return VLC_DEMUXER_SUCCESS;
}

static int Control(demux_t *d, int query, va_list args)
{
    demux_sys_t *sys = d->p_sys;
    switch (query) {
    case DEMUX_CAN_SEEK:
        *va_arg(args, bool *) = sys->count != 0;
        return VLC_SUCCESS;
    case DEMUX_GET_LENGTH:
        *va_arg(args, vlc_tick_t *) = sys->length;
        return sys->length ? VLC_SUCCESS : VLC_EGENERIC;
    case DEMUX_GET_TIME:
        *va_arg(args, vlc_tick_t *) = Time(sys, sys->next);
        return VLC_SUCCESS;
    case DEMUX_GET_POSITION:
        if (!sys->length)
            return VLC_EGENERIC;
        *va_arg(args, double *) = (double)Time(sys, sys->next) / sys->length;
        return VLC_SUCCESS;
    case DEMUX_GET_FPS:
        *va_arg(args, double *) = sys->fps;
        return VLC_SUCCESS;
    case DEMUX_SET_POSITION:
    case DEMUX_SET_TIME: {
        if (!sys->count)
            return VLC_EGENERIC;
        double target = query == DEMUX_SET_TIME ? (double)va_arg(args, vlc_tick_t)
                                                : va_arg(args, double) * sys->length;
        if (!(target >= 0 && target <= sys->length))
            return VLC_EGENERIC;
        size_t i = sys->count - 1;
        while (i && Time(sys, sys->index[i].tick) > target)
            i--;
        if (vlc_stream_Seek(d->s, sys->index[i].offset))
            return VLC_EGENERIC;
        sys->next = sys->index[i].tick;
        es_out_Control(d->out, ES_OUT_SET_NEXT_DISPLAY_TIME, VLC_TICK_0 + (vlc_tick_t)target);
        return VLC_SUCCESS;
    }
    case DEMUX_CAN_PAUSE:
    case DEMUX_CAN_CONTROL_PACE:
    case DEMUX_SET_PAUSE_STATE:
    case DEMUX_GET_PTS_DELAY:
        return demux_vaControlHelper(d->s, 0, -1, 0, 1, query, args);
    default:
        return VLC_EGENERIC;
    }
}

int OpenDemux(vlc_object_t *obj)
{
    demux_t *d = (demux_t *)obj;
    const uint8_t *p;
    ssize_t n = vlc_stream_Peek(d->s, &p, 32);
    if (n < 4)
        return VLC_EGENERIC;
    bool ivf = !memcmp(p, "DKIF", 4);
    uint16_t header = 0;
    double fps;
    if (ivf) {
        if (n < 32 || memcmp(p + 8, "AV02", 4) || GetWLE(p + 4) ||
            (header = GetWLE(p + 6)) < 32 || !GetDWLE(p + 20))
            return VLC_EGENERIC;
        fps = (double)GetDWLE(p + 16) / GetDWLE(p + 20);
    } else {
        /* Don't read ahead on unrelated streams. Require an initial temporal
         * delimiter or sequence header, then parse the actual AV2 sequence. */
        size_t i = 0;
        while (i < 8 && i < (size_t)n && (p[i] & 0x80))
            i++;
        if (i > 2 || i + 1 >= (size_t)n)
            return VLC_EGENERIC;
        unsigned type = (p[i + 1] >> 2) & 31;
        if (type != 1 && !(type == 2 && i == 0 && p[0] == 1 + (p[1] >> 7)))
            return VLC_EGENERIC;
        fps = var_InheritFloat(d, "av2-fps");
    }
    demux_sys_t *sys = d->p_sys = vlc_obj_calloc(obj, 1, sizeof(*sys));
    if (!sys)
        return VLC_ENOMEM;
    sys->ivf = ivf;
    uint64_t initial = vlc_stream_Tell(d->s);
    if (header && vlc_stream_Read(d->s, NULL, header) != header)
        goto fail;
    unit_t first;
    if (Peek(d->s, ivf, &first, &sys->origin) != VLC_DEMUXER_SUCCESS || !first.sequence)
        goto fail;
    if (!ivf && !fps)
        fps = first.fps ? first.fps : 25.;
    if (!(fps >= .1 && fps <= 1000.))
        goto fail;
    sys->fps = fps;
    bool fast = false;
    if (!vlc_stream_Control(d->s, STREAM_CAN_FASTSEEK, &fast) && fast && Index(d))
        goto fail;
    es_format_t fmt;
    es_format_Init(&fmt, VIDEO_ES, VLC_CODEC_AV2);
    fmt.b_packetized = true;
    fmt.video.i_frame_rate = llround(fps * 1000000.);
    fmt.video.i_frame_rate_base = 1000000;
    sys->es = es_out_Add(d->out, &fmt);
    es_format_Clean(&fmt);
    if (!sys->es)
        goto fail;
    d->pf_demux = Demux;
    d->pf_control = Control;
    msg_Dbg(d, "AV2 %s %.6f fps, %zu seek points", ivf ? "IVF" : "OBU", fps, sys->count);
    return VLC_SUCCESS;

fail:
    if (vlc_stream_Tell(d->s) != initial && vlc_stream_Seek(d->s, initial))
        msg_Warn(d, "Cannot rewind invalid AV2 stream");
    free(sys->index);
    return VLC_EGENERIC;
}

void CloseDemux(vlc_object_t *obj)
{
    demux_t *d = (demux_t *)obj;
    free(d->p_sys->index);
}
