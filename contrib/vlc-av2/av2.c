/*****************************************************************************
 * av2.c: AV2 decoder module for VLC, using the av2-vulkan C library
 *****************************************************************************
 * Modeled on modules/codec/dav1d.c, but decoding through libav2 (the
 * av2-vulkan project: https://github.com/fer-marino/av2-vulkan), using Vulkan or the CPU.
 *
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation; either version 2.1 of the License, or
 * (at your option) any later version.
 *****************************************************************************/

#ifdef HAVE_CONFIG_H
# include "config.h"
#endif

#include <vlc_common.h>
#include <vlc_plugin.h>
#include <vlc_codec.h>

#include <av2.h>

#include "demux.h"

extern bool av2_vlc_device(const Av2Decoder *, char *, size_t);

static int  OpenDecoder(vlc_object_t *);
static void CloseDecoder(vlc_object_t *);

vlc_module_begin()
    set_shortname("av2")
    set_description("AV2 Vulkan / CPU video decoder")
    set_capability("video decoder", 190)
    set_callbacks(OpenDecoder, CloseDecoder)
    set_subcategory(SUBCAT_INPUT_VCODEC)
    add_bool("av2-gpu", true, "Use Vulkan compute for AV2 decoding", NULL, false)
    add_string("av2-device", NULL, "Vulkan device name substring", NULL, true)
    add_submodule()
    set_description("AV2 raw OBU and IVF demuxer")
    set_capability("demux", 250)
    add_shortcut("av2obu", "av2ivf")
    set_callbacks(OpenDemux, CloseDemux)
    set_subcategory(SUBCAT_INPUT_DEMUX)
    add_float_with_range("av2-fps", 0., 0., 1000., "Raw AV2 frame rate (0: automatic)", NULL, false)
    add_submodule()
    set_description("AV2 Matroska track support")
    set_capability("demux", 60)
    add_shortcut("mkv", "av2mkv")
    set_callbacks(OpenMatroska, CloseMatroska)
vlc_module_end()

struct decoder_sys_t
{
    Av2Decoder *dec;
    uint32_t sar_num, sar_den;
    uint8_t primaries, transfer, matrix, full_range;
    bool format_set;
    bool configured;
    int width;
    int height;
    int bpc;
    int layout;
    date_t display;
    unsigned queued;
};

static vlc_fourcc_t ChromaOf(const Av2Picture *pic)
{
    static const vlc_fourcc_t table[5][3] = {
        [AV2_PIXEL_LAYOUT_I400] = { VLC_CODEC_GREY, VLC_CODEC_GREY_10L, VLC_CODEC_GREY_12L },
        [AV2_PIXEL_LAYOUT_I420] = { VLC_CODEC_I420, VLC_CODEC_I420_10L, VLC_CODEC_I420_12L },
        [AV2_PIXEL_LAYOUT_I422] = { VLC_CODEC_I422, VLC_CODEC_I422_10L, VLC_CODEC_I422_12L },
        [AV2_PIXEL_LAYOUT_I444] = { VLC_CODEC_I444, VLC_CODEC_I444_10L, VLC_CODEC_I444_12L },
    };
    if (pic->layout < 1 || pic->layout > 4)
        return 0;
    int col = pic->bpc == 8 ? 0 : pic->bpc == 10 ? 1 : pic->bpc == 12 ? 2 : -1;
    if (col < 0)
        return 0;
    return table[pic->layout][col];
}

static int UpdateFormat(decoder_t *dec, const Av2Picture *pic)
{
    decoder_sys_t *p_sys = dec->p_sys;
    video_format_t *v = &dec->fmt_out.video;

    v->i_visible_width  = pic->width;
    v->i_visible_height = pic->height;
    v->i_width  = (pic->width  + 1) & ~1;
    v->i_height = (pic->height + 1) & ~1;
    dec->fmt_out.i_codec = ChromaOf(pic);
    if (unlikely(dec->fmt_out.i_codec == 0))
        return -1;
    v->i_chroma = dec->fmt_out.i_codec;
    switch (pic->color_primaries)
    {
        case 1:  v->primaries = COLOR_PRIMARIES_BT709; break;
        case 5:  v->primaries = COLOR_PRIMARIES_BT601_625; break;
        case 6:  v->primaries = COLOR_PRIMARIES_BT601_525; break;
        case 9:  v->primaries = COLOR_PRIMARIES_BT2020; break;
        default: v->primaries = COLOR_PRIMARIES_UNDEF; break;
    }
    switch (pic->transfer_characteristics)
    {
        case 1:  v->transfer = TRANSFER_FUNC_BT709; break;
        case 13: v->transfer = TRANSFER_FUNC_SRGB; break;
        case 16: v->transfer = TRANSFER_FUNC_SMPTE_ST2084; break;
        case 18: v->transfer = TRANSFER_FUNC_HLG; break;
        default: v->transfer = TRANSFER_FUNC_UNDEF; break;
    }
    switch (pic->matrix_coefficients)
    {
        case 1:  v->space = COLOR_SPACE_BT709; break;
        case 5:
        case 6:  v->space = COLOR_SPACE_BT601; break;
        case 9:
        case 10: v->space = COLOR_SPACE_BT2020; break;
        default: v->space = COLOR_SPACE_UNDEF; break;
    }
    v->b_color_range_full = pic->full_range;
    p_sys->primaries = pic->color_primaries;
    p_sys->transfer = pic->transfer_characteristics;
    p_sys->matrix = pic->matrix_coefficients;
    p_sys->full_range = pic->full_range;
    p_sys->sar_num = pic->sar_num;
    p_sys->sar_den = pic->sar_den;
    v->i_sar_num = v->i_sar_den = 1;
    if (pic->sar_num > 0 && pic->sar_den > 0)
    {
        v->i_sar_num = pic->sar_num;
        v->i_sar_den = pic->sar_den;
    }
    if (dec->fmt_in.i_extra)
    {
        const video_format_t *in = &dec->fmt_in.video;
        if (in->primaries != COLOR_PRIMARIES_UNDEF)
            v->primaries = in->primaries;
        if (in->transfer != TRANSFER_FUNC_UNDEF)
            v->transfer = in->transfer;
        if (in->space != COLOR_SPACE_UNDEF)
            v->space = in->space;
        v->b_color_range_full = in->b_color_range_full;
        v->chroma_location = in->chroma_location;
        v->mastering = in->mastering;
        v->lighting = in->lighting;
        if (in->i_sar_num && in->i_sar_den)
        {
            v->i_sar_num = in->i_sar_num;
            v->i_sar_den = in->i_sar_den;
        }
    }
    p_sys->width = pic->width;
    p_sys->height = pic->height;
    p_sys->bpc = pic->bpc;
    p_sys->layout = pic->layout;
    p_sys->format_set = true;
    return decoder_UpdateVideoFormat(dec);
}

/* Copies one plane from the Av2Picture into the VLC picture. Packed 8-bit
 * planes (sample_bytes == 1) are copied directly; 10/12-bit planes are 16-bit
 * little-endian. */
static void CopyPlane(picture_t *dst, int plane, const Av2Picture *src,
                      int width, int height)
{
    if (src->data[plane] == NULL)
        return;
    const uint8_t *src_pixels = src->data[plane];
    const ptrdiff_t src_stride = src->stride[plane];
    uint8_t *dst_pixels = dst->p[plane].p_pixels;
    const ptrdiff_t dst_stride = dst->p[plane].i_pitch; /* in bytes */
    for (int y = 0; y < height; y++)
        memcpy(dst_pixels + (size_t)y * dst_stride,
               src_pixels + (size_t)y * src_stride * src->sample_bytes,
               (size_t)width * src->sample_bytes);
}

static void FlushDecoder(decoder_t *dec);

static int Decode(decoder_t *dec, block_t *block)
{
    decoder_sys_t *p_sys = dec->p_sys;

    if (block && (block->i_flags & (BLOCK_FLAG_DISCONTINUITY | BLOCK_FLAG_CORRUPTED)))
        FlushDecoder(dec);
    if (block && (block->i_flags & BLOCK_FLAG_CORRUPTED))
    {
        block_Release(block);
        return VLCDEC_SUCCESS;
    }

    if (block)
    {
        /* Raw OBU has decode order but no presentation timestamps. A TU
         * can decode hidden frames or release several pictures at once. */
        if (date_Get(&p_sys->display) == VLC_TICK_INVALID)
            date_Set(&p_sys->display, block->i_dts);
        int64_t pts = block->i_pts != VLC_TICK_INVALID ? block->i_pts : AV2_NOPTS_VALUE;
        int res = AV2_OK;
        if (dec->fmt_in.i_extra)
        {
            /* Matroska stores the sequence in av2C and omits the temporal
             * delimiter of each block. Restore it without copying the block. */
            static const uint8_t delimiter[] = { 1, 8 };
            if (!p_sys->configured)
            {
                res = av2_send_data(p_sys->dec, dec->fmt_in.p_extra, dec->fmt_in.i_extra);
                p_sys->configured = res == AV2_OK;
            }
            if (res == AV2_OK)
                res = av2_send_data_with_pts(p_sys->dec, delimiter, sizeof(delimiter), pts, NULL);
        }
        if (res == AV2_OK)
            res = av2_send_data_with_pts(p_sys->dec, block->p_buffer, block->i_buffer, pts, NULL);
        if (res == AV2_ERROR)
        {
            const char *err = av2_last_error(p_sys->dec);
            msg_Warn(dec, "feed error: %s", err ? err : "unknown error");
            block_Release(block);
            return VLCDEC_SUCCESS; /* bitstream errors are recoverable */
        }
        if ((block->i_flags & BLOCK_FLAG_END_OF_SEQUENCE)
            && av2_send_data(p_sys->dec, NULL, 0) == AV2_ERROR)
        {
            const char *err = av2_last_error(p_sys->dec);
            msg_Warn(dec, "flush error: %s", err ? err : "unknown error");
        }
        block_Release(block);
    }
    else if (av2_send_data(p_sys->dec, NULL, 0) == AV2_ERROR)
    {
        const char *err = av2_last_error(p_sys->dec);
        msg_Warn(dec, "drain error: %s", err ? err : "unknown error");
    }

    for (;;)
    {
        Av2Picture pic;
        int res = av2_get_picture(p_sys->dec, &pic);
        if (res == AV2_EAGAIN)
            break;
        if (res == AV2_ERROR)
        {
            const char *err = av2_last_error(p_sys->dec);
            msg_Warn(dec, "decode error: %s", err ? err : "unknown error");
            break;
        }

        if ((!p_sys->format_set || pic.width != p_sys->width || pic.height != p_sys->height
             || pic.bpc != p_sys->bpc || pic.layout != p_sys->layout
             || pic.color_primaries != p_sys->primaries || pic.transfer_characteristics != p_sys->transfer
             || pic.matrix_coefficients != p_sys->matrix || pic.full_range != p_sys->full_range
             || pic.sar_num != p_sys->sar_num || pic.sar_den != p_sys->sar_den)
            && UpdateFormat(dec, &pic) != 0)
        {
            av2_picture_unref(&pic);
            return VLCDEC_ECRITICAL;
        }
        picture_t *out = decoder_NewPicture(dec);
        if (unlikely(out == NULL))
        {
            av2_picture_unref(&pic);
            return VLCDEC_SUCCESS;
        }
        const int ss_x = pic.layout == AV2_PIXEL_LAYOUT_I420 || pic.layout == AV2_PIXEL_LAYOUT_I422;
        const int ss_y = pic.layout == AV2_PIXEL_LAYOUT_I420;
        CopyPlane(out, 0, &pic, pic.width, pic.height);
        if (pic.layout != AV2_PIXEL_LAYOUT_I400)
        {
            CopyPlane(out, 1, &pic, (pic.width + ss_x) >> ss_x, (pic.height + ss_y) >> ss_y);
            CopyPlane(out, 2, &pic, (pic.width + ss_x) >> ss_x, (pic.height + ss_y) >> ss_y);
        }
        out->b_progressive = true;
        out->date = pic.pts != AV2_NOPTS_VALUE ? pic.pts : date_Get(&p_sys->display);
        date_Increment(&p_sys->display, 1);
        decoder_QueueVideo(dec, out);
        p_sys->queued++;
        av2_picture_unref(&pic);
    }
    return VLCDEC_SUCCESS;
}

static void FlushDecoder(decoder_t *dec)
{
    decoder_sys_t *p_sys = dec->p_sys;
    if (p_sys->dec)
        av2_decoder_flush(p_sys->dec);
    p_sys->format_set = false;
    p_sys->configured = false;
    date_Set(&p_sys->display, VLC_TICK_INVALID);
}

static int OpenDecoder(vlc_object_t *p_this)
{
    decoder_t *dec = (decoder_t *)p_this;

    if (dec->fmt_in.i_codec != VLC_CODEC_AV2)
        return VLC_EGENERIC;

    decoder_sys_t *p_sys = vlc_obj_calloc(p_this, 1, sizeof(*p_sys));
    if (!p_sys)
        return VLC_ENOMEM;

    Av2Settings settings;
    av2_default_settings(&settings);
    settings.max_frame_pixels = 8192u * 4320;
    settings.pack_8bit = 1;
    if (var_InheritBool(dec, "av2-gpu"))
    {
        char device[256];
        char *filter = var_InheritString(dec, "av2-device");
        settings.gpu_name = filter;
        settings.use_gpu = 2; /* require Vulkan so fallback is explicit */
        if (av2_decoder_open(&p_sys->dec, &settings) == AV2_OK)
        {
            if (av2_vlc_device(p_sys->dec, device, sizeof(device)))
                msg_Dbg(dec, "AV2 Vulkan compute: %s", device);
            else
            {
                av2_decoder_close(p_sys->dec);
                p_sys->dec = NULL;
            }
        }
        free(filter);
        settings.gpu_name = NULL;
        if (!p_sys->dec)
            msg_Warn(dec, "AV2 hardware Vulkan unavailable; using CPU");
    }
    if (!p_sys->dec)
    {
        settings.use_gpu = 0;
        if (av2_decoder_open(&p_sys->dec, &settings) != AV2_OK)
        {
            msg_Err(p_this, "could not open the AV2 decoder");
            return VLC_EGENERIC;
        }
        msg_Dbg(dec, "AV2 CPU decoder");
    }
    p_sys->format_set = false;
    if (dec->fmt_in.video.i_frame_rate && dec->fmt_in.video.i_frame_rate_base)
        date_Init(&p_sys->display, dec->fmt_in.video.i_frame_rate, dec->fmt_in.video.i_frame_rate_base);
    else
        date_Init(&p_sys->display, 25, 1);
    date_Set(&p_sys->display, VLC_TICK_INVALID);

    dec->fmt_out.i_codec = VLC_CODEC_I420;
    dec->fmt_out.video.i_width  = dec->fmt_in.video.i_width;
    dec->fmt_out.video.i_height = dec->fmt_in.video.i_height;
    dec->fmt_out.video.i_visible_width  = dec->fmt_in.video.i_visible_width;
    dec->fmt_out.video.i_visible_height = dec->fmt_in.video.i_visible_height;
    dec->fmt_out.video.i_frame_rate = dec->fmt_in.video.i_frame_rate;
    dec->fmt_out.video.i_frame_rate_base = dec->fmt_in.video.i_frame_rate_base;

    dec->p_sys = p_sys;
    dec->pf_decode = Decode;
    dec->pf_flush = FlushDecoder;
    return VLC_SUCCESS;
}

static void CloseDecoder(vlc_object_t *p_this)
{
    decoder_t *dec = (decoder_t *)p_this;
    decoder_sys_t *p_sys = dec->p_sys;
    msg_Dbg(dec, "AV2 queued %u pictures", p_sys->queued);
    if (p_sys->dec)
        av2_decoder_close(p_sys->dec);
}
