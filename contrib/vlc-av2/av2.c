/*****************************************************************************
 * av2.c: AV2 decoder module for VLC, using the av2-vulkan C library
 *****************************************************************************
 * Modeled on modules/codec/dav1d.c, but decoding through libav2 (the
 * av2-vulkan project: https://github.com/fer-marino/av2-vulkan), which runs
 * the sample work in Vulkan compute shaders.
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

/* VLC master does not define the AV2 fourcc yet; add it to
 * include/vlc_fourcc.h when upstreaming:
 *   #define VLC_CODEC_AV2 VLC_FOURCC('a','v','2',' ')
 */
#ifndef VLC_CODEC_AV2
# define VLC_CODEC_AV2 VLC_FOURCC('a','v','2',' ')
#endif

static int  OpenDecoder(vlc_object_t *);
static void CloseDecoder(vlc_object_t *);

vlc_module_begin()
    set_shortname("av2")
    set_description(N_("av2-vulkan AV2 video decoder (Vulkan compute)"))
    set_capability("video decoder", 190)
    set_callbacks(OpenDecoder, CloseDecoder)
    set_subcategory(SUBCAT_INPUT_VCODEC)
    add_bool("av2-gpu", true, "Decode on the GPU with Vulkan", NULL)
vlc_module_end()

typedef struct
{
    Av2Decoder *dec;
    bool use_gpu;
    bool format_set;
    int width;
    int height;
    int bpc;
    int layout;
    vlc_tick_t pts;
} decoder_sys_t;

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
    v->i_width  = (pic->width  + 0x7F) & ~0x7F;
    v->i_height = (pic->height + 0x7F) & ~0x7F;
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
    v->color_range = pic->full_range ? COLOR_RANGE_FULL : COLOR_RANGE_LIMITED;
    if (pic->sar_num > 0 && pic->sar_den > 0)
    {
        v->i_sar_num = pic->sar_num;
        v->i_sar_den = pic->sar_den;
    }
    if (!v->i_sar_num || !v->i_sar_den)
    {
        v->i_sar_num = 1;
        v->i_sar_den = 1;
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
    if (src->sample_bytes == 1)
    {
        for (int y = 0; y < height; y++)
        {
            memcpy(dst_pixels + (size_t)y * dst_stride,
                   src_pixels + (size_t)y * src_stride,
                   (size_t)width);
        }
    }
    else if (src->bpc == 8)
    {
        for (int y = 0; y < height; y++)
        {
            const uint16_t *row = (const uint16_t *)(src_pixels + (size_t)y * src_stride * 2);
            uint8_t *out = dst_pixels + (size_t)y * dst_stride;
            for (int x = 0; x < width; x++)
                out[x] = (uint8_t)row[x];
        }
    }
    else
    {
        for (int y = 0; y < height; y++)
        {
            const uint16_t *row = (const uint16_t *)(src_pixels + (size_t)y * src_stride * 2);
            uint8_t *out = dst_pixels + (size_t)y * dst_stride;
            memcpy(out, row, (size_t)width * 2);
        }
    }
}

static int Decode(decoder_t *dec, block_t *block)
{
    decoder_sys_t *p_sys = dec->p_sys;

    if (p_sys->dec == NULL)
    {
        if (block)
            block_Release(block);
        return VLCDEC_ECRITICAL;
    }

    if (block && (block->i_flags & BLOCK_FLAG_CORRUPTED))
    {
        block_Release(block);
        return VLCDEC_SUCCESS;
    }

    if (block)
    {
        p_sys->pts = block->i_pts != VLC_TICK_INVALID ? block->i_pts : block->i_dts;
        int64_t pts = p_sys->pts != VLC_TICK_INVALID ? (int64_t)p_sys->pts : AV2_NOPTS_VALUE;
        int res = av2_send_data_with_pts(p_sys->dec, block->p_buffer, block->i_buffer, pts, NULL);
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
             || pic.bpc != p_sys->bpc || pic.layout != p_sys->layout)
            && UpdateFormat(dec, &pic) != 0)
        {
            av2_picture_unref(&pic);
            return VLCDEC_ECRITICAL;
        }
        picture_t *out = decoder_NewPicture(dec);
        if (unlikely(out == NULL))
        {
            av2_picture_unref(&pic);
            return VLCDEC_EGENERIC;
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
        out->date = pic.pts != AV2_NOPTS_VALUE ? (vlc_tick_t)pic.pts : p_sys->pts;
        decoder_QueueVideo(dec, out);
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
    p_sys->width = 0;
    p_sys->height = 0;
    p_sys->bpc = 0;
    p_sys->layout = 0;
    p_sys->pts = VLC_TICK_INVALID;
}

static int OpenDecoder(vlc_object_t *p_this)
{
    decoder_t *dec = (decoder_t *)p_this;

    if (dec->fmt_in->i_codec != VLC_CODEC_AV2)
        return VLC_EGENERIC;

    decoder_sys_t *p_sys = vlc_obj_malloc(p_this, sizeof(*p_sys));
    if (!p_sys)
        return VLC_ENOMEM;

    p_sys->use_gpu = var_InheritBool(p_this, "av2-gpu");
    Av2Settings settings;
    av2_default_settings(&settings);
    settings.use_gpu = p_sys->use_gpu ? 1 : 0;
    settings.pack_8bit = 1;
    if (av2_decoder_open(&p_sys->dec, &settings) != AV2_OK)
    {
        msg_Err(p_this, "could not open the av2 decoder");
        return VLC_EGENERIC;
    }
    p_sys->format_set = false;
    p_sys->width = 0;
    p_sys->height = 0;
    p_sys->bpc = 0;
    p_sys->layout = 0;
    p_sys->pts = VLC_TICK_INVALID;

    dec->fmt_out.i_codec = VLC_CODEC_I420;
    dec->fmt_out.video.i_width  = dec->fmt_in->video.i_width;
    dec->fmt_out.video.i_height = dec->fmt_in->video.i_height;
    dec->fmt_out.video.i_visible_width  = dec->fmt_in->video.i_visible_width;
    dec->fmt_out.video.i_visible_height = dec->fmt_in->video.i_visible_height;
    dec->fmt_out.video.i_frame_rate = dec->fmt_in->video.i_frame_rate;
    dec->fmt_out.video.i_frame_rate_base = dec->fmt_in->video.i_frame_rate_base;

    dec->p_sys = p_sys;
    dec->pf_decode = Decode;
    dec->pf_flush = FlushDecoder;
    return VLC_SUCCESS;
}

static void CloseDecoder(vlc_object_t *p_this)
{
    decoder_t *dec = (decoder_t *)p_this;
    decoder_sys_t *p_sys = dec->p_sys;
    if (p_sys->dec)
        av2_decoder_close(p_sys->dec);
}
