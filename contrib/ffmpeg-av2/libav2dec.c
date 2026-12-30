/*
 * AV2 decoder wrapper using the av2-vulkan C library (libav2).
 *
 * Modeled on FFmpeg's libavcodec/libdav1d.c. Supports GPU (Vulkan compute) and
 * CPU backends via AVOptions, preserves presentation timestamps across frame
 * reordering, and reuses the Vulkan context across seeks via av2_decoder_flush().
 *
 * Copyright (c) 2026 av2-vulkan contributors
 *
 * This file is intended to be dropped into FFmpeg's libavcodec/ as libav2dec.c.
 *
 * LGPL-2.1-or-later (compatible with FFmpeg's LGPL license).
 */

#include <stdint.h>
#include <string.h>

#include <av2.h>

#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixfmt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "decode.h"

typedef struct Libav2Context {
    AVClass *class;
    Av2Decoder *dec;
    int gpu;
    char *gpu_name;
    int64_t max_frame_pixels;
    int draining;
} Libav2Context;

static enum AVPixelFormat map_pix_fmt(const Av2Picture *pic)
{
    if (pic->bpc == 8) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY8;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P;
        default: return AV_PIX_FMT_NONE;
        }
    } else if (pic->bpc == 10) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY10LE;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P10LE;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P10LE;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P10LE;
        default: return AV_PIX_FMT_NONE;
        }
    } else if (pic->bpc == 12) {
        switch (pic->layout) {
        case AV2_PIXEL_LAYOUT_I400: return AV_PIX_FMT_GRAY12LE;
        case AV2_PIXEL_LAYOUT_I420: return AV_PIX_FMT_YUV420P12LE;
        case AV2_PIXEL_LAYOUT_I422: return AV_PIX_FMT_YUV422P12LE;
        case AV2_PIXEL_LAYOUT_I444: return AV_PIX_FMT_YUV444P12LE;
        default: return AV_PIX_FMT_NONE;
        }
    }
    return AV_PIX_FMT_NONE;
}

static void copy_plane(AVFrame *dst, int plane, const Av2Picture *src,
                       int width, int height)
{
    if (!src->data[plane])
        return;
    const uint8_t *src_bytes = (const uint8_t *)src->data[plane];
    const ptrdiff_t src_stride = src->stride[plane]; /* in 16-bit samples */
    uint8_t *dst_bytes = dst->data[plane];
    const ptrdiff_t dst_stride = dst->linesize[plane]; /* in bytes */

    if (src->bpc == 8) {
        for (int y = 0; y < height; y++) {
            const uint16_t *row = (const uint16_t *)(src_bytes + (size_t)y * (size_t)src_stride * 2);
            uint8_t *out = dst_bytes + (size_t)y * (size_t)dst_stride;
            for (int x = 0; x < width; x++)
                out[x] = (uint8_t)row[x];
        }
    } else {
        for (int y = 0; y < height; y++) {
            const uint16_t *row = (const uint16_t *)(src_bytes + (size_t)y * (size_t)src_stride * 2);
            uint8_t *out = dst_bytes + (size_t)y * (size_t)dst_stride;
            memcpy(out, row, (size_t)width * 2);
        }
    }
}

static av_cold int libav2_init(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    Av2Settings settings;

    av2_default_settings(&settings);
    settings.use_gpu = ctx->gpu;
    settings.gpu_name = ctx->gpu_name;
    settings.max_frame_pixels = ctx->max_frame_pixels > 0 ? (uint64_t)ctx->max_frame_pixels : 0;

    if (av2_decoder_open(&ctx->dec, &settings) != AV2_OK) {
        av_log(avctx, AV_LOG_ERROR, "Failed to open av2-vulkan decoder\n");
        return AVERROR_EXTERNAL;
    }
    ctx->draining = 0;
    return 0;
}

static int libav2_receive_frame(AVCodecContext *avctx, AVFrame *frame)
{
    Libav2Context *ctx = avctx->priv_data;

    for (;;) {
        Av2Picture pic;
        int ret = av2_get_picture(ctx->dec, &pic);
        if (ret == AV2_OK) {
            enum AVPixelFormat pix_fmt = map_pix_fmt(&pic);
            if (pix_fmt == AV_PIX_FMT_NONE) {
                av2_picture_unref(&pic);
                return AVERROR_INVALIDDATA;
            }
            avctx->pix_fmt = pix_fmt;
            avctx->width = pic.width;
            avctx->height = pic.height;
            avctx->coded_width = pic.coded_width;
            avctx->coded_height = pic.coded_height;

            ret = ff_get_buffer(avctx, frame, 0);
            if (ret < 0) {
                av2_picture_unref(&pic);
                return ret;
            }

            copy_plane(frame, 0, &pic, pic.width, pic.height);
            if (pic.layout != AV2_PIXEL_LAYOUT_I400) {
                int ss_x = (pic.layout == AV2_PIXEL_LAYOUT_I420 || pic.layout == AV2_PIXEL_LAYOUT_I422);
                int ss_y = (pic.layout == AV2_PIXEL_LAYOUT_I420);
                int cw = (pic.width + ss_x) >> ss_x;
                int ch = (pic.height + ss_y) >> ss_y;
                copy_plane(frame, 1, &pic, cw, ch);
                copy_plane(frame, 2, &pic, cw, ch);
            }

            frame->pts = (pic.pts != AV2_NOPTS_VALUE) ? pic.pts : AV_NOPTS_VALUE;
            frame->width = pic.width;
            frame->height = pic.height;
            frame->format = pix_fmt;
            frame->color_primaries = (enum AVColorPrimaries)pic.color_primaries;
            frame->color_trc = (enum AVColorTransferCharacteristic)pic.transfer_characteristics;
            frame->colorspace = (enum AVColorSpace)pic.matrix_coefficients;
            frame->color_range = pic.full_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
            if (pic.sar_num > 0 && pic.sar_den > 0) {
                AVRational sar = { (int)pic.sar_num, (int)pic.sar_den };
                frame->sample_aspect_ratio = sar;
                avctx->sample_aspect_ratio = sar;
            }
            av2_picture_unref(&pic);
            return 0;
        }
        if (ret == AV2_ERROR) {
            const char *err = av2_last_error(ctx->dec);
            av_log(avctx, AV_LOG_WARNING, "av2 decode error: %s\n", err ? err : "unknown error");
            return AVERROR_INVALIDDATA;
        }

        if (ctx->draining)
            return AVERROR_EOF;

        AVPacket *pkt = av_packet_alloc();
        if (!pkt)
            return AVERROR(ENOMEM);
        ret = ff_decode_get_packet(avctx, pkt);
        if (ret == AVERROR_EOF) {
            av_packet_free(&pkt);
            ctx->draining = 1;
            if (av2_send_data(ctx->dec, NULL, 0) == AV2_ERROR) {
                const char *err = av2_last_error(ctx->dec);
                av_log(avctx, AV_LOG_WARNING, "av2 flush error: %s\n", err ? err : "unknown error");
                return AVERROR_INVALIDDATA;
            }
            continue;
        }
        if (ret < 0) {
            av_packet_free(&pkt);
            return ret;
        }

        int64_t pts = (pkt->pts != AV_NOPTS_VALUE) ? pkt->pts : AV2_NOPTS_VALUE;
        int send_ret = av2_send_data_with_pts(ctx->dec, pkt->data, (size_t)pkt->size, pts, NULL);
        av_packet_free(&pkt);
        if (send_ret == AV2_ERROR) {
            const char *err = av2_last_error(ctx->dec);
            av_log(avctx, AV_LOG_WARNING, "av2 feed error: %s\n", err ? err : "unknown error");
            return AVERROR_INVALIDDATA;
        }
    }
}

static av_cold void libav2_flush(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    if (ctx->dec)
        av2_decoder_flush(ctx->dec);
    ctx->draining = 0;
}

static av_cold int libav2_close(AVCodecContext *avctx)
{
    Libav2Context *ctx = avctx->priv_data;
    if (ctx->dec) {
        av2_decoder_close(ctx->dec);
        ctx->dec = NULL;
    }
    return 0;
}

#define OFFSET(x) offsetof(Libav2Context, x)
#define VD AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_DECODING_PARAM
static const AVOption libav2_options[] = {
    { "gpu", "GPU decode mode (0: CPU, 1: auto, 2: GPU only)",
      OFFSET(gpu), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, VD },
    { "gpu_name", "Select Vulkan device whose name contains this substring",
      OFFSET(gpu_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VD },
    { "max_frame_pixels", "Maximum allowed luma pixels per frame (0 = default)",
      OFFSET(max_frame_pixels), AV_OPT_TYPE_INT64, { .i64 = 0 }, 0, INT64_MAX, VD },
    { NULL }
};

static const AVClass libav2_class = {
    .class_name = "libav2 decoder",
    .item_name  = av_default_item_name,
    .option     = libav2_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libav2_decoder = {
    .p.name         = "libav2",
    CODEC_LONG_NAME("av2-vulkan AV2 decoder"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_AV2,
    .priv_data_size = sizeof(Libav2Context),
    .init           = libav2_init,
    .close          = libav2_close,
    .flush          = libav2_flush,
    FF_CODEC_RECEIVE_FRAME_CB(libav2_receive_frame),
    .p.capabilities = AV_CODEC_CAP_DELAY | AV_CODEC_CAP_DR1,
    .p.priv_class   = &libav2_class,
};
