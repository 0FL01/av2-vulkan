/*
 * AV2 encoder wrapper using the av2-vulkan C library (libav2).
 *
 * This file is intended to be dropped into FFmpeg's libavcodec/ as libav2enc.c.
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
#include "encode.h"

typedef struct Libav2EncContext {
    AVClass *class;
    Av2Encoder *enc;
    int qp;
    int gpu;
    char *gpu_name;
} Libav2EncContext;

static av_cold int libav2_enc_init(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    Av2EncoderSettings settings;

    if (avctx->width % 64 != 0 || avctx->height % 64 != 0) {
        av_log(avctx, AV_LOG_INFO,
               "libav2enc: %dx%d is not a multiple of 64; edge-padding to %dx%d\n",
               avctx->width, avctx->height,
               (avctx->width + 63) & ~63, (avctx->height + 63) & ~63);
    }

    av2_default_encoder_settings(&settings);
    settings.width = avctx->width;
    settings.height = avctx->height;
    settings.qp = ctx->qp;
    settings.keyint = avctx->gop_size > 0 ? avctx->gop_size : 30;
    settings.use_gpu = ctx->gpu;
    settings.gpu_name = ctx->gpu_name;

    if (av2_encoder_open(&ctx->enc, &settings) != AV2_OK) {
        av_log(avctx, AV_LOG_ERROR, "Failed to open av2-vulkan encoder\n");
        return AVERROR_EXTERNAL;
    }
    return 0;
}

static int libav2_encode_frame(AVCodecContext *avctx, AVPacket *pkt,
                               const AVFrame *frame, int *got_packet)
{
    Libav2EncContext *ctx = avctx->priv_data;
    Av2Packet out;
    int force_key;
    int ret;

    if (!frame) {
        *got_packet = 0;
        return 0;
    }

    force_key = (frame->flags & AV_FRAME_FLAG_KEY) || frame->pict_type == AV_PICTURE_TYPE_I;
    memset(&out, 0, sizeof(out));
    ret = av2_encoder_encode_i420(ctx->enc,
                                  frame->data[0], (ptrdiff_t)frame->linesize[0],
                                  frame->data[1], (ptrdiff_t)frame->linesize[1],
                                  frame->data[2], (ptrdiff_t)frame->linesize[2],
                                  frame->pts, force_key, &out);
    if (ret != AV2_OK) {
        const char *err = av2_encoder_last_error(ctx->enc);
        av_log(avctx, AV_LOG_ERROR, "av2 encode error: %s\n", err ? err : "unknown error");
        return AVERROR_EXTERNAL;
    }

    ret = ff_get_encode_buffer(avctx, pkt, (int64_t)out.size, 0);
    if (ret < 0) {
        av2_packet_unref(&out);
        return ret;
    }
    memcpy(pkt->data, out.data, out.size);
    pkt->pts = out.pts;
    pkt->dts = out.pts;
    if (out.is_keyframe)
        pkt->flags |= AV_PKT_FLAG_KEY;
    av2_packet_unref(&out);
    *got_packet = 1;
    return 0;
}

static av_cold int libav2_enc_close(AVCodecContext *avctx)
{
    Libav2EncContext *ctx = avctx->priv_data;
    if (ctx->enc) {
        av2_encoder_close(ctx->enc);
        ctx->enc = NULL;
    }
    return 0;
}

#define OFFSET(x) offsetof(Libav2EncContext, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption libav2_enc_options[] = {
    { "qp", "Quantizer index (0..255)",
      OFFSET(qp), AV_OPT_TYPE_INT, { .i64 = 100 }, 0, 255, VE },
    { "gpu", "GPU encode mode (0: CPU, 1: auto, 2: GPU only)",
      OFFSET(gpu), AV_OPT_TYPE_INT, { .i64 = 1 }, 0, 2, VE },
    { "gpu_name", "Select Vulkan device whose name contains this substring",
      OFFSET(gpu_name), AV_OPT_TYPE_STRING, { .str = NULL }, 0, 0, VE },
    { NULL }
};

static const AVClass libav2_enc_class = {
    .class_name = "libav2 encoder",
    .item_name  = av_default_item_name,
    .option     = libav2_enc_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFCodec ff_libav2_encoder = {
    .p.name         = "libav2",
    CODEC_LONG_NAME("av2-vulkan AV2 encoder"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_AV2,
    .p.pix_fmts     = (const enum AVPixelFormat[]){ AV_PIX_FMT_YUV420P, AV_PIX_FMT_NONE },
    .p.priv_class   = &libav2_enc_class,
    .priv_data_size = sizeof(Libav2EncContext),
    .init           = libav2_enc_init,
    .close          = libav2_enc_close,
    FF_CODEC_ENCODE_CB(libav2_encode_frame),
};
