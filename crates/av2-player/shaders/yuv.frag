#version 450

// Samples one plane of 16-bit samples, packed two per 32-bit word.
layout(push_constant) uniform PC {
    ivec4 stride;    // row stride of the Y, U, V planes, in samples
    ivec4 offset;    // starting offset of the Y, U, V planes, in samples
    ivec4 size_fmt;  // x: width, y: height, z: bit_depth, w: AV2_PIXEL_LAYOUT_*
    ivec4 color;     // x: matrix_coefficients, y: full_range, z: 0, w: 0
} pc;

layout(set = 0, binding = 0) readonly buffer PlaneY { uint d[]; } y_plane;
layout(set = 0, binding = 1) readonly buffer PlaneU { uint d[]; } u_plane;
layout(set = 0, binding = 2) readonly buffer PlaneV { uint d[]; } v_plane;

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 out_color;

uint sample_y(ivec2 p) {
    int i = pc.offset.x + p.y * pc.stride.x + p.x;
    return (y_plane.d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
}
uint sample_u(ivec2 p) {
    int i = pc.offset.y + p.y * pc.stride.y + p.x;
    return (u_plane.d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
}
uint sample_v(ivec2 p) {
    int i = pc.offset.z + p.y * pc.stride.z + p.x;
    return (v_plane.d[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
}

void main() {
    ivec2 pos = ivec2(uv * vec2(pc.size_fmt.xy));
    float maxv = float((1u << uint(pc.size_fmt.z)) - 1u);
    float s = maxv / 255.0;  // scale of one 8-bit step at this bit depth
    bool full_range = pc.color.y != 0;
    int mc = pc.color.x;

    float r, g, b;
    if (mc == 0) {
        // CICP Identity (GBR): plane 0 = G, plane 1 = B, plane 2 = R.
        float gy = full_range
            ? clamp(float(sample_y(pos)) / maxv, 0.0, 1.0)
            : clamp((float(sample_y(pos)) - 16.0 * s) / (219.0 * s), 0.0, 1.0);
        if (pc.size_fmt.w == 1) {
            r = gy; g = gy; b = gy;
        } else {
            float gb = full_range
                ? clamp(float(sample_u(pos)) / maxv, 0.0, 1.0)
                : clamp((float(sample_u(pos)) - 16.0 * s) / (219.0 * s), 0.0, 1.0);
            float gr = full_range
                ? clamp(float(sample_v(pos)) / maxv, 0.0, 1.0)
                : clamp((float(sample_v(pos)) - 16.0 * s) / (219.0 * s), 0.0, 1.0);
            r = gr; g = gy; b = gb;
        }
    } else {
        float yy = full_range
            ? clamp(float(sample_y(pos)) / maxv, 0.0, 1.0)
            : clamp((float(sample_y(pos)) - 16.0 * s) / (219.0 * s), 0.0, 1.0);
        float cb = 0.0, cr = 0.0;
        if (pc.size_fmt.w != 1) {  // not monochrome
            ivec2 ss = ivec2(0, 0);
            if (pc.size_fmt.w == 2) ss = ivec2(1, 1);       // I420
            else if (pc.size_fmt.w == 3) ss = ivec2(1, 0);  // I422
            ivec2 cpos = pos >> ss;
            float cscale = full_range ? maxv : (224.0 * s);
            cb = clamp((float(sample_u(cpos)) - 128.0 * s) / cscale, -0.5, 0.5);
            cr = clamp((float(sample_v(cpos)) - 128.0 * s) / cscale, -0.5, 0.5);
        }
        if (mc == 5 || mc == 6) {
            // BT.601
            r = yy + 1.402 * cr;
            g = yy - 0.344136 * cb - 0.714136 * cr;
            b = yy + 1.772 * cb;
        } else if (mc == 9 || mc == 10) {
            // BT.2020 NCL
            r = yy + 1.4746 * cr;
            g = yy - 0.164553 * cb - 0.571353 * cr;
            b = yy + 1.8814 * cb;
        } else {
            // Default: BT.709
            r = yy + 1.5748 * cr;
            g = yy - 0.1873 * cb - 0.4681 * cr;
            b = yy + 1.8556 * cb;
        }
    }
    out_color = vec4(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}
