#version 450

// Samples one plane of 16-bit samples, packed two per 32-bit word.
layout(push_constant) uniform PC {
    ivec4 stride;  // row stride of the Y, U, V planes, in samples
    ivec4 offset;  // starting offset of the Y, U, V planes, in samples
    ivec2 size;    // visible luma size
    ivec2 misc;    // x: bits per sample, y: AV2_PIXEL_LAYOUT_*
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
    ivec2 pos = ivec2(uv * vec2(pc.size));
    float maxv = float((1u << uint(pc.misc.x)) - 1u);
    float s = maxv / 255.0;  // scale of one 8-bit step at this bit depth
    // Limited range: Y in [16, 235], C in [16, 240], in 8-bit units.
    float yy = clamp((float(sample_y(pos)) - 16.0 * s) / (219.0 * s), 0.0, 1.0);
    float cb = 0.0, cr = 0.0;
    if (pc.misc.y != 1) {  // not monochrome
        ivec2 ss = ivec2(0, 0);
        if (pc.misc.y == 2) ss = ivec2(1, 1);       // I420
        else if (pc.misc.y == 3) ss = ivec2(1, 0);  // I422
        ivec2 cpos = pos >> ss;
        cb = clamp((float(sample_u(cpos)) - 128.0 * s) / (224.0 * s), -0.5, 0.5);
        cr = clamp((float(sample_v(cpos)) - 128.0 * s) / (224.0 * s), -0.5, 0.5);
    }
    // BT.709 limited range to RGB.
    float r = yy + 1.5748 * cr;
    float g = yy - 0.1873 * cb - 0.4681 * cr;
    float b = yy + 1.8556 * cb;
    out_color = vec4(clamp(r, 0.0, 1.0), clamp(g, 0.0, 1.0), clamp(b, 0.0, 1.0), 1.0);
}
