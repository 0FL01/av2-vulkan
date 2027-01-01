// What the passes of the encoder that look at all areas of all superblocks share. Areas are
// the blocks that a superblock can be divided into. Mirrors src/plan.rs.

#extension GL_EXT_integer_dot_product : require
#include "lanes.glsl"

layout(constant_id = 1) const uint BIT_DEPTH = 8;
// Samples are bytes if they fit.
const uint PER_WORD = BIT_DEPTH == 8 ? 4 : 2;

struct PlaneLayout {
    uint offset; // of the first sample. There are BORDER samples around each plane.
    uint stride;
    int width;
    int height;
};
struct Found {
    int mv;      // row in the low half, column in the high half, in units of 1/8 sample
    float cost;  // without the bits for the reference. At least UNKNOWN if the area was skipped
    float error; // the squared error of luma
};
struct Pair {
    int references; // the first and 16 times the second, or -1
    int mvs[2];
};

struct Warp {
    int reference; // or -1
    float bits;    // for the vector and the model
    vec2 moved;    // the movement of the center in samples: x and y
    vec4 model;    // how the movement in x and in y changes with the distances from it in x and y
};

// The source, then the references: bytes if samples have 8 bits, or else 16 bits for each
#ifdef WRITES_SAMPLES
layout(std430, binding = 0) buffer Samples { uint samples[]; };
#else
layout(std430, binding = 0) readonly buffer Samples { uint samples[]; };
#endif
// Three for each picture
layout(std430, binding = 1) readonly buffer Layouts { PlaneLayout layouts[]; };
// x, y, width and height in bytes, and the area that this one is a part of. Larger ones first.
layout(std430, binding = 2) readonly buffer Areas { uvec2 areas[]; };
// Two vectors for each superblock and reference
#ifdef WRITES_STARTS
layout(std430, binding = 3) buffer Starts { int starts[]; };
#else
layout(std430, binding = 3) readonly buffer Starts { int starts[]; };
#endif
layout(std430, binding = 4) readonly buffer Numbers {
    float steps[5 * 5 * 3 * 2]; // by log2 of width and height minus 2, plane, and DC or AC
    float weights[3];
    float lambda;      // squared errors for a bit
    float lambda_root; // absolute errors for a bit
    float single_bits[8];
    float tip_bits;
    float pair_bits[8 * 8];
    float past[8]; // whether the reference is shown before the picture
    float intra_bits; // besides the coefficients
    float intra_most; // compared to the cost of motion
    float divided_bits; // the fewest that it takes to divide an area
    float still_bits;   // what the error of a superblock without movement is worth at most
    int closest[2];     // the references of the interpolation
};
// For each superblock, area and reference
layout(std430, binding = 5) buffer Vectors { Found found[]; };
// For each superblock and area
layout(std430, binding = 6) buffer Pairs { Pair pairs[]; };
// For each superblock, area and kind of prediction
layout(std430, binding = 7) buffer Costs { float costs[]; };

// Two for each superblock and area: for the best reference and the second best one
layout(std430, binding = 8) buffer Warps { Warp warps[]; };
// Of luma and of chroma, for each intra mode
layout(std430, binding = 9) buffer IntraCosts { vec2 intra_costs[]; };

// Lists of what is worth a workgroup, see plan_select.comp. An item is a superblock and area, and a
// reference or kind in the low 4 bits.
layout(std430, binding = 10) buffer Items { uint items[]; };
// The number of workgroups for each list, and that of its items
layout(std430, binding = 11) buffer Groups { uvec4 groups[]; };

// For each 8x8 luma samples, the vectors of the interpolation to its two references
layout(std430, binding = 12) readonly buffer TipVectors { ivec2 tip_vectors[]; };

// First how many superblocks are not still, or ALL. After that these, and for each superblock 0 if it is
// not still, or 1 more than the best reference for it.
#ifdef WRITES_STILL
layout(std430, binding = 16) buffer Still { uvec2 still[]; };
#else
layout(std430, binding = 16) readonly buffer Still { uvec2 still[]; };
#endif
const uint ALL = 0xffffffffu;
// For each superblock and reference without the interpolation, which 8x8 samples are the same in the
// source of the reference: a bit for each. Only if still[0].y is not 0
layout(std430, binding = 17) readonly buffer Fixed { uvec2 fixed_cells[]; };

const uint LIST_COLUMNS = 64;

layout(push_constant) uniform Push {
    int first;           // the first area of the dispatch
    int area_count;
    int reference_count; // with the interpolation, which is the last one
    int has_tip;
    int columns;         // of superblocks
    int mv_step;
    int intra_layout;    // the first of what intra modes predict from
    int first_superblock; // for lists
    int superblock_count;
    int areas_in_step;
    int list;      // three for each step, by how many lanes an area needs
    int list_size; // how many items each can have
};

const float UNKNOWN = 1e30;

const int MARGIN = 8;
const int BORDER = 96;
const float NEAR_BITS[3] = {1.4, 2.4, 3.4};
const float NEW_BITS = 2.1;

ivec2 unpack_mv(int v) { return ivec2(bitfieldExtract(v, 0, 16), v >> 16); }
int pack_mv(ivec2 mv) { return (mv.x & 0xffff) | (mv.y << 16); }

// About how many bits a difference of vectors takes
float difference_bits(ivec2 d) {
    d = abs(d / mv_step);
    int sum = d.x + d.y;
    return sum == 0 ? 1.0 : 4.0 + 2.5 * log2(float(sum));
}

// The superblock with a number among those that are not still. False if there are not so many
bool get_moving(uint number, out uint superblock) {
    superblock = number;
    if (still[0].x == ALL) return true;
    if (number >= still[0].x) return false;
    superblock = still[1 + number].x;
    return true;
}

int found_at(uint superblock, uint area, uint reference) {
    return int((superblock * area_count + area) * reference_count + reference);
}

bool is_fixed_in(uint superblock, uvec2 cells, int reference) {
    uvec2 known = fixed_cells[superblock * (reference_count - has_tip) + reference];
    return (known & cells) == cells;
}

// Whether nothing moves in an area between the source of a reference and that of the picture. Then no
// search is needed: what differs is what coding has changed.
bool is_fixed(uint superblock, uint area, int reference) {
    if (still[0].y == 0) return false;
    uvec4 v = uvec4(areas[area].x, areas[area].x >> 8, areas[area].x >> 16, areas[area].x >> 24) & 255;
    v /= 8;
    uint row = ((1u << v.z) - 1) << v.x;
    uvec2 cells = uvec2(0);
    for (uint y = v.y; y < v.y + v.w; y++) cells[y / 4] |= row << (8 * (y % 4));
    if (has_tip == 1 && reference == reference_count - 1) {
        return is_fixed_in(superblock, cells, closest[0]) && is_fixed_in(superblock, cells, closest[1]);
    }
    return is_fixed_in(superblock, cells, reference);
}

// Whether no division of the area around this one can be better than the whole
bool is_hopeless(uint superblock, uint area) {
    if (area == 0) return false;
    float least = UNKNOWN;
    for (int i = 0; i < reference_count; i++) {
        Found around = found[found_at(superblock, areas[area].y, i)];
        if (around.cost < UNKNOWN) least = min(least, around.error);
    }
    return least >= UNKNOWN || weights[0] * least < lambda * divided_bits;
}

// The next item of the list. There is none for the last invocations.
bool next_item(out uint superblock, out uint area, out uint which) {
    uint at = (gl_WorkGroupID.y * LIST_COLUMNS + gl_WorkGroupID.x) * SLOTS + slot();
    if (at >= groups[list].w) return false;
    uint item = items[list % 3 * list_size + at];
    which = item & 15;
    superblock = (item >> 4) / area_count;
    area = (item >> 4) % area_count;
    return true;
}

// The references of a pair: the best one and the best on the other side in time, or -1
ivec2 pair_of(uint superblock, uint index) {
    int count = reference_count - has_tip;
    float costs_of[8];
    int first = 0;
    for (int i = 0; i < count; i++) {
        costs_of[i] = found[found_at(superblock, index, i)].cost + lambda_root * single_bits[i];
        if (costs_of[i] < costs_of[first]) first = i;
    }
    int second = -1;
    for (int i = 0; i < count; i++) {
        if (past[i] != past[first] && (second < 0 || costs_of[i] < costs_of[second])) second = i;
    }
    // The syntax has no pairs that begin with later references.
    if (costs_of[first] >= UNKNOWN || second < 0 || min(first, second) >= 3) return ivec2(-1);
    return ivec2(min(first, second), max(first, second));
}

// The vectors that an area begins with: those of the areas around it, then those of the superblock
void starts_of(uint superblock, uint area, uint reference, out ivec2 result[3]) {
    int n = 0;
    while (area > 0 && n < 3) {
        area = areas[area].y;
        result[n++] = unpack_mv(found[found_at(superblock, area, reference)].mv);
    }
    for (int i = 0; n < 3; n++, i = min(i + 1, 1)) {
        result[n] = unpack_mv(starts[(superblock * reference_count + reference) * 2 + i]);
    }
}

// The two references with the lowest costs, or -1
int[2] best_references(uint superblock, uint index) {
    int order[2] = {-1, -1};
    float least[2] = {1e30, 1e30};
    for (int i = 0; i < reference_count - has_tip; i++) {
        float cost = found[found_at(superblock, index, i)].cost + lambda_root * single_bits[i];
        if (cost < least[0]) {
            order[1] = order[0];
            least[1] = least[0];
            order[0] = i;
            least[0] = cost;
        } else if (cost < least[1]) {
            order[1] = i;
            least[1] = cost;
        }
    }
    return order;
}

// The bits for a vector with the best of the places to begin with
float vector_bits(ivec2 near[3], ivec2 mv) {
    float best = 1e9;
    for (int i = 0; i < 3; i++) {
        float bits = near[i] == mv ? NEAR_BITS[i] : NEW_BITS + difference_bits(mv - near[i]);
        best = min(best, bits);
    }
    return best;
}

// The regular filters for each 1/16 of the distance between samples. In a buffer they crash the
// software driver of Mesa 25.2.
const vec4 TAPS[2 * 16 * 2] = {
    // For blocks of more than 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(0, 2, -6, 126), vec4(8, -2, 0, 0),
    vec4(0, 2, -10, 122), vec4(18, -4, 0, 0),
    vec4(0, 2, -12, 116), vec4(28, -8, 2, 0),
    vec4(0, 2, -14, 110), vec4(38, -10, 2, 0),
    vec4(0, 2, -14, 102), vec4(48, -12, 2, 0),
    vec4(0, 2, -16, 94), vec4(58, -12, 2, 0),
    vec4(0, 2, -14, 84), vec4(66, -12, 2, 0),
    vec4(0, 2, -14, 76), vec4(76, -14, 2, 0),
    vec4(0, 2, -12, 66), vec4(84, -14, 2, 0),
    vec4(0, 2, -12, 58), vec4(94, -16, 2, 0),
    vec4(0, 2, -12, 48), vec4(102, -14, 2, 0),
    vec4(0, 2, -10, 38), vec4(110, -14, 2, 0),
    vec4(0, 2, -8, 28), vec4(116, -12, 2, 0),
    vec4(0, 0, -4, 18), vec4(122, -10, 2, 0),
    vec4(0, 0, -2, 8), vec4(126, -6, 2, 0),
    // For 4 samples
    vec4(0, 0, 0, 128), vec4(0, 0, 0, 0),
    vec4(0, 0, -4, 126), vec4(8, -2, 0, 0),
    vec4(0, 0, -8, 122), vec4(18, -4, 0, 0),
    vec4(0, 0, -10, 116), vec4(28, -6, 0, 0),
    vec4(0, 0, -12, 110), vec4(38, -8, 0, 0),
    vec4(0, 0, -12, 102), vec4(48, -10, 0, 0),
    vec4(0, 0, -14, 94), vec4(58, -10, 0, 0),
    vec4(0, 0, -12, 84), vec4(66, -10, 0, 0),
    vec4(0, 0, -12, 76), vec4(76, -12, 0, 0),
    vec4(0, 0, -10, 66), vec4(84, -12, 0, 0),
    vec4(0, 0, -10, 58), vec4(94, -14, 0, 0),
    vec4(0, 0, -10, 48), vec4(102, -12, 0, 0),
    vec4(0, 0, -8, 38), vec4(110, -12, 0, 0),
    vec4(0, 0, -6, 28), vec4(116, -10, 0, 0),
    vec4(0, 0, -4, 18), vec4(122, -8, 0, 0),
    vec4(0, 0, -2, 8), vec4(126, -4, 0, 0)
};

// Halves of these, which fit into signed bytes
const uint PACKED_TAPS[2 * 16 * 2] = {
    0x40000000u, 0x00000000u, 0x3ffd0100u, 0x0000ff04u,
    0x3dfb0100u, 0x0000fe09u, 0x3afa0100u, 0x0001fc0eu,
    0x37f90100u, 0x0001fb13u, 0x33f90100u, 0x0001fa18u,
    0x2ff80100u, 0x0001fa1du, 0x2af90100u, 0x0001fa21u,
    0x26f90100u, 0x0001f926u, 0x21fa0100u, 0x0001f92au,
    0x1dfa0100u, 0x0001f82fu, 0x18fa0100u, 0x0001f933u,
    0x13fb0100u, 0x0001f937u, 0x0efc0100u, 0x0001fa3au,
    0x09fe0000u, 0x0001fb3du, 0x04ff0000u, 0x0001fd3fu,
    0x40000000u, 0x00000000u, 0x3ffe0000u, 0x0000ff04u,
    0x3dfc0000u, 0x0000fe09u, 0x3afb0000u, 0x0000fd0eu,
    0x37fa0000u, 0x0000fc13u, 0x33fa0000u, 0x0000fb18u,
    0x2ff90000u, 0x0000fb1du, 0x2afa0000u, 0x0000fb21u,
    0x26fa0000u, 0x0000fa26u, 0x21fb0000u, 0x0000fa2au,
    0x1dfb0000u, 0x0000f92fu, 0x18fb0000u, 0x0000fa33u,
    0x13fc0000u, 0x0000fa37u, 0x0efd0000u, 0x0000fb3au,
    0x09fe0000u, 0x0000fc3du, 0x04ff0000u, 0x0000fe3fu
};

// The word that begins at a bit of the first one
uint joined(uint low, uint high, uint bit) {
    return bit == 0 ? low : low >> bit | high << (32 - bit);
}

// Four samples next to each other
vec4 samples_at(PlaneLayout p, ivec2 at) {
    uint first_sample = p.offset + at.y * p.stride + at.x, word = first_sample / PER_WORD;
    if (BIT_DEPTH == 8) {
        uint v = joined(samples[word], samples[word + 1], 8 * (first_sample & 3));
        return vec4(v & 0xff, v >> 8 & 0xff, v >> 16 & 0xff, v >> 24);
    }
    uvec3 w = uvec3(samples[word], samples[word + 1], samples[word + 2]);
    if ((first_sample & 1) == 1) w.xy = w.xy >> 16 | w.yz << 16;
    return vec4(w.x & 0xffff, w.x >> 16, w.y & 0xffff, w.y >> 16);
}

// Blocks are predicted in units of 4x4 samples, which need few registers. The code has no arrays
// with indices that compilers do not know, because these are slow on GPUs. Floating point numbers
// are exact here, and faster to multiply than integers.
vec4 unit[4];

// A row of a unit after the horizontal filter, from packed samples of 8 bits that begin 2 to the
// left: 64 times the difference to 128.
vec4 filtered_row(uint first_sample, int a, int b) {
    uint word = first_sample / 4, bit = 8 * (first_sample & 3);
    uvec3 w = uvec3(samples[word], samples[word + 1], samples[word + 2]);
    // As signed numbers, because not all devices multiply signed and unsigned ones
    w ^= 0x80808080u;
    uint x = joined(w.x, w.y, bit), y = joined(w.y, w.z, bit), z = w.z >> bit;
    return vec4(
        dotPacked4x8EXT(a, int(x)) + dotPacked4x8EXT(b, int(y)),
        dotPacked4x8EXT(a, int(joined(x, y, 8))) + dotPacked4x8EXT(b, int(joined(y, z, 8))),
        dotPacked4x8EXT(a, int(joined(x, y, 16))) + dotPacked4x8EXT(b, int(joined(y, z, 16))),
        dotPacked4x8EXT(a, int(joined(x, y, 24))) + dotPacked4x8EXT(b, int(joined(y, z, 24))));
}

// The same with 16 bits for each sample
vec4 filtered_wide_row(uint first_sample, vec4 a, vec2 b) {
    uint word = first_sample >> 1;
    uvec4 v = uvec4(samples[word], samples[word + 1], samples[word + 2], samples[word + 3]);
    uint last = samples[word + 4];
    if ((first_sample & 1) == 1) {
        v = v >> 16 | uvec4(v.yzw, last) << 16;
        last >>= 16;
    }
    vec4 s = vec4(v.x & 0xffff, v.x >> 16, v.y & 0xffff, v.y >> 16);
    vec4 t = vec4(v.z & 0xffff, v.z >> 16, v.w & 0xffff, v.w >> 16);
    float u = float(last & 0xffff);
    return floor((a.x * s + a.y * vec4(s.yzw, t.x) + a.z * vec4(s.zw, t.xy) + a.w * vec4(s.w, t.xyz)
        + b.x * t + b.y * vec4(t.yzw, u) + 4.0) / 8.0);
}

// Predicts a unit. `position` is in units of 1/16 sample.
void predict_unit(PlaneLayout p, ivec2 position, int filter_set) {
    // Keep what is read in the border.
    ivec2 at = clamp(position >> 4, ivec2(16 - BORDER), ivec2(p.width, p.height) + BORDER - 24);
    ivec2 phase = position & 15;
    if (phase == ivec2(0)) {
        [[unroll]] for (int y = 0; y < 4; y++) unit[y] = samples_at(p, at + ivec2(0, y));
        return;
    }
    // The first and the last of the 8 taps are always 0.
    vec4 rows[9];
    int index = 2 * (filter_set * 16 + phase.x);
    uint first_sample = p.offset + (at.y - 2) * p.stride + at.x - 2;
    uint both[2] = {PACKED_TAPS[index], PACKED_TAPS[index + 1]};
    int a = int(joined(both[0], both[1], 8)), b = int(both[1] >> 8);
    vec4 wide = vec4(TAPS[index].yzw, TAPS[index + 1].x);
    vec2 wide_end = TAPS[index + 1].yz;
    // Without the rounding between the two filters for 8 bits
    #define FILTERED(y) (BIT_DEPTH == 8 ? filtered_row(first_sample + (y) * p.stride, a, b) \
        : filtered_wide_row(first_sample + (y) * p.stride, wide, wide_end))
    [[unroll]] for (int y = 2; y < 6; y++) rows[y] = FILTERED(y);
    float scale = BIT_DEPTH == 8 ? 1.0 / 64.0 : 1.0 / 16.0;
    float offset = BIT_DEPTH == 8 ? 128.5 : 0.5, most = float((1 << BIT_DEPTH) - 1);
    if (phase.y == 0) {
        [[unroll]] for (int y = 0; y < 4; y++) {
            unit[y] = clamp(floor(rows[y + 2] * scale + offset), 0.0, most);
        }
        return;
    }
    [[unroll]] for (int y = 0; y < 9; y++) {
        if (y < 2 || y >= 6) rows[y] = FILTERED(y);
    }
    index = 2 * (filter_set * 16 + phase.y);
    vec4 first_taps = vec4(TAPS[index].yzw, TAPS[index + 1].x) / 128.0;
    vec2 last_taps = TAPS[index + 1].yz / 128.0;
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 sum = first_taps.x * rows[y] + first_taps.y * rows[y + 1] + first_taps.z * rows[y + 2]
            + first_taps.w * rows[y + 3] + last_taps.x * rows[y + 4] + last_taps.y * rows[y + 5];
        unit[y] = clamp(floor(sum * scale + offset), 0.0, most);
    }
}

vec4 target[4]; // what a unit should be

// 8 times about the sum of the absolute coefficients of the difference. A difference of brightness
// counts less, because larger transforms have few coefficients for it.
uint transformed() {
    vec4 r0 = target[0] - unit[0], r1 = target[1] - unit[1];
    vec4 r2 = target[2] - unit[2], r3 = target[3] - unit[3];
    vec4 a = r0 + r1, b = r0 - r1, c = r2 + r3, d = r2 - r3;
    float sum = 0.0;
    vec4 m[4] = {a + c, b + d, a - c, b - d};
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 r = m[y];
        vec4 s = vec4(r.x + r.y, r.x - r.y, r.z + r.w, r.z - r.w);
        vec4 t = abs(vec4(s.x + s.z, s.y + s.w, s.x - s.z, s.y - s.w));
        sum += (y == 0 ? 1.0 : 2.0) * t.x + 2.0 * (t.y + t.z + t.w);
    }
    return uint(sum);
}
