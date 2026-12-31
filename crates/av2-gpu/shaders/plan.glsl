// What the passes of the encoder that look at all areas of all superblocks share. Areas are
// the blocks that a superblock can be divided into. Mirrors src/plan.rs.

struct PlaneLayout {
    uint offset; // in samples
    uint stride;
    int width;
    int height;
};
struct Found {
    int mv;     // row in the low half, column in the high half, in units of 1/8 sample
    float cost; // without the bits for the reference
};
struct Pair {
    int references; // the first and 16 times the second, or -1
    int mvs[2];
};

// Two 16-bit samples per word: the source, then the references
layout(std430, binding = 0) readonly buffer Samples { uint samples[]; };
// Three for each picture
layout(std430, binding = 1) readonly buffer Layouts { PlaneLayout layouts[]; };
// x, y, width and height in bytes, and the area that this one is a part of. Larger ones first.
layout(std430, binding = 2) readonly buffer Areas { uvec2 areas[]; };
// Two vectors for each superblock and reference
layout(std430, binding = 3) readonly buffer Starts { int starts[]; };
layout(std430, binding = 4) readonly buffer Numbers {
    float steps[5 * 5 * 3 * 2]; // by log2 of width and height minus 2, plane, and DC or AC
    float weights[3];
    float lambda;      // squared errors for a bit
    float lambda_root; // absolute errors for a bit
    float single_bits[8];
    float tip_bits;
    float pair_bits[8 * 8];
    float past[8]; // whether the reference is shown before the picture
    int taps[2 * 16 * 8];
    float dct[16 + 64 + 256 + 1024]; // 4, 8, 16 and 32 points, one row for each frequency
};
// For each superblock, area and reference
layout(std430, binding = 5) buffer Vectors { Found found[]; };
// For each superblock and area
layout(std430, binding = 6) buffer Pairs { Pair pairs[]; };
// For each superblock, area and kind of prediction
layout(std430, binding = 7) buffer Costs { float costs[]; };

layout(push_constant) uniform Push {
    int first;           // the first area of the dispatch
    int area_count;
    int reference_count; // with the interpolation, which is the last one
    int has_tip;
    int columns;         // of superblocks
    int mv_step;
};

const int MARGIN = 8;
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

int found_at(uint superblock, uint area, uint reference) {
    return int((superblock * area_count + area) * reference_count + reference);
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

// The bits for a vector with the best of the places to begin with
float vector_bits(ivec2 near[3], ivec2 mv) {
    float best = 1e9;
    for (int i = 0; i < 3; i++) {
        float bits = near[i] == mv ? NEAR_BITS[i] : NEW_BITS + difference_bits(mv - near[i]);
        best = min(best, bits);
    }
    return best;
}

int sample_at(PlaneLayout p, int x, int y) {
    uint at = p.offset + clamp(y, 0, p.height - 1) * p.stride + clamp(x, 0, p.width - 1);
    return int(bitfieldExtract(samples[at >> 1], int(at & 1) * 16, 16));
}

int max_sample; // set by main
int cell[64];   // the samples of a cell, 8 in a row

// Reads the prediction of up to 8x8 samples. `position` is in units of 1/16 sample.
void predict_cell(PlaneLayout p, ivec2 position, ivec2 size, int filter_set) {
    ivec2 whole = position >> 4, phase = position & 15;
    if (phase == ivec2(0)) {
        for (int y = 0; y < size.y; y++)
            for (int x = 0; x < size.x; x++) cell[8 * y + x] = sample_at(p, whole.x + x, whole.y + y);
        return;
    }
    int rows[15 * 8];
    int h = (filter_set * 16 + phase.x) * 8, v = (filter_set * 16 + phase.y) * 8;
    int top = phase.y == 0 ? 3 : 0, bottom = size.y + (phase.y == 0 ? 3 : 7);
    for (int y = top; y < bottom; y++) {
        int line[15];
        for (int x = 0; x < size.x + 7; x++) line[x] = sample_at(p, whole.x + x - 3, whole.y + y - 3);
        for (int x = 0; x < size.x; x++) {
            int sum = 4;
            for (int t = 0; t < 8; t++) sum += taps[h + t] * line[x + t];
            rows[8 * y + x] = sum >> 3;
        }
    }
    for (int y = 0; y < size.y; y++) {
        for (int x = 0; x < size.x; x++) {
            int sum = 1 << 10;
            if (phase.y == 0) sum += rows[8 * (y + 3) + x] << 7;
            else for (int t = 0; t < 8; t++) sum += taps[v + t] * rows[8 * (y + t) + x];
            cell[8 * y + x] = clamp(sum >> 11, 0, max_sample);
        }
    }
}
