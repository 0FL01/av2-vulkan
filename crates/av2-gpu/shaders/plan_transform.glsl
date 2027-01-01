// What it costs about to code a residual: the squared errors that quantization leaves and the bits.
// Included after atomics.glsl and the buffers of plan.glsl.
#include "lanes.glsl"

// Each slot has as many as its lanes can have samples.
shared float values[1024];
// The energy of the residual of each slot, in units of 2 / ENERGY_HALVES, and the last diagonal with
// a level that is not 0
shared uint energy[SLOTS];
shared int last_levels[SLOTS];
const uint ENERGY_HALVES = BIT_DEPTH == 8 ? 16 : 1; // half units

// Orthonormal DCTs. Those of N samples consist of one for the sums of the outer pairs of samples,
// which gives the even frequencies, and a matrix for their differences.
const float HALF_ROOT = 0.70710678;
const mat4 ODD_8 =
    mat4(vec4(0.4903926, 0.4157348, 0.2777851, 0.0975452),
         vec4(0.4157348, -0.0975452, -0.4903926, -0.2777851),
         vec4(0.2777851, -0.4903926, 0.0975452, 0.4157348),
         vec4(0.0975452, -0.2777851, 0.4157348, -0.4903926));
const mat4 ODD_16[4] = {
    mat4(vec4(0.3518509, 0.3383295, 0.3118063, 0.2733005),
         vec4(0.3383295, 0.2242919, 0.0346543, -0.1666639),
         vec4(0.3118063, 0.0346543, -0.2733005, -0.3383295),
         vec4(0.2733005, -0.1666639, -0.3383295, 0.0346543)),
    mat4(vec4(0.2242919, -0.3118063, -0.1026311, 0.3518509),
         vec4(0.1666639, -0.3518509, 0.2242919, 0.1026311),
         vec4(0.1026311, -0.2733005, 0.3518509, -0.3118063),
         vec4(0.0346543, -0.1026311, 0.1666639, -0.2242919)),
    mat4(vec4(0.2242919, 0.1666639, 0.1026311, 0.0346543),
         vec4(-0.3118063, -0.3518509, -0.2733005, -0.1026311),
         vec4(-0.1026311, 0.2242919, 0.3518509, 0.1666639),
         vec4(0.3518509, 0.1026311, -0.3118063, -0.2242919)),
    mat4(vec4(-0.0346543, -0.3383295, 0.1666639, 0.2733005),
         vec4(-0.3383295, 0.2733005, 0.0346543, -0.3118063),
         vec4(0.1666639, 0.0346543, -0.2242919, 0.3383295),
         vec4(0.2733005, -0.3118063, 0.3383295, -0.3518509))
};
const mat4 ODD_32[16] = {
    mat4(vec4(0.2496989, 0.2472941, 0.2425078, 0.2353860),
         vec4(0.2472941, 0.2259973, 0.1852378, 0.1285257),
         vec4(0.2425078, 0.1852378, 0.0842225, -0.0366826),
         vec4(0.2353860, 0.1285257, -0.0366826, -0.1852378)),
    mat4(vec4(0.2259973, 0.0607450, -0.1489248, -0.2496989),
         vec4(0.2144322, -0.0122669, -0.2259973, -0.2008019),
         vec4(0.2008019, -0.0842225, -0.2496989, -0.0607450),
         vec4(0.1852378, -0.1489248, -0.2144322, 0.1068888)),
    mat4(vec4(0.1678897, -0.2008019, -0.1285257, 0.2259973),
         vec4(0.1489248, -0.2353860, -0.0122669, 0.2425078),
         vec4(0.1285257, -0.2496989, 0.1068888, 0.1489248),
         vec4(0.1068888, -0.2425078, 0.2008019, -0.0122669)),
    mat4(vec4(0.0842225, -0.2144322, 0.2472941, -0.1678897),
         vec4(0.0607450, -0.1678897, 0.2353860, -0.2472941),
         vec4(0.0366826, -0.1068888, 0.1678897, -0.2144322),
         vec4(0.0122669, -0.0366826, 0.0607450, -0.0842225)),
    mat4(vec4(0.2259973, 0.2144322, 0.2008019, 0.1852378),
         vec4(0.0607450, -0.0122669, -0.0842225, -0.1489248),
         vec4(-0.1489248, -0.2259973, -0.2496989, -0.2144322),
         vec4(-0.2496989, -0.2008019, -0.0607450, 0.1068888)),
    mat4(vec4(-0.1678897, 0.0366826, 0.2144322, 0.2353860),
         vec4(0.0366826, 0.2353860, 0.1852378, -0.0607450),
         vec4(0.2144322, 0.1852378, -0.1068888, -0.2472941),
         vec4(0.2353860, -0.0607450, -0.2472941, 0.0122669)),
    mat4(vec4(0.0842225, -0.2425078, -0.0366826, 0.2496989),
         vec4(-0.1285257, -0.1678897, 0.2259973, 0.0366826),
         vec4(-0.2472941, 0.0842225, 0.1678897, -0.2425078),
         vec4(-0.1852378, 0.2472941, -0.1285257, -0.0842225)),
    mat4(vec4(0.0122669, 0.1489248, -0.2425078, 0.2259973),
         vec4(0.2008019, -0.1068888, -0.0122669, 0.1285257),
         vec4(0.2425078, -0.2496989, 0.2353860, -0.2008019),
         vec4(0.1068888, -0.1285257, 0.1489248, -0.1678897)),
    mat4(vec4(0.1678897, 0.1489248, 0.1285257, 0.1068888),
         vec4(-0.2008019, -0.2353860, -0.2496989, -0.2425078),
         vec4(-0.1285257, -0.0122669, 0.1068888, 0.2008019),
         vec4(0.2259973, 0.2425078, 0.1489248, -0.0122669)),
    mat4(vec4(0.0842225, -0.1285257, -0.2472941, -0.1852378),
         vec4(-0.2425078, -0.1678897, 0.0842225, 0.2472941),
         vec4(-0.0366826, 0.2259973, 0.1678897, -0.1285257),
         vec4(0.2496989, 0.0366826, -0.2425078, -0.0842225)),
    mat4(vec4(-0.0122669, -0.2472941, 0.0607450, 0.2353860),
         vec4(-0.2472941, 0.1068888, 0.1852378, -0.2144322),
         vec4(0.0607450, 0.1852378, -0.2353860, 0.0366826),
         vec4(0.2353860, -0.2144322, 0.0366826, 0.1678897)),
    mat4(vec4(-0.1068888, -0.0607450, 0.2008019, -0.2496989),
         vec4(-0.2144322, 0.2496989, -0.2259973, 0.1489248),
         vec4(0.1489248, -0.0842225, 0.0122669, 0.0607450),
         vec4(0.1852378, -0.2008019, 0.2144322, -0.2259973)),
    mat4(vec4(0.0842225, 0.0607450, 0.0366826, 0.0122669),
         vec4(-0.2144322, -0.1678897, -0.1068888, -0.0366826),
         vec4(0.2472941, 0.2353860, 0.1678897, 0.0607450),
         vec4(-0.1678897, -0.2472941, -0.2144322, -0.0842225)),
    mat4(vec4(0.0122669, 0.2008019, 0.2425078, 0.1068888),
         vec4(0.1489248, -0.1068888, -0.2496989, -0.1285257),
         vec4(-0.2425078, -0.0122669, 0.2353860, 0.1489248),
         vec4(0.2259973, 0.1285257, -0.2008019, -0.1678897)),
    mat4(vec4(-0.1068888, -0.2144322, 0.1489248, 0.1852378),
         vec4(-0.0607450, 0.2496989, -0.0842225, -0.2008019),
         vec4(0.2008019, -0.2259973, 0.0122669, 0.2144322),
         vec4(-0.2496989, 0.1489248, 0.0607450, -0.2259973)),
    mat4(vec4(0.1852378, -0.0366826, -0.1285257, 0.2353860),
         vec4(-0.0366826, -0.0842225, 0.1852378, -0.2425078),
         vec4(-0.1285257, 0.1852378, -0.2259973, 0.2472941),
         vec4(0.2353860, -0.2425078, 0.2472941, -0.2496989))
};

vec4 dct4(vec4 v) {
    vec2 s = v.xy + v.wz, d = v.xy - v.wz;
    return vec4(0.5 * (s.x + s.y), 0.65328148 * d.x + 0.27059805 * d.y,
                0.5 * (s.x - s.y), 0.27059805 * d.x - 0.65328148 * d.y);
}

vec4 low(vec4 even, vec4 odd) { return vec4(even.x, odd.x, even.y, odd.y); }
vec4 high(vec4 even, vec4 odd) { return vec4(even.z, odd.z, even.w, odd.w); }

void dct8(inout vec4 a, inout vec4 b) {
    vec4 even = HALF_ROOT * dct4(a + b.wzyx), odd = ODD_8 * (a - b.wzyx);
    a = low(even, odd);
    b = high(even, odd);
}

void dct16(inout vec4 v[4]) {
    vec4 a = v[0] + v[3].wzyx, b = v[1] + v[2].wzyx, c = v[0] - v[3].wzyx, d = v[1] - v[2].wzyx;
    dct8(a, b);
    a *= HALF_ROOT;
    b *= HALF_ROOT;
    vec4 e = ODD_16[0] * c + ODD_16[1] * d, f = ODD_16[2] * c + ODD_16[3] * d;
    v = vec4[4](low(a, e), high(a, e), low(b, f), high(b, f));
}

// Transforms the first `count` values: 4, 8, 16 or 32.
void dct(int count, inout vec4 v[8]) {
    if (count == 4) {
        v[0] = dct4(v[0]);
    } else if (count == 8) {
        dct8(v[0], v[1]);
    } else {
        vec4 even[4] = {v[0], v[1], v[2], v[3]}, differences[4];
        if (count == 32) {
            [[unroll]] for (int i = 0; i < 4; i++) {
                vec4 other = v[7 - i].wzyx;
                differences[i] = even[i] - other;
                even[i] += other;
            }
        }
        dct16(even);
        if (count == 16) {
            [[unroll]] for (int i = 0; i < 4; i++) v[i] = even[i];
            return;
        }
        [[unroll]] for (int i = 0; i < 4; i++) {
            vec4 odd = vec4(0.0), half_even = HALF_ROOT * even[i];
            [[unroll]] for (int j = 0; j < 4; j++) odd += ODD_32[4 * i + j] * differences[j];
            v[2 * i] = low(half_even, odd);
            v[2 * i + 1] = high(half_even, odd);
        }
    }
}

// The energy of the residual that this invocation stored
float own_energy;
#ifdef KEEP_COEFFICIENTS
// Whether they are worth their bits, after coded_cost()
bool has_coefficients;
#endif

// Stores a unit of the residual at a position in the block. Transforms of 64 samples have the
// averages of pairs of samples as their input.
void store_unit(ivec2 size, ivec2 offset, vec4 residual[4]) {
    ivec2 coded = min(size, ivec2(32)), averaged = size / coded;
    float scale = averaged == ivec2(1) ? 1.0 : averaged == ivec2(2) ? 0.5 : HALF_ROOT;
    ivec2 to = offset >> averaged - 1;
    int row_bits = findMSB(coded.x);
    int base = slot() * int(LANES) * 16;
    vec4 before = vec4(0.0);
    [[unroll]] for (int y = 0; y < 4; y++) {
        vec4 row = residual[y];
        own_energy += dot(row, row);
        if (averaged.x == 2) row.xy = row.xz + row.yw;
        if (averaged.y == 2) {
            if ((y & 1) == 0) {
                before = row;
                continue;
            }
            row += before;
        }
        row *= scale;
        int first_value = base + (to.y + (y >> averaged.y - 1) << row_bits) + to.x;
        values[first_value] = row.x;
        values[first_value + 1] = row.y;
        if (averaged.x == 1) {
            values[first_value + 2] = row.z;
            values[first_value + 3] = row.w;
        }
    }
}

// The transform of the residual that all invocations stored
void forward_transform(ivec2 coded) {
    int base = slot() * int(LANES) * 16;
    // The rows, then the columns
    [[dont_unroll]] for (int pass = 0; pass < 2; pass++) {
        barrier();
        int lines = pass == 0 ? coded.y : coded.x, count = pass == 0 ? coded.x : coded.y;
        int step = pass == 0 ? 1 : coded.x;
        for (int line = lane(); line < lines; line += int(LANES)) {
            int first_value = base + (pass == 0 ? line * coded.x : line);
            vec4 v[8];
            [[unroll]] for (int i = 0; i < 8; i++) {
                if (4 * i < count) {
                    int from = first_value + 4 * i * step;
                    v[i] = vec4(values[from], values[from + step], values[from + 2 * step],
                                values[from + 3 * step]);
                }
            }
            dct(count, v);
            [[unroll]] for (int i = 0; i < 8; i++) {
                if (4 * i >= count) break;
                int to = first_value + 4 * i * step;
                values[to] = v[i].x;
                values[to + step] = v[i].y;
                values[to + 2 * step] = v[i].z;
                values[to + 3 * step] = v[i].w;
            }
        }
    }
    barrier();
}

// About how many bits the levels 0, 1 and 2 take, and each more, as in recon.rs: for the first four
// diagonals, then for the others, by the class of the sum of the levels around
const vec4 LEVEL_BITS[16] = {
    vec4(0.4, 3.2, 7.0, 2.7), vec4(1.0, 2.5, 4.5, 2.3), vec4(1.0, 2.45, 4.4, 2.3),
    vec4(1.1, 2.47, 4.1, 1.8), vec4(1.65, 2.56, 3.55, 1.15), vec4(2.95, 3.1, 3.55, 0.6),
    vec4(3.9, 3.9, 4.1, 0.2), vec4(4.4, 4.6, 4.5, 0.3),
    vec4(0.16, 4.3, 9.0, 2.5), vec4(0.65, 2.73, 5.4, 2.5), vec4(0.66, 2.7, 5.2, 2.5),
    vec4(0.82, 2.6, 4.8, 2.2), vec4(1.43, 2.44, 3.7, 1.4), vec4(2.6, 3.08, 3.5, 0.6),
    vec4(3.0, 3.4, 3.6, 0.4), vec4(3.5, 4.0, 4.0, 0.3)
};

// Guesses at the level of each coefficient, and the best ones next to these: bytes for four in a row.
// Larger ones count as 255.
shared uint levels[256], chosen_levels[256];
// The costs of the coefficients on each diagonal, in units of 1/16 bit
const uint DIAGONALS = LANES == 64 ? 64 : 40;
shared int diagonal_costs[SLOTS * DIAGONALS];

uint packed(vec4 v) { return packUnorm4x8(v / 255.0); }

// Four guesses in a row from `at` on. There are none outside of the block.
ivec4 levels_at(ivec2 coded, int row_bits, ivec2 at) {
    if (at.x >= coded.x || at.y >= coded.y) return ivec4(0);
    uint four = levels[slot() * int(LANES) * 4 + ((at.y << row_bits) + at.x >> 2)];
    return ivec4(four & 255, four >> 8 & 255, four >> 16 & 255, four >> 24);
}

// The bits of levels for four coefficients in a row
vec4[4] level_costs(ivec2 coded, int row_bits, ivec2 at) {
    ivec4 own = levels_at(coded, row_bits, at);
    ivec4 after = levels_at(coded, row_bits, at + ivec2(4, 0));
    ivec4 below = levels_at(coded, row_bits, at + ivec2(0, 1));
    ivec4 corner = levels_at(coded, row_bits, at + ivec2(4, 1));
    ivec4 near_sums = 2 * (ivec4(own.yzw, after.x) + below) + ivec4(below.yzw, corner.x)
        + ivec4(own.zw, after.xy) + levels_at(coded, row_bits, at + ivec2(0, 2));
    ivec4 kinds_ = min(findMSB(near_sums - 1) + 2, 7);
    vec4 result[4];
    [[unroll]] for (int k = 0; k < 4; k++) {
        int kind_ = near_sums[k] <= 2 ? near_sums[k] : kinds_[k];
        result[k] = LEVEL_BITS[(at.x + k + at.y < 4 ? 0 : 8) + kind_];
    }
    return result;
}

float level_bits(vec4 costs, float level) {
    if (level < 2.0) return level < 1.0 ? costs.x : costs.y;
    return costs.z + costs.w * min(level - 2.0, 4.0) + 1.5 * log2(max(level - 5.0, 1.0));
}

// The cost of the residual that all invocations stored. With KEEP_COEFFICIENTS, `values` then has
// the coefficients after quantization.
float coded_cost(uint plane, ivec2 size) {
    int id = lane(), base = slot() * int(LANES) * 16, first_diagonal = slot() * int(DIAGONALS);
    ivec2 coded = min(size, ivec2(32)), full = findMSB(size) - 2;
    int step_at = ((full.x * 5 + full.y) * 3 + int(plane)) * 2;
    vec2 quantizers = vec2(steps[step_at], steps[step_at + 1]);
    float unit = weights[plane] / lambda; // bits for a squared error
    barrier();
    if (id == 0) {
        energy[slot()] = 0;
        last_levels[slot()] = -1;
    }
    barrier();
    float energy_units = 0.5 * float(ENERGY_HALVES);
    ADD(energy[slot()], uint(own_energy * energy_units + 0.5));
    barrier();
    float total = float(energy[slot()]) / energy_units;
#ifndef KEEP_COEFFICIENTS
    const bool KEEPS_COEFFICIENTS = false;
#endif
    // No coefficient can have more than all of the energy, and levels begin at half a step.
    float least_step = 0.5 * min(quantizers.x, quantizers.y);
    if (!KEEPS_COEFFICIENTS && total + 64.0 / energy_units < least_step * least_step) {
        coded = ivec2(0);
        if (SLOTS == 1) return weights[plane] * total + 0.5 * lambda;
    }
    forward_transform(coded);

    // Levels by rounding
    int count = coded.x * coded.y, own_last = -1, row_bits = findMSB(coded.x);
    vec2 inverses = 1.0 / quantizers;
    for (int i = id; i < DIAGONALS; i += int(LANES)) diagonal_costs[first_diagonal + i] = 0;
    // Four in a row at once, so that invocations wait less for the shared variables
    for (int i = 4 * id; i < count; i += 4 * int(LANES)) {
        int from = base + i;
        vec4 scaled = abs(vec4(values[from], values[from + 1], values[from + 2], values[from + 3]));
        scaled *= vec4(i == 0 ? inverses.x : inverses.y, inverses.yyy);
        levels[from >> 2] = packed(floor(scaled + 0.4));
        if (KEEPS_COEFFICIENTS) chosen_levels[from >> 2] = 0;
        ivec4 reached = mix(ivec4(-4), ivec4(0, 1, 2, 3), greaterThanEqual(scaled, vec4(0.5)));
        int last = max(max(reached.x, reached.y), max(reached.z, reached.w));
        if (last >= 0) own_last = max(own_last, (i & coded.x - 1) + (i >> row_bits) + last);
    }
    atomicMax(last_levels[slot()], own_last, gl_ScopeWorkgroup, gl_StorageSemanticsNone,
              gl_SemanticsRelaxed);
    barrier();
    // Most coefficients are after the last level, and take no bits.
    int last_level = last_levels[slot()];
    ivec2 region = min(coded, ivec2(last_level + 1));
    region.x = region.x + 3 >> 2;
    float for_column = 1.0 / float(region.x);
    // The best levels next to those, and what these cost
    for (int i = id; i < region.x * region.y; i += int(LANES)) {
        int y = int((float(i) + 0.5) * for_column);
        ivec2 at = ivec2(4 * (i - y * region.x), y);
        if (at.x + at.y > last_level) continue;
        int from = base + (at.y << row_bits) + at.x;
        vec4 scaled = abs(vec4(values[from], values[from + 1], values[from + 2], values[from + 3]));
        scaled *= vec4(i == 0 ? inverses.x : inverses.y, inverses.yyy);
        vec4 errors = unit * quantizers.y * quantizers.y * vec4(1.0);
        if (i == 0) errors.x = unit * quantizers.x * quantizers.x;
        vec4 costs[4] = level_costs(coded, row_bits, at), best = vec4(0.0);
        [[unroll]] for (int k = 0; k < 4; k++) {
            float least = costs[k].x, level = floor(scaled[k]);
            [[unroll]] for (int j = 0; j < 2; j++, level++) {
                if (level == 0.0 || level > scaled[k] + 0.7) continue;
                // Compared to no level
                float cost = errors[k] * level * (level - 2.0 * scaled[k]) + level_bits(costs[k], level);
                if (cost < least) {
                    least = cost;
                    best[k] = level;
                }
            }
            if (at.x + k + at.y <= last_level) {
                ADD(diagonal_costs[first_diagonal + at.x + k + at.y], int(round(16.0 * least)));
            }
        }
        if (KEEPS_COEFFICIENTS) chosen_levels[from >> 2] = packed(best);
    }
    barrier();

    // The best last diagonal
    float sum = 0.0, least = 1e30;
    int last = 0;
    vec2 position_bits = plane == 0 ? vec2(3.1, 1.25) : vec2(1.2, 2.0);
    // Diagonals after the last level cost nothing, so that these are not better.
    for (int i = 0; i <= last_level; i += 4) {
        int from = first_diagonal + i;
        vec4 more = vec4(diagonal_costs[from], diagonal_costs[from + 1], diagonal_costs[from + 2],
                         diagonal_costs[from + 3]) / 16.0;
        // The last coefficient has other bits for its level.
        vec4 bits = position_bits.x + position_bits.y * log2(vec4(i) + vec4(1, 2, 3, 4)) - 1.5;
        [[unroll]] for (int k = 0; k < 4; k++) {
            sum += more[k];
            if (sum + bits[k] < least) {
                least = sum + bits[k];
                last = i + k;
            }
        }
    }
    float empty = weights[plane] * total + 0.5 * lambda;
#ifdef KEEP_COEFFICIENTS
    has_coefficients = least < 0.0;
    if (!KEEPS_COEFFICIENTS) return empty + lambda * min(least, 0.0);
    for (int i = id; i < count; i += int(LANES)) {
        float level = (i & coded.x - 1) + (i >> row_bits) <= last
            ? float(chosen_levels[base + i >> 2] >> 8 * (i & 3) & 255) : 0.0;
        float quantizer = i == 0 ? quantizers.x : quantizers.y;
        if (level == 255.0) level = floor(abs(values[base + i]) / quantizer + 0.5);
        values[base + i] = level * quantizer * sign(values[base + i]);
    }
    barrier();
#endif
    return empty + lambda * min(least, 0.0);
}

#ifdef KEEP_COEFFICIENTS
// The inverses of the transforms above
vec4 inverse4(vec4 v) {
    float a = 0.5 * (v.x + v.z), b = 0.5 * (v.x - v.z);
    float c = 0.65328148 * v.y + 0.27059805 * v.w, d = 0.27059805 * v.y - 0.65328148 * v.w;
    return vec4(a + c, b + d, b - d, a - c);
}

void inverse8(inout vec4 a, inout vec4 b) {
    vec4 even = HALF_ROOT * inverse4(vec4(a.xz, b.xz)), odd = vec4(a.yw, b.yw) * ODD_8;
    a = even + odd;
    b = (even - odd).wzyx;
}

void inverse16(inout vec4 v[4]) {
    vec4 a = vec4(v[0].xz, v[1].xz), b = vec4(v[2].xz, v[3].xz);
    vec4 e = vec4(v[0].yw, v[1].yw), f = vec4(v[2].yw, v[3].yw);
    inverse8(a, b);
    a *= HALF_ROOT;
    b *= HALF_ROOT;
    vec4 c = e * ODD_16[0] + f * ODD_16[2], d = e * ODD_16[1] + f * ODD_16[3];
    v = vec4[4](a + c, b + d, (b - d).wzyx, (a - c).wzyx);
}

void inverse_dct(int count, inout vec4 v[8]) {
    if (count == 4) {
        v[0] = inverse4(v[0]);
    } else if (count == 8) {
        inverse8(v[0], v[1]);
    } else {
        vec4 even[4] = {v[0], v[1], v[2], v[3]}, odd[4];
        if (count == 32) {
            [[unroll]] for (int i = 0; i < 4; i++) {
                even[i] = vec4(v[2 * i].xz, v[2 * i + 1].xz);
                odd[i] = vec4(v[2 * i].yw, v[2 * i + 1].yw);
            }
        }
        inverse16(even);
        if (count == 16) {
            [[unroll]] for (int i = 0; i < 4; i++) v[i] = even[i];
            return;
        }
        [[unroll]] for (int j = 0; j < 4; j++) {
            vec4 difference = vec4(0.0);
            [[unroll]] for (int i = 0; i < 4; i++) difference += odd[i] * ODD_32[4 * i + j];
            vec4 half_even = HALF_ROOT * even[j];
            v[j] = half_even + difference;
            v[7 - j] = (half_even - difference).wzyx;
        }
    }
}

// Turns the coefficients in `values` into a residual. Only for 64 lanes.
void inverse_transform(ivec2 size) {
    uint id = gl_LocalInvocationIndex;
    ivec2 coded = min(size, ivec2(32));
    [[dont_unroll]] for (int pass = 0; pass < 2; pass++) {
        int lines = pass == 0 ? coded.x : coded.y, count = pass == 0 ? coded.y : coded.x;
        int step = pass == 0 ? coded.x : 1, first_value = int(id) * (pass == 0 ? 1 : coded.x);
        if (id < lines) {
            vec4 v[8];
            [[unroll]] for (int i = 0; i < 8; i++) {
                if (4 * i < count) {
                    int from = first_value + 4 * i * step;
                    v[i] = vec4(values[from], values[from + step], values[from + 2 * step],
                                values[from + 3 * step]);
                }
            }
            inverse_dct(count, v);
            [[unroll]] for (int i = 0; i < 8; i++) {
                if (4 * i >= count) break;
                int to = first_value + 4 * i * step;
                values[to] = v[i].x;
                values[to + step] = v[i].y;
                values[to + 2 * step] = v[i].z;
                values[to + 3 * step] = v[i].w;
            }
        }
        barrier();
    }
}

// The residual at a position after inverse_transform()
float residual_at(ivec2 size, ivec2 at) {
    ivec2 coded = min(size, ivec2(32)), averaged = size / coded;
    float scale = averaged == ivec2(1) ? 1.0 : averaged == ivec2(2) ? 0.5 : HALF_ROOT;
    at /= averaged;
    return scale * values[at.y * coded.x + at.x];
}
#endif
