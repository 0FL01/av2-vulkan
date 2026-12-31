// What it costs about to code a residual: the squared errors that quantization leaves and the bits.
// Included after plan.glsl. The number and the size of the coefficients give the bits.

shared float values[1024];
shared vec4 sums[64];
shared float energy[64];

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

// Stores a unit of the residual at a position in the block. Transforms of 64 samples have the
// averages of pairs of samples as their input.
void store_unit(ivec2 size, ivec2 offset, vec4 residual[4]) {
    ivec2 coded = min(size, ivec2(32)), averaged = size / coded;
    float scale = averaged == ivec2(1) ? 1.0 : averaged == ivec2(2) ? 0.5 : HALF_ROOT;
    ivec2 to = offset / averaged;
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
        int first_value = (to.y + y / averaged.y) * coded.x + to.x;
        values[first_value] = row.x;
        values[first_value + 1] = row.y;
        if (averaged.x == 1) {
            values[first_value + 2] = row.z;
            values[first_value + 3] = row.w;
        }
    }
}

// The cost of the residual that all invocations stored
float coded_cost(uint plane, ivec2 size) {
    uint id = gl_LocalInvocationIndex;
    ivec2 coded = min(size, ivec2(32));
    energy[id] = own_energy;

    // The rows, then the columns with their costs
    ivec2 full = findMSB(size) - 2;
    int step_at = ((full.x * 5 + full.y) * 3 + int(plane)) * 2;
    float threshold = plane == 0 ? 0.7 : 0.6;
    // Levels, their logarithms, errors less energy, and the last diagonal
    vec4 sum = vec4(0.0);
    [[dont_unroll]] for (int pass = 0; pass < 2; pass++) {
        barrier();
        int lines = pass == 0 ? coded.y : coded.x, count = pass == 0 ? coded.x : coded.y;
        int step = pass == 0 ? 1 : coded.x, line_step = pass == 0 ? coded.x : 1;
        if (id >= lines) continue;
        vec4 v[8];
        int first_value = int(id) * line_step;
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
            if (pass == 0) {
                int to = first_value + 4 * i;
                values[to] = v[i].x;
                values[to + 1] = v[i].y;
                values[to + 2] = v[i].z;
                values[to + 3] = v[i].w;
                continue;
            }
            vec4 quantizer = vec4(steps[step_at + 1]);
            if (i == 0 && id == 0) quantizer.x = steps[step_at];
            vec4 scaled = abs(v[i]) / quantizer;
            bvec4 is_coded = greaterThanEqual(scaled, vec4(threshold));
            if (!any(is_coded)) continue;
            vec4 mask = vec4(is_coded);
            vec4 level = max(ceil(scaled - threshold), 1.0);
            vec4 error = (scaled - level) * quantizer;
            sum.x += dot(mask, vec4(1.0));
            sum.y += dot(mask, log2(level));
            sum.z += dot(mask, error * error - v[i] * v[i]);
            vec4 diagonals = mask * (vec4(0, 1, 2, 3) + float(4 * i + int(id)));
            sum.w = max(sum.w, max(max(diagonals.x, diagonals.y), max(diagonals.z, diagonals.w)));
        }
    }
    sums[id] = sum;
    barrier();
    float total = 0.0;
    sum = vec4(0.0);
    for (int i = 0; i < 64; i++) {
        total += energy[i];
        sum.xyz += sums[i].xyz;
        sum.w = max(sum.w, sums[i].w);
    }
    barrier();
    float empty = weights[plane] * total + 0.5 * lambda;
    if (sum.x == 0.0) return empty;
    vec4 factors = plane == 0 ? vec4(3.3, 1.23, 2.42, 1.8) : vec4(2.9, 2.0, 2.1, 0.0);
    float bits = dot(factors, vec4(sum.xy, log2(sum.w + 1.0), 1.0));
    return min(empty, weights[plane] * (total + sum.z) + lambda * bits);
}
