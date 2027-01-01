// What the shaders with the constrained directional enhancement filter share. Needs filters.glsl.

const int DIV_TABLE[9] = int[](0, 840, 420, 280, 210, 168, 140, 120, 105);
// (column, row) of the taps.
const ivec2 DIRECTIONS[16] = ivec2[](
    ivec2(1, -1), ivec2(2, -2), ivec2(1, 0), ivec2(2, -1),
    ivec2(1, 0), ivec2(2, 0), ivec2(1, 0), ivec2(2, 1),
    ivec2(1, 1), ivec2(2, 2), ivec2(0, 1), ivec2(1, 2),
    ivec2(0, 1), ivec2(0, 2), ivec2(0, 1), ivec2(-1, 2));
const int DIRECTIONS_422[8] = int[](7, 0, 2, 4, 5, 6, 6, 6);

// Returns the direction and the variance.
ivec2 findDirection(ivec2 origin) {
    int partial[8][15];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 15; j++) partial[i][j] = 0;
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            int x = (sampleA(position(0, origin.x + j, origin.y + i)) >> (bitDepth - 8)) - 128;
            partial[0][i + j] += x;
            partial[1][i + (j >> 1)] += x;
            partial[2][i] += x;
            partial[3][3 + i - (j >> 1)] += x;
            partial[4][7 + i - j] += x;
            partial[5][3 - (i >> 1) + j] += x;
            partial[6][j] += x;
            partial[7][(i >> 1) + j] += x;
        }
    }
    int cost[8];
    for (int i = 0; i < 8; i++) {
        int sum = 0;
        if ((i & 3) == 2) {
            for (int j = 0; j < 8; j++) sum += partial[i][j] * partial[i][j];
            sum *= DIV_TABLE[8];
        } else if ((i & 3) == 0) {
            for (int j = 0; j < 7; j++) {
                int p = partial[i][j], q = partial[i][14 - j];
                sum += (p * p + q * q) * DIV_TABLE[j + 1];
            }
            sum += partial[i][7] * partial[i][7] * DIV_TABLE[8];
        } else {
            for (int j = 3; j < 8; j++) sum += partial[i][j] * partial[i][j];
            sum *= DIV_TABLE[8];
            for (int j = 0; j < 3; j++) {
                int p = partial[i][j], q = partial[i][10 - j];
                sum += (p * p + q * q) * DIV_TABLE[2 * j + 2];
            }
        }
        cost[i] = sum;
    }
    int best = 0;
    for (int i = 1; i < 8; i++)
        if (cost[i] > cost[best]) best = i;
    return ivec2(best, (cost[best] - cost[(best + 4) & 7]) >> 10);
}

int constrain(int diff, int threshold, int shift) {
    if (threshold == 0) return 0;
    int size = abs(diff);
    return clamp(threshold - (size >> shift), 0, size) * sign(diff);
}

int shiftFor(int damping, int strength) {
    return strength == 0 ? 0 : max(damping - findMSB(strength), 0);
}

// Whether no unit has a residual, in frames where CDEF needs one
bool isSkipped(ivec2 block) {
    uint all = WITHOUT_CDEF;
    for (int i = 0; i < 4; i++) all &= unitAt(0, block.x * 2 + (i & 1), block.y * 2 + (i >> 1));
    return all != 0u;
}
