// Declarations for the shaders that make the words of the 4x4 units from lists of blocks.
#include "filters.glsl"

// The lists: transform blocks of luma and of chroma, blocks, areas with parts.
layout(std430, binding = 7) readonly buffer Lists { uint lists[]; };
// For each unit of luma and then of chroma: its transform block, its block, the part of the
// block. The first and the last are a size and a position, see TxInfo and SubPu.
layout(std430, binding = 8) buffer Raw { uvec4 raw[]; };

// The low bits of the position of a block, which differ between blocks that touch.
const uint BLOCK_POSITION = 0x7dffu;
const uint BLOCK_SKIP = 1u << 30;      // only the edges of the block itself are filtered
const uint BLOCK_INACTIVE = 1u << 31;  // no edges are filtered
