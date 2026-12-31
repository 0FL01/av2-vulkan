// A workgroup looks at several small areas at once. Each has LANES invocations, and a slot in the
// shared variables. At most LANES units of 4x4 samples are in such an area, but with 64 lanes there
// is no limit.
#ifndef LANES_GLSL
#define LANES_GLSL
layout(constant_id = 2) const uint LANES = 64;
const uint SLOTS = 64 / LANES;
int lane() { return int(gl_LocalInvocationIndex % LANES); }
int slot() { return int(gl_LocalInvocationIndex / LANES); }
#endif
