// Xenithium · host reference of the DeepSeek-V4.1 n-gram table block's gate and add (engram.hpp has the semantics).
#pragma once

namespace xenithium::kernels {

// One row, in double: key [S][H] and v [H] (the projection's fp32 output), gate [S][H], x [S][H] (the residual's values)
// updated in place to the unrounded result. g_out [S] (may be null) gets the gates.
void engram_ref_add(int H, int S, const float *key, const float *v, const float *gate, double eps, double *x, double *g_out);

}  // namespace xenithium::kernels
