// Kernels that need 256 registers per thread. The ahead-of-time build takes the register mode for a whole device image (-options
// -ze-opt-large-register-file) and ignores the grf_size property, so these live in a shared library of their own (libm5_big_regs.so).
#pragma once
#include <cmath>
#include <sycl/sycl.hpp>
#include "kernels/sparse_mqa_decode.hpp"

namespace nemo::kernels {
// mqa_partial_wide of wide_attn_esimd.hpp
sycl::event mqa_partial_big(sycl::queue& q, const float* qv, const KvView& kv, const int32_t* rows, const int32_t* nrow, int mgrid, float* part_o, float* part_ml, int M, int ld_q);
}  // namespace nemo::kernels
