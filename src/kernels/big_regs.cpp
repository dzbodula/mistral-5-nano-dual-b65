#include "kernels/big_regs.hpp"
#include "kernels/wide_attn_esimd.hpp"

namespace nemo::kernels {
sycl::event mqa_partial_big(sycl::queue& q, const float* qv, const KvView& kv, const int32_t* rows, const int32_t* nrow, int mgrid, float* part_o, float* part_ml, int M, int ld_q) {
    return mqa_partial_wide(q, qv, kv, rows, nrow, mgrid, part_o, part_ml, M, ld_q);
}
}  // namespace nemo::kernels
