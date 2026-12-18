// Register spill / private memory per kernel in the executable bundle (check spills on every build: nemo_run --spills).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdio>
#include <string>

namespace nemo::kernels {

// Returns the number of kernels that spill. only_spills: print only those.
inline int report_spills(sycl::queue& q, bool only_spills = false) {
    auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {q.get_device()});
    std::printf("\nKernel register report (%s):\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    int bad = 0;
    for (const auto& id : bundle.get_kernel_ids()) {
        auto k = bundle.get_kernel(id);
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(q.get_device());
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(q.get_device());
        bad += spill > 0;
        if (only_spills && !spill) continue;
        std::string name = id.get_name();
        if (name.size() > 90) name = name.substr(0, 87) + "...";
        std::printf("  spill %6zu B  private %6zu B  %s%s\n", spill, priv, name.c_str(), spill ? "  <-- SPILLS" : "");
    }
    std::printf("  %d kernel(s) spill\n", bad);
    return bad;
}

}  // namespace nemo::kernels
