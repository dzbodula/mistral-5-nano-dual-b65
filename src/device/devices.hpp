// Level Zero GPU enumeration through SYCL, plus PCIe link info from sysfs.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

struct PcieLink {
    std::string bdf;          // e.g. 0000:03:00.0
    std::string cur_speed, max_speed;   // GPU function (internal switch side)
    int cur_width = 0, max_width = 0;
    std::string up_cur_speed, up_max_speed;  // card's upstream port as seen by the root port
    int up_cur_width = 0, up_max_width = 0;
    double est_gbps = 0.0;    // theoretical payload GB/s of the upstream link
};

struct GpuInfo {
    sycl::device dev;
    int index = 0;
    std::string name;
    std::string driver;
    uint64_t global_mem = 0;
    uint64_t free_mem = 0;     // 0 if the ext_intel_free_memory aspect is unavailable
    uint32_t eu_count = 0;
    uint32_t eu_simd_width = 0;
    uint32_t slices = 0, subslices_per_slice = 0, eus_per_subslice = 0;
    uint32_t xe_cores = 0;
    uint32_t max_clock_mhz = 0;
    uint32_t mem_clock_mhz = 0;
    uint32_t mem_bus_width = 0;
    uint64_t local_mem = 0;    // SLM per work-group
    std::vector<size_t> sub_group_sizes;
    PcieLink pcie;
};

// All Level Zero GPU devices, in SYCL enumeration order.
std::vector<GpuInfo> enumerate_gpus();

std::string describe(const GpuInfo& g);

// MemAvailable from /proc/meminfo in bytes (0 if unreadable).
uint64_t host_mem_available();
uint64_t host_mem_total();

}  // namespace nemo
