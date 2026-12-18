#include "device/devices.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace nemo {
namespace {

namespace fs = std::filesystem;

std::string read_line(const fs::path& p) {
    std::ifstream f(p);
    std::string s;
    std::getline(f, s);
    return s;
}

int read_int(const fs::path& p) {
    try {
        return std::stoi(read_line(p));
    } catch (...) {
        return 0;
    }
}

double gts_to_lane_gbps(const std::string& speed) {
    // Payload bandwidth per lane per direction, after encoding overhead.
    double gts = 0.0;
    try {
        gts = std::stod(speed);
    } catch (...) {
        return 0.0;
    }
    const double enc = gts >= 8.0 ? 128.0 / 130.0 : 0.8;
    return gts * enc / 8.0;
}

PcieLink read_pcie(const std::string& bdf) {
    PcieLink l;
    l.bdf = bdf;
    const fs::path dev = fs::path("/sys/bus/pci/devices") / bdf;
    if (!fs::exists(dev)) return l;
    l.cur_speed = read_line(dev / "current_link_speed");
    l.max_speed = read_line(dev / "max_link_speed");
    l.cur_width = read_int(dev / "current_link_width");
    l.max_width = read_int(dev / "max_link_width");

    // Walk up to the device directly below the root port: that device's link is the
    // physical slot link (Battlemage boards put the GPU behind an on-card switch).
    std::error_code ec;
    fs::path real = fs::canonical(dev, ec);
    if (ec) return l;
    std::vector<fs::path> chain;
    for (fs::path p = real; p.has_parent_path() && p != p.root_path(); p = p.parent_path()) {
        const std::string leaf = p.filename().string();
        if (leaf.rfind("pci", 0) == 0) break;  // pci0000:00 host bridge
        chain.push_back(p);
    }
    // chain: [gpu, ..., root_port]; the slot device is chain[size-2].
    if (chain.size() >= 2) {
        const fs::path up = chain[chain.size() - 2];
        l.up_cur_speed = read_line(up / "current_link_speed");
        l.up_max_speed = read_line(up / "max_link_speed");
        l.up_cur_width = read_int(up / "current_link_width");
        l.up_max_width = read_int(up / "max_link_width");
        l.est_gbps = gts_to_lane_gbps(l.up_cur_speed) * l.up_cur_width;
    }
    return l;
}

uint64_t meminfo_kb(const char* key) {
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t v = 0;
    std::string unit;
    while (f >> k >> v >> unit)
        if (k == key) return v * 1024;
    return 0;
}

}  // namespace

uint64_t host_mem_available() { return meminfo_kb("MemAvailable:"); }
uint64_t host_mem_total() { return meminfo_kb("MemTotal:"); }

std::vector<GpuInfo> enumerate_gpus() {
    namespace ii = sycl::ext::intel::info::device;
    std::vector<GpuInfo> out;
    for (const auto& platform : sycl::platform::get_platforms()) {
        if (platform.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& dev : platform.get_devices(sycl::info::device_type::gpu)) {
            GpuInfo g;
            g.dev = dev;
            g.index = int(out.size());
            g.name = dev.get_info<sycl::info::device::name>();
            g.driver = dev.get_info<sycl::info::device::driver_version>();
            g.global_mem = dev.get_info<sycl::info::device::global_mem_size>();
            g.local_mem = dev.get_info<sycl::info::device::local_mem_size>();
            g.max_clock_mhz = dev.get_info<sycl::info::device::max_clock_frequency>();
            g.sub_group_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
            if (dev.has(sycl::aspect::ext_intel_free_memory)) g.free_mem = dev.get_info<ii::free_memory>();
            if (dev.has(sycl::aspect::ext_intel_gpu_eu_count)) g.eu_count = dev.get_info<ii::gpu_eu_count>();
            if (dev.has(sycl::aspect::ext_intel_gpu_eu_simd_width)) g.eu_simd_width = dev.get_info<ii::gpu_eu_simd_width>();
            if (dev.has(sycl::aspect::ext_intel_gpu_slices)) g.slices = dev.get_info<ii::gpu_slices>();
            if (dev.has(sycl::aspect::ext_intel_gpu_subslices_per_slice))
                g.subslices_per_slice = dev.get_info<ii::gpu_subslices_per_slice>();
            if (dev.has(sycl::aspect::ext_intel_gpu_eu_count_per_subslice))
                g.eus_per_subslice = dev.get_info<ii::gpu_eu_count_per_subslice>();
            if (dev.has(sycl::aspect::ext_intel_memory_clock_rate)) g.mem_clock_mhz = dev.get_info<ii::memory_clock_rate>();
            if (dev.has(sycl::aspect::ext_intel_memory_bus_width)) g.mem_bus_width = dev.get_info<ii::memory_bus_width>();
            g.xe_cores = g.slices * g.subslices_per_slice;
            if (dev.has(sycl::aspect::ext_intel_pci_address)) g.pcie = read_pcie(dev.get_info<ii::pci_address>());
            out.push_back(std::move(g));
        }
    }
    return out;
}

std::string describe(const GpuInfo& g) {
    std::ostringstream os;
    char buf[512];
    std::snprintf(buf, sizeof buf, "GPU%d: %s (driver %s)\n", g.index, g.name.c_str(), g.driver.c_str());
    os << buf;
    std::snprintf(buf, sizeof buf, "  VRAM %.2f GiB total, %s free | SLM/WG %llu KiB | clock %u MHz\n",
                  double(g.global_mem) / (1ull << 30),
                  g.free_mem ? (std::to_string(double(g.free_mem) / (1ull << 30)).substr(0, 5) + " GiB").c_str()
                             : "? (set ZES_ENABLE_SYSMAN=1)",
                  (unsigned long long)(g.local_mem >> 10), g.max_clock_mhz);
    os << buf;
    std::snprintf(buf, sizeof buf, "  %u Xe-cores (%u slices x %u subslices), %u EUs (%u/subslice), EU SIMD %u, sub-groups:",
                  g.xe_cores, g.slices, g.subslices_per_slice, g.eu_count, g.eus_per_subslice, g.eu_simd_width);
    os << buf;
    for (auto s : g.sub_group_sizes) os << ' ' << s;
    os << '\n';
    if (g.mem_bus_width || g.mem_clock_mhz) {
        std::snprintf(buf, sizeof buf, "  memory: %u-bit bus, %u MHz reported\n", g.mem_bus_width, g.mem_clock_mhz);
        os << buf;
    }
    if (!g.pcie.bdf.empty()) {
        std::snprintf(buf, sizeof buf,
                      "  PCIe %s: slot link %s x%d (max %s x%d) -> ~%.1f GB/s/dir theoretical | GPU fn link %s x%d\n",
                      g.pcie.bdf.c_str(), g.pcie.up_cur_speed.c_str(), g.pcie.up_cur_width, g.pcie.up_max_speed.c_str(),
                      g.pcie.up_max_width, g.pcie.est_gbps, g.pcie.cur_speed.c_str(), g.pcie.cur_width);
        os << buf;
    }
    return os.str();
}

}  // namespace nemo
