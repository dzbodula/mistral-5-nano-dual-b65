// Phase 1 weight partitioner: reads params.json + safetensors headers and prints
// the VRAM / host-RAM placement for the detected GPUs (or simulated ones).
//
//   nemo_plan --model DIR [--gpus 32,32 | --detect] [--ctx N] [--kv bf16] [--w8]
//             [--no-vision] [--no-mtp] [--full-vram] [--catalog] [--scenarios]
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "plan/planner.hpp"

#ifdef NEMO_WITH_SYCL
#include "device/devices.hpp"
#endif

namespace {

void usage() {
    std::fprintf(stderr,
                 "usage: nemo_plan --model DIR [--gpus GB[,GB...] | --detect] [--ctx N] [--kv bf16|fp8] [--w8]\n"
                 "                 [--no-vision] [--no-mtp] [--embeddings-gpu] [--full-vram] [--catalog] [--scenarios]\n");
    std::exit(2);
}

void print_catalog(const nemo::ModelConfig& cfg, const nemo::Checkpoint& ck, const nemo::Catalog& cat) {
    std::printf("Checkpoint: %zu shards, %zu tensors, %.3f GB\n", ck.shards.size(), ck.tensors.size(), ck.total_bytes / 1e9);
    std::printf("Blocks: %zu (%d GDP + %d attention mixers; %d shortcut-MoE, %d dense FFN)\n", cfg.blocks.size(),
                cfg.count_blocks(nemo::MixerKind::GDP), cfg.count_blocks(nemo::MixerKind::Attention),
                cfg.count_blocks(nemo::FfnKind::ShortcutMoE), cfg.count_blocks(nemo::FfnKind::Dense));
    std::printf("%-16s %10s %12s %12s\n", "group", "GB", "W8-eligible", "after W8");
    uint64_t sum = 0;
    for (int g = 0; g < nemo::kGroupCount; ++g) {
        const uint64_t b = cat.group_bytes[g];
        const uint64_t el = cat.group_w8_eligible_bytes[g];
        sum += b;
        std::printf("%-16s %10.3f %12.3f %12.3f\n", nemo::group_name(nemo::Group(g)), b / 1e9, el / 1e9,
                    (b - el + nemo::w8_bytes_from_bf16(el)) / 1e9);
    }
    std::printf("%-16s %10.3f\n", "sum", sum / 1e9);
    size_t contiguous = 0, total = 0;
    for (const auto& layer : cat.experts)
        for (const auto& e : layer) {
            contiguous += e.contiguous;
            ++total;
        }
    std::printf("Routed experts: %zu x %llu B, %zu/%zu stored contiguously (single pread each)\n", total,
                (unsigned long long)cat.expert_bytes, contiguous, total);
    std::printf("KV per token: %lld B/layer FP8, %lld B/layer BF16; GDP state %lld B/layer\n\n",
                (long long)cfg.kv_bytes_per_token_per_layer(true), (long long)cfg.kv_bytes_per_token_per_layer(false),
                (long long)cfg.gdp_state_bytes_per_layer());
}

std::vector<nemo::GpuBudget> parse_gpus(const std::string& spec) {
    std::vector<nemo::GpuBudget> out;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        nemo::GpuBudget g;
        // Nominal card size in GiB; the xe driver reports ~0.11 GiB less (stolen/CCS), so mirror that.
        const double gib = std::stod(item);
        g.total_bytes = uint64_t((gib - 0.11) * double(1ull << 30));
        g.name = "sim-" + item + "GiB";
        out.push_back(g);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, gpu_spec;
    bool detect = false, catalog = false, scenarios = false;
    nemo::PlanOptions o;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (s == "--model") model = next();
        else if (s == "--gpus") gpu_spec = next();
        else if (s == "--detect") detect = true;
        else if (s == "--ctx") o.context_tokens = std::stoll(next());
        else if (s == "--kv") o.kv_fp8 = next() != "bf16";
        else if (s == "--w8") o.dense_w8 = true;
        else if (s == "--no-vision") o.include_vision = false;
        else if (s == "--no-mtp") o.include_mtp = false;
        else if (s == "--embeddings-gpu") o.embeddings_on_gpu = true;
        else if (s == "--full-vram") o.full_vram = true;
        else if (s == "--catalog") catalog = true;
        else if (s == "--scenarios") scenarios = true;
        else usage();
    }
    if (model.empty()) usage();

    try {
        const auto cfg = nemo::load_model_config(model + "/params.json");
        const auto ck = nemo::open_checkpoint(model);
        const auto cat = nemo::build_catalog(cfg, ck);
        if (catalog) print_catalog(cfg, ck, cat);

        std::vector<nemo::GpuBudget> gpus;
        if (!gpu_spec.empty()) {
            gpus = parse_gpus(gpu_spec);
        } else {
#ifdef NEMO_WITH_SYCL
            detect = true;
            for (const auto& g : nemo::enumerate_gpus()) {
                nemo::GpuBudget b;
                b.name = g.name;
                b.total_bytes = g.global_mem;
                b.free_bytes = g.free_mem;
                gpus.push_back(b);
            }
            o.host_available_bytes = nemo::host_mem_available();
#endif
        }
        (void)detect;

        if (scenarios) {
            struct S {
                const char* label;
                const char* gpus;
                bool w8;
                bool full;
            };
            const S list[] = {{"1x B50 16GB", "16", true, false},     {"1x B60 24GB", "24", true, false},
                              {"1x B70 32GB", "32", false, false},    {"1x B70 32GB (W8)", "32", true, false},
                              {"2x B70 64GB", "32,32", false, false}, {"2x B70 64GB (W8)", "32,32", true, false},
                              {"2x B70 --full-vram", "32,32", false, true}};
            for (const auto& s : list) {
                auto so = o;
                so.dense_w8 = s.w8;
                so.full_vram = s.full;
                so.host_available_bytes = 0;
                std::printf("################ %s ################\n", s.label);
                const auto plan = nemo::make_plan(cfg, cat, parse_gpus(s.gpus), so);
                std::printf("%s\n", nemo::format_plan(cfg, cat, plan).c_str());
            }
            return 0;
        }
        if (gpus.empty()) {
            std::fprintf(stderr, "no GPUs detected; pass --gpus 32,32 to simulate\n");
            return 1;
        }
        const auto plan = nemo::make_plan(cfg, cat, gpus, o);
        std::printf("%s", nemo::format_plan(cfg, cat, plan).c_str());
        return plan.ok ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
