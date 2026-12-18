#include "plan/planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace nemo {
namespace {

constexpr uint64_t kSlotAlign = 64ull << 10;

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

double gb(uint64_t b) { return double(b) / 1e9; }
double gbs(int64_t b) { return double(b) / 1e9; }

uint64_t block_dense_bytes(const Catalog& cat, int blk, bool w8) {
    const auto& bb = cat.block_bytes[blk];
    uint64_t total = bb.total();
    if (w8) total = total - bb.w8_eligible + w8_bytes_from_bf16(bb.w8_eligible);
    return total;
}

uint64_t group_bytes_maybe_w8(const Catalog& cat, Group g, bool w8) {
    uint64_t total = cat.bytes(g);
    if (!w8) return total;
    uint64_t el = cat.group_w8_eligible_bytes[size_t(g)];
    return total - el + w8_bytes_from_bf16(el);
}

struct Assignment {
    std::vector<int> first;  // first block per GPU (last is first[i+1]-1)
    int vision_gpu = -1;
};

std::vector<GpuPlan> evaluate(const ModelConfig& cfg, const Catalog& cat, const std::vector<GpuBudget>& gpus,
                              const PlanOptions& o, const Assignment& a, uint64_t slot) {
    const int n = int(gpus.size());
    const int nb = int(cfg.blocks.size());
    std::vector<GpuPlan> out(n);
    const int64_t kv_tok_attn = cfg.kv_bytes_per_token_per_layer(o.kv_fp8);
    const int64_t kv_tok_mtp = cfg.kv_bytes_per_token_per_layer(false);  // MTP cache is BF16 in the reference
    for (int g = 0; g < n; ++g) {
        GpuPlan& p = out[g];
        p.name = gpus[g].name;
        p.budget = gpus[g].free_bytes ? gpus[g].free_bytes : gpus[g].total_bytes;
        p.first_block = a.first[g];
        p.last_block = (g + 1 < n ? a.first[g + 1] : nb) - 1;
        int attn = 0, gdp = 0;
        for (int b = p.first_block; b <= p.last_block; ++b) {
            p.dense_bytes += block_dense_bytes(cat, b, o.dense_w8);
            const auto& spec = cfg.blocks[b];
            attn += spec.mixer == MixerKind::Attention;
            gdp += spec.mixer == MixerKind::GDP;
            p.moe_layers += spec.ffn == FfnKind::ShortcutMoE;
        }
        p.kv_bytes = uint64_t(attn) * uint64_t(kv_tok_attn) * uint64_t(o.context_tokens);
        p.state_bytes = uint64_t(gdp) * uint64_t(cfg.gdp_state_bytes_per_layer());
        p.reserve_bytes = o.workspace_bytes + o.driver_reserve_bytes;
        p.experts_owned = int64_t(p.moe_layers) * cfg.n_experts;

        if (g == n - 1) {
            p.has_lm_head = true;
            p.lm_head_bytes = group_bytes_maybe_w8(cat, Group::LMHead, o.dense_w8) + cat.bytes(Group::Globals);
            if (o.include_mtp && cfg.mtp_layers > 0) {
                p.has_mtp = true;
                p.mtp_bytes = group_bytes_maybe_w8(cat, Group::MTPDense, o.dense_w8);
                p.kv_bytes += uint64_t(kv_tok_mtp) * uint64_t(o.context_tokens);
                p.experts_owned += cfg.n_experts;
            }
        }
        if (g == 0 && o.embeddings_on_gpu) {
            p.has_embeddings = true;
            p.embedding_bytes = cat.bytes(Group::Embedding);
        }
        if (g == a.vision_gpu) {
            p.has_vision = true;
            p.vision_bytes = group_bytes_maybe_w8(cat, Group::Vision, o.dense_w8);
        }
        p.cache_bytes = int64_t(p.budget) - int64_t(p.fixed_bytes());
        p.cache_slots = p.cache_bytes > 0 ? p.cache_bytes / int64_t(slot) : 0;
        p.cache_slots = std::min(p.cache_slots, p.experts_owned);  // never cache more than exists
    }
    return out;
}

double score(const std::vector<GpuPlan>& ps) {
    double worst = 1e9;
    for (const auto& p : ps) {
        if (p.cache_bytes < 0) return -1e9 + double(p.cache_bytes) / 1e9;
        if (p.experts_owned) worst = std::min(worst, p.cache_coverage());
    }
    return worst;
}

}  // namespace

Plan make_plan(const ModelConfig& cfg, const Catalog& cat, const std::vector<GpuBudget>& gpus, const PlanOptions& o) {
    Plan plan;
    plan.opts = o;
    plan.expert_slot_bytes = round_up(cat.expert_bytes, kSlotAlign);
    if (gpus.empty()) {
        plan.ok = false;
        plan.errors.push_back("no GPUs");
        return plan;
    }
    const int n = int(gpus.size());
    const int nb = int(cfg.blocks.size());
    const bool want_vision = o.include_vision && cfg.has_vision;

    Assignment best;
    std::vector<GpuPlan> best_plan;
    double best_score = -1e18;

    auto consider = [&](const Assignment& a) {
        auto ps = evaluate(cfg, cat, gpus, o, a, plan.expert_slot_bytes);
        double s = score(ps);
        if (s > best_score) {
            best_score = s;
            best = a;
            best_plan = std::move(ps);
        }
    };

    if (n == 1) {
        consider({{0}, want_vision ? 0 : -1});
    } else if (n == 2) {
        for (int s = 1; s < nb; ++s)
            for (int v = want_vision ? 0 : -1; v < (want_vision ? 2 : 0); ++v) consider({{0, s}, v});
    } else {
        // Equal share of MoE layers per GPU, vision on GPU 0.
        Assignment a;
        a.first.push_back(0);
        const int moe_total = cfg.count_blocks(FfnKind::ShortcutMoE);
        int seen = 0;
        for (int b = 0; b < nb && int(a.first.size()) < n; ++b) {
            if (cfg.blocks[b].ffn == FfnKind::ShortcutMoE) ++seen;
            if (seen >= moe_total * int(a.first.size()) / n && b + 1 < nb && b + 1 > a.first.back())
                a.first.push_back(b + 1);
        }
        while (int(a.first.size()) < n) a.first.push_back(nb - 1);
        a.vision_gpu = want_vision ? 0 : -1;
        consider(a);
    }
    plan.gpus = std::move(best_plan);

    // Host side.
    uint64_t experts_total = uint64_t(cat.experts.size()) * cfg.n_experts * cat.expert_bytes;
    if (o.include_mtp) experts_total += uint64_t(cat.mtp_experts.size()) * cat.expert_bytes;
    plan.host_pinned_bytes = o.full_vram ? (512ull << 20) : experts_total;  // full-vram: staging only
    plan.host_other_bytes = (o.embeddings_on_gpu ? 0 : cat.bytes(Group::Embedding)) + (1ull << 30);

    for (const auto& p : plan.gpus) {
        if (p.cache_bytes < 0) {
            plan.ok = false;
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s: fixed allocations exceed VRAM by %.2f GB (reduce --ctx, enable --w8, drop vision/MTP)",
                          p.name.c_str(), gbs(-p.cache_bytes));
            plan.errors.push_back(buf);
        } else if (o.full_vram && p.cache_slots < p.experts_owned) {
            plan.ok = false;
            char buf[256];
            std::snprintf(buf, sizeof buf, "%s: --full-vram needs %lld expert slots (%.2f GB) but only %lld fit (%.2f GB free)",
                          p.name.c_str(), (long long)p.experts_owned, gb(uint64_t(p.experts_owned) * plan.expert_slot_bytes),
                          (long long)p.cache_slots, gbs(p.cache_bytes));
            plan.errors.push_back(buf);
        }
    }
    if (o.host_available_bytes) {
        const uint64_t need = plan.host_pinned_bytes + plan.host_other_bytes + o.host_reserve_bytes;
        if (need > o.host_available_bytes) {
            plan.ok = false;
            char buf[256];
            std::snprintf(buf, sizeof buf, "host RAM: need %.1f GB (incl. %.1f GB reserve), only %.1f GB available", gb(need),
                          gb(o.host_reserve_bytes), gb(o.host_available_bytes));
            plan.errors.push_back(buf);
        }
    }
    if (!o.kv_fp8) plan.warnings.push_back("BF16 KV cache: 2x the FP8 footprint");
    if (o.context_tokens > cfg.max_positions) plan.warnings.push_back("context exceeds the model's max_position_embeddings");
    return plan;
}

std::string format_plan(const ModelConfig& cfg, const Catalog& cat, const Plan& plan) {
    std::ostringstream os;
    char buf[512];
    const auto& o = plan.opts;
    std::snprintf(buf, sizeof buf,
                  "Policy: %s | ctx %lld tokens | KV %s | dense %s | vision %s | MTP %s | embeddings on %s\n",
                  o.full_vram ? "FULL-VRAM (opt-in)" : "hybrid offload (experts in pinned host RAM)",
                  (long long)o.context_tokens, o.kv_fp8 ? "FP8" : "BF16", o.dense_w8 ? "W8 (lossy)" : "BF16",
                  o.include_vision ? "yes" : "no", o.include_mtp ? "yes" : "no", o.embeddings_on_gpu ? "GPU0" : "host");
    os << buf;
    std::snprintf(buf, sizeof buf, "Expert slot: %llu B (%llu B payload), %zu trunk MoE layers x %d experts%s\n\n",
                  (unsigned long long)plan.expert_slot_bytes, (unsigned long long)cat.expert_bytes, cat.moe_blocks.size(),
                  cfg.n_experts, o.include_mtp ? " + 512 MTP experts" : "");
    os << buf;

    for (size_t g = 0; g < plan.gpus.size(); ++g) {
        const auto& p = plan.gpus[g];
        std::snprintf(buf, sizeof buf, "GPU%zu %s  budget %.2f GB  blocks %d-%d (%d MoE layers)%s%s%s\n", g, p.name.c_str(),
                      gb(p.budget), p.first_block, p.last_block, p.moe_layers, p.has_lm_head ? " +lm_head" : "",
                      p.has_mtp ? " +mtp" : "", p.has_vision ? " +vision" : "");
        os << buf;
        auto row = [&](const char* label, uint64_t b) {
            if (!b) return;
            std::snprintf(buf, sizeof buf, "    %-28s %8.3f GB\n", label, gb(b));
            os << buf;
        };
        row("dense trunk (own blocks)", p.dense_bytes);
        row("lm_head + final norm", p.lm_head_bytes);
        row("mtp dense", p.mtp_bytes);
        row("vision tower", p.vision_bytes);
        row("embeddings", p.embedding_bytes);
        row("KV cache", p.kv_bytes);
        row("GDP recurrent state", p.state_bytes);
        row("workspace + driver reserve", p.reserve_bytes);
        std::snprintf(buf, sizeof buf, "    %-28s %8.3f GB\n", "= fixed", gb(p.fixed_bytes()));
        os << buf;
        std::snprintf(buf, sizeof buf, "    %-28s %8.3f GB -> %lld / %lld expert slots (%.1f%% coverage)\n",
                      "expert cache", gbs(std::max<int64_t>(p.cache_bytes, 0)), (long long)p.cache_slots,
                      (long long)p.experts_owned, 100.0 * p.cache_coverage());
        os << buf;
    }
    std::snprintf(buf, sizeof buf, "\nHost: pinned %.2f GB (%s), other %.2f GB (embeddings, staging, CPU-expert scratch)\n",
                  gb(plan.host_pinned_bytes), o.full_vram ? "staging only" : "all routed experts",
                  gb(plan.host_other_bytes));
    os << buf;
    for (const auto& w : plan.warnings) os << "WARNING: " << w << "\n";
    for (const auto& e : plan.errors) os << "ERROR: " << e << "\n";
    os << (plan.ok ? "PLAN OK\n" : "PLAN FAILED\n");
    return os.str();
}

}  // namespace nemo
