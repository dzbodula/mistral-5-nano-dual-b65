// Host-only tests: JSON parser, and (when NEMO_MODEL points at the snapshot)
// config validation, catalog coverage and planner invariants on the real headers.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/fp8.hpp"
#include "model/safetensors.hpp"
#include "plan/planner.hpp"
#include "util/json.hpp"

static int g_failures = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)

static void test_json() {
    auto v = nemo::json::parse(R"({"a": 1, "b": [true, null, -2.5e1], "c": "x\u00e9\n", "d": {"e": 123456789012}})");
    CHECK(v["a"].as_int() == 1);
    CHECK(v["b"].size() == 3);
    CHECK(v["b"][0].as_bool());
    CHECK(v["b"][1].is_null());
    CHECK(std::fabs(v["b"][2].as_double() + 25.0) < 1e-12);
    CHECK(v["c"].as_string() == "x\xc3\xa9\n");
    CHECK(v["d"]["e"].as_int() == 123456789012LL);
    CHECK(v["missing"].is_null());
    bool threw = false;
    try {
        nemo::json::parse("{\"a\": }");
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
}

static void test_model(const std::string& dir) {
    const auto cfg = nemo::load_model_config(dir + "/params.json");
    CHECK(cfg.blocks.size() == 40);
    CHECK(cfg.blocks[0].mixer == nemo::MixerKind::GDP && cfg.blocks[0].ffn == nemo::FfnKind::Dense);
    CHECK(cfg.blocks[3].mixer == nemo::MixerKind::Attention && cfg.blocks[3].ffn == nemo::FfnKind::ShortcutMoE);
    CHECK(cfg.blocks[3].mixer_sublayer == 5);
    CHECK(cfg.kv_bytes_per_token_per_layer(true) == 644);
    CHECK(cfg.gdp_state_bytes_per_layer() == 24 * 128 * 64 * 4 + 16896 * 3 * 2);

    const auto ck = nemo::open_checkpoint(dir);
    CHECK(ck.total_bytes == 63283851710ull);
    CHECK(ck.tensors.size() == 60861);

    const auto cat = nemo::build_catalog(cfg, ck);
    CHECK(cat.refs.size() == ck.tensors.size());  // everything classified
    CHECK(cat.moe_blocks.size() == 28);
    CHECK(cat.expert_bytes == 3342336ull);
    CHECK(cat.bytes(nemo::Group::RoutedExpert) == 28ull * 512 * 3342336);
    CHECK(cat.bytes(nemo::Group::MTPExpert) == 512ull * 3342336);
    uint64_t sum = 0;
    for (auto b : cat.group_bytes) sum += b;
    CHECK(sum == ck.total_bytes);

    // Planner invariants: default policy keeps all experts on the host.
    nemo::PlanOptions o;
    std::vector<nemo::GpuBudget> two(2);
    two[0].name = two[1].name = "b70";
    two[0].total_bytes = two[1].total_bytes = 0x7f9000000ull;  // usable VRAM the xe driver reports for a B70
    auto plan = nemo::make_plan(cfg, cat, two, o);
    CHECK(plan.ok);
    CHECK(plan.host_pinned_bytes == 29ull * 512 * 3342336);
    CHECK(plan.gpus[0].first_block == 0 && plan.gpus[1].last_block == 39);
    CHECK(plan.gpus[1].has_lm_head && plan.gpus[1].has_mtp);
    int vision = int(plan.gpus[0].has_vision) + int(plan.gpus[1].has_vision);
    CHECK(vision == 1);
    // --full-vram with vision + MTP + 1M context must not fit in 2x32GB (the reason it is opt-in).
    o.full_vram = true;
    o.context_tokens = 1 << 20;
    plan = nemo::make_plan(cfg, cat, two, o);
    CHECK(!plan.ok);
}

// e4m3_round vs brute force over the E4M3 grid (nearest, ties to the even code, saturate at 448).
static void test_fp8() {
    float grid[127];  // non-negative finite e4m3fn codes 0..126 (127 = NaN)
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        grid[c] = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.f + m / 8.f, e - 7);
    }
    auto brute = [&](float v) {
        const float a = std::fabs(v);
        int best = 0;
        for (int c = 1; c < 127; ++c) {
            const float d = std::fabs(grid[c] - a), db = std::fabs(grid[best] - a);
            if (d < db || (d == db && (c & 1) == 0)) best = c;
        }
        return std::copysign(grid[best], v);
    };
    int bad = 0;
    uint32_t x = 12345;
    for (int i = 0; i < 200000 && bad < 5; ++i) {
        x = x * 1664525u + 1013904223u;
        float v = std::ldexp(float(x >> 8) / 16777216.f, int(x % 22) - 12) * ((x & 128) ? -1.f : 1.f);
        if (i < 254) v = (i & 1 ? -1.f : 1.f) * 0.5f * (grid[i / 2] + grid[i / 2 + 1 < 127 ? i / 2 + 1 : 126]);  // exact midpoints
        if (nemo::fp8::e4m3_round(v) != brute(v)) {
            std::fprintf(stderr, "  e4m3_round(%.9g) = %.9g, expected %.9g\n", v, nemo::fp8::e4m3_round(v), brute(v));
            ++bad;
        }
    }
    CHECK(bad == 0);
    CHECK(nemo::fp8::e4m3_round(1000.f) == 448.f);
    CHECK(nemo::fp8::ue8m0_scale(448.f) == 1.f && nemo::fp8::ue8m0_scale(449.f) == 2.f && nemo::fp8::ue8m0_scale(100.f) == 0.25f);
}

int main() {
    test_json();
    test_fp8();
    if (const char* m = std::getenv("NEMO_MODEL")) {
        try {
            test_model(m);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL exception: %s\n", e.what());
            ++g_failures;
        }
    } else {
        std::printf("NEMO_MODEL not set: skipping checkpoint tests\n");
    }
    std::printf(g_failures ? "%d FAILURES\n" : "all tests passed\n", g_failures);
    return g_failures ? 1 : 0;
}
