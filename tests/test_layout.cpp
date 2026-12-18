// Layout planner on simulated GPU sets (no GPU needed).
#include <cstdio>
#include <string>

#include "engine/layout.hpp"

using namespace nemo::layout;

namespace {
int fails = 0;
void expect(bool c, const std::string& what) {
    if (!c) ++fails;
    std::printf("[%s] %s\n", c ? "OK" : "FAIL", what.c_str());
}

// Model-like input: 40 blocks, 28 MoE, 8 attention, 32 GDP; W8 sizes (~4.6 GB dense in total).
Input model(std::vector<Gpu> g, bool vision, double kv_gb, int sessions = 16) {
    Input in;
    in.gpus = std::move(g);
    const std::string pat = "M- M- M *E ME ME M *E ME ME ME M *E ME ME ME M *E ME ME ME M *E ME ME ME M *E ME ME ME M *E ME ME M *E ME M- M-";
    size_t i = 0;
    while (i < pat.size()) {
        if (pat[i] == ' ') { ++i; continue; }
        Block b;
        const bool attn = pat[i] == '*';
        const char f = i + 1 < pat.size() ? pat[i + 1] : ' ';
        b.moe = f == 'E';
        b.dense = attn ? 0.06e9 : 0.066e9;
        if (b.moe) b.dense += 0.05e9 + 0.012e9;  // shared expert + routing
        if (f == '-') b.dense += 0.08e9;
        b.read = b.dense + (b.moe ? 10 * 3342336.0 : 0);
        b.kv_layers = attn ? 1 : 0;
        b.state = attn ? 0 : sessions * 0.87e6;
        in.blocks.push_back(b);
        i += (f == 'E' || f == '-') ? 2 : 1;
    }
    in.last_fixed = 0.86e9;
    in.last_read = 0.86e9;
    in.vision = vision ? 3.34e9 : 0;
    in.kv_layer_page = 82944;
    in.pool_pages = int64_t(kv_gb * 1e9 / (8 * 82944.0));
    in.workspace = 1.1e9;
    in.slot = 3342336;
    return in;
}

void show(const char* name, const Plan& p) {
    std::printf("%s: %s coverage %.1f%%, max uncached %.0f, vision GPU%d\n", name, p.ok ? "ok" : p.why.c_str(), 100 * p.coverage(), p.max_uncached, p.vision_gpu);
    for (size_t g = 0; g < p.gpus.size(); ++g)
        std::printf("   GPU%zu blocks %2d-%2d MoE %2d fixed %.2f GB coverage %.1f%% time %.2f ms%s\n", g, p.gpus[g].b0, p.gpus[g].b1 - 1, p.gpus[g].moe_layers,
                    p.gpus[g].fixed / 1e9, 100 * p.gpus[g].coverage, 1e3 * p.gpus[g].time, p.gpus[g].vision ? " +vision" : "");
}
}  // namespace

int main() {
    const Gpu B50{16e9 - 1e9, 224e9}, B60{24e9 - 1e9, 456e9}, B70{34.2e9 - 1e9, 608e9};
    {
        Plan p = plan(model({B70, B70}, true, 12));
        show("2x B70 + vision, KV 12 GB", p);
        expect(p.ok && std::abs(p.gpus[0].coverage - p.gpus[1].coverage) < 0.05, "2x B70: coverage balanced across GPUs");
        Input in = model({B70, B70}, true, 12);
        in.forced_split = 20;
        Plan f = plan(in);
        show("2x B70 + vision, fixed split 20", f);
        expect(p.max_uncached < f.max_uncached, "auto split streams fewer uncached experts than the fixed split");
    }
    {
        Plan p = plan(model({B70, B70}, false, 6));
        show("2x B70 text, KV 6 GB", p);
        expect(p.ok && p.max_uncached == 0, "2x B70 text with a 6 GB pool: everything cached");
        expect(std::abs(p.gpus[0].time - p.gpus[1].time) / p.gpus[0].time < 0.15, "full coverage: pipeline balanced by per-token time");
    }
    {
        Plan p = plan(model({B50}, true, 2, 4));
        show("1x B50 + vision, KV 2 GB", p);
        expect(p.ok && p.gpus.size() == 1 && p.gpus[0].coverage < 0.15, "1x B50 fits with a small cache");
        Plan q = plan(model({B60}, false, 4, 8));
        show("1x B60 text, KV 4 GB", q);
        expect(q.ok, "1x B60 fits");
    }
    {
        Plan p = plan(model({B70, B60}, true, 8));
        show("B70 + B60 + vision", p);
        Input in = model({B70, B60}, true, 8);
        in.forced_split = 20;
        expect(p.ok && p.max_uncached < plan(in).max_uncached, "mixed cards: better than the even split");
        expect(p.gpus[0].b1 - p.gpus[0].b0 > p.gpus[1].b1 - p.gpus[1].b0, "mixed cards: the B70 takes more blocks");
    }
    {
        Plan p3 = plan(model({B60, B60, B60}, true, 8));
        show("3x B60 + vision", p3);
        expect(p3.ok && p3.gpus.size() == 3, "3 GPUs planned");
        Plan p4 = plan(model({B50, B50, B50, B50}, true, 4));
        show("4x B50 + vision", p4);
        expect(p4.ok && p4.gpus.size() == 4, "4 GPUs planned");
    }
    {
        Plan p = plan(model({{6e9, 224e9}}, true, 2));
        show("6 GB card", p);
        expect(!p.ok && !p.why.empty(), "too small: refused with a reason");
    }
    std::printf(fails ? "%d FAILED\n" : "all tests passed\n", fails);
    return fails ? 1 : 0;
}
