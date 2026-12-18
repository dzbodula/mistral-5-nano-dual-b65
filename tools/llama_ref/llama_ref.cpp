// Offline parity reference (not part of the engine): run llama.cpp PR #35028 (CPU) on the exact
// prompt token ids the engine uses, greedy-decode N steps and write the logits in nemo_run's
// --parity-ref format: int32 steps, int32 vocab, then per step: int32 token, float logits[vocab]
// (step 0 = after the prompt, step s = after feeding token s-1).
//   llama_ref MODEL.gguf IDS.bin STEPS OUT.bin [threads]
// IDS.bin: int32 prompt token ids (nemo_run --dump-ids).
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: llama_ref MODEL.gguf IDS.bin STEPS OUT.bin [threads]\n");
        return 1;
    }
    const int steps = std::atoi(argv[3]);
    const int threads = argc > 5 ? std::atoi(argv[5]) : 12;
    std::vector<llama_token> ids;
    if (FILE* f = std::fopen(argv[2], "rb")) {
        int32_t t;
        while (std::fread(&t, 4, 1, f) == 1) ids.push_back(t);
        std::fclose(f);
    }
    if (ids.empty()) { std::fprintf(stderr, "no prompt ids\n"); return 1; }
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = uint32_t(ids.size() + steps + 16);
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(model));
    FILE* out = std::fopen(argv[4], "wb");
    int32_t s32 = steps, v32 = V;
    std::fwrite(&s32, 4, 1, out);
    std::fwrite(&v32, 4, 1, out);
    // prompt in batches; logits only for the last token
    for (size_t i = 0; i < ids.size(); i += 512) {
        const int n = int(std::min<size_t>(512, ids.size() - i));
        if (llama_decode(ctx, llama_batch_get_one(ids.data() + i, n)) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
    }
    for (int s = 0; s < steps; ++s) {
        const float* lg = llama_get_logits_ith(ctx, -1);
        int32_t best = 0;
        for (int i = 1; i < V; ++i)
            if (lg[i] > lg[best]) best = i;
        std::fwrite(&best, 4, 1, out);
        std::fwrite(lg, 4, size_t(V), out);
        std::fprintf(stderr, "\r[llama_ref] step %d/%d", s + 1, steps);
        if (s + 1 < steps) {
            llama_token t = best;
            if (llama_decode(ctx, llama_batch_get_one(&t, 1)) != 0) { std::fprintf(stderr, "decode failed\n"); return 1; }
        }
    }
    std::fclose(out);
    std::fprintf(stderr, "\n[llama_ref] wrote %d steps to %s\n", steps, argv[4]);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
