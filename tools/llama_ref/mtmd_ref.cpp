// Offline vision reference (not part of the engine): encode one image with llama.cpp PR #35028's
// mtmd (CPU, F32 mmproj GGUF) and write the projected image embeddings:
//   int32 n_tokens, int32 n_embd, then float[n_tokens][n_embd]  (includes [IMG_BREAK] rows, if any)
//   mtmd_ref TEXT.gguf MMPROJ.gguf IMAGE OUT.bin [threads]
// The text model is loaded vocab-only (mtmd needs its embedding width / special tokens).
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: mtmd_ref TEXT.gguf MMPROJ.gguf IMAGE OUT.bin [threads]\n");
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.n_threads = argc > 5 ? std::atoi(argv[5]) : 12;
    cp.warmup = false;
    cp.print_timings = true;
    mtmd_context* ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) { std::fprintf(stderr, "mtmd_init_from_file failed\n"); return 1; }
    auto bw = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!bw.bitmap) { std::fprintf(stderr, "cannot load image\n"); return 1; }
    std::fprintf(stderr, "image %u x %u\n", mtmd_bitmap_get_nx(bw.bitmap), mtmd_bitmap_get_ny(bw.bitmap));
    const char* marker = mtmd_default_marker();
    mtmd_input_text txt{marker, std::strlen(marker), false, true};
    mtmd_input_chunks* chunks = mtmd_input_chunks_init();
    const mtmd_bitmap* bm[1] = {bw.bitmap};
    if (mtmd_tokenize(ctx, chunks, &txt, bm, 1) != 0) { std::fprintf(stderr, "tokenize failed\n"); return 1; }
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const mtmd_input_chunk* ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        const size_t n = mtmd_input_chunk_get_n_tokens(ch);
        const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(ch);
        std::fprintf(stderr, "image chunk: %zu tokens (n_pos %d)\n", n, int(mtmd_image_tokens_get_n_pos(it)));
        if (mtmd_encode_chunk(ctx, ch) != 0) { std::fprintf(stderr, "encode failed\n"); return 1; }
        const float* e = mtmd_get_output_embd(ctx);
        int32_t ne = llama_model_n_embd_inp(model);
        if (ne <= 0) ne = 3072;  // vocab-only load reports 0: the NemoChonk text width
        const int32_t nt = int32_t(n);
        FILE* f = std::fopen(argv[4], "wb");
        std::fwrite(&nt, 4, 1, f);
        std::fwrite(&ne, 4, 1, f);
        std::fwrite(e, 4, size_t(nt) * ne, f);
        std::fclose(f);
        std::fprintf(stderr, "wrote %d x %d embeddings to %s\n", nt, ne, argv[4]);
        return 0;
    }
    std::fprintf(stderr, "no image chunk\n");
    return 1;
}
