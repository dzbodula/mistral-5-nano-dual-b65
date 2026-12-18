// Tensor-parallel decode on 2 GPUs (opt-in, `--tp`; the default 2-GPU mode is the layer split).
//
// Every block runs on both GPUs at once, each with half of the weights:
//   GDP: heads 0-11 / 12-23 (q|k|v|beta|decay|gate rows, conv channels, state), wo column halves.
//   Attention: q heads 0-7 / 8-15, wo column halves; K/V/indexer projections, the indexer and
//              the KV cache are replicated (one KV head).
//   Shared expert / dense FFN: w1 row halves, w2 column halves.
//   Routed experts: expert e belongs to GPU e % 2 (VRAM cache of its own experts, misses read
//              pinned host memory zero-copy); the router, latent projections and norms are replicated.
//   LM head: vocabulary halves; the host takes the max of both GPUs' packed argmax keys.
// Partial sums meet in kernels::allreduce2 (pinned host memory, in-kernel flag handshake): one
// per mixer and one per FFN (shared + routed latent fused: 3072 + 768 floats), 72 per token. The
// wide residual is replicated, so both GPUs hold bit-identical state. Each GPU records its token
// forward as a SYCL graph per attention bucket; the host submits both and waits for both.
// The prompt is fed token by token (batched TP prefill and MTP are not implemented yet).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/config.hpp"

namespace nemo {

struct EngineOptions;

class TpEngine {
public:
    TpEngine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt);
    ~TpEngine();
    int32_t step(int32_t token, std::vector<float>* logits_out = nullptr);
    int32_t prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out = nullptr);
    void reset();
    int pos() const;
    double coverage() const;
    void print_profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace nemo
