// Tensor-parallel decode + speculative MTP engine on 2 Intel Arc Pro Battlemage GPUs (`--tp`).
//
// Features:
//   - Direct-to-VRAM streaming expert loader (no 48 GB pinned host-RAM expert copy; < 2.2 GB host RAM).
//   - Level Zero P2P self-flagging mailbox all-reduce (BF16/FP32, auto fallback to host mailbox).
//   - Full multi-token TP2 forward (M = 1..6) captured as SYCL graphs per (M, attention bucket).
//   - Sharded TP2 native MTP speculative decoding (depth 1..5, 100% resident MTP experts) with
//     lossless W4-g32 draft LM head (--draft-vocab) and lossless N-gram suffix copy lookup (--lookup).
//   - Fast batched TP2 prefill (chunks of M = 6).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "model/config.hpp"

namespace nemo {

struct EngineOptions;
struct SpecStats;

class TpEngine {
public:
    TpEngine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt);
    ~TpEngine();
    int32_t step(int32_t token, std::vector<float>* logits_out = nullptr);
    int32_t prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out = nullptr);
    std::vector<int32_t> spec_round(int32_t tn);
    // Teacher-forced scoring: runs toks (M <= 12) through the multi-row path, returns [M][vocab] logits.
    void forward_rows(const std::vector<int32_t>& toks, std::vector<float>& all);
    void screen_report() const;  // two-pass output head against the full W8 head, over the forward_rows calls so far
    void depth_report() const;   // time per draft step and per verify size
    const SpecStats& spec_stats() const;
    void reset();
    int pos() const;
    double coverage() const;
    void print_profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace nemo
