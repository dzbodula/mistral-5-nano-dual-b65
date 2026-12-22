// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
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
#include <functional>
#include <utility>
#include <vector>

#include "model/config.hpp"

namespace nemo {

struct EngineOptions;
struct SpecStats;

// Sampling rule for spec_round_sampled: pick() draws one token from (token, logit) candidates; candidates below pfloor x the top probability may be missing.
struct TpPick {
    float temperature = 1.f, pfloor = 1e-4f;
    std::function<int32_t(std::vector<std::pair<int32_t, float>>&, int32_t greedy)> pick;
    // Drafts drawn at random: couple() returns the draft with probability min(1, p/r) and else a draw from what p has above r, which is a draw from p.
    std::function<int32_t(std::vector<std::pair<int32_t, float>>&, int32_t greedy, int32_t draft, const std::vector<std::pair<int32_t, float>>& r)> couple;
    std::function<double()> uniform;
    float alpha = -1.f, keep = -1.f, send = -1.f, copy = -1.f;  // >= 0: instead of the engine's own settings (tuning)
};

class TpEngine {
public:
    TpEngine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt);
    ~TpEngine();
    int32_t step(int32_t token, std::vector<float>* logits_out = nullptr);
    int32_t prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out = nullptr);
    std::vector<int32_t> spec_round(int32_t tn);
    std::vector<int32_t> spec_round_sampled(int32_t tn, const TpPick& pick);  // same, drawing from the target distribution
    bool can_sample_spec() const;
    void set_ban(int32_t token);  // the output head never chooses this token (-1: none), until the next call
    const std::vector<int32_t>& last_round() const;  // the tokens the last round verified: tn, drafts
    // Teacher-forced scoring: runs toks (M <= 12) through the multi-row path, returns [M][vocab] logits.
    void forward_rows(const std::vector<int32_t>& toks, std::vector<float>& all);
    // The same through the prompt-reading path: toks[0..n-2] as one chunk (at most 512), logits of every row; toks[n-1] is the next token.
    void forward_wide(const std::vector<int32_t>& toks, std::vector<float>& all);
    // Called before every step of prompt reading (e.g. to wait for another program that needs the cards); return false to give up: prefill then
    // returns -1 and what was read so far stays usable.
    void set_between(std::function<bool()> f);
    // Conversation reuse. begin() replaces reset() for a new prompt: keeps the longest part of the last conversation the prompt starts with
    // (down to a saved state) and returns its length; prefill() then takes the rest. hint: end of a prefix other prompts likely share (a state
    // is saved there). end() saves the state after an answer; drop: tokens of the last round after the end of the answer.
    int begin(const std::vector<int32_t>& prompt, int hint = 0);
    void end(int drop = 0);
    int set_wide_min(int rows);  // prompts of fewer rows use the small steps; returns the old value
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
