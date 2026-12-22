// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
// Continuous-batching scheduler for multi-session serving (docs/design.md, "Scheduler").
//
// One scheduler thread owns the Engine. Requests are admitted into GDP state slots ("sessions")
// when the KV pool has room for their prompt plus a decode headroom. Every step either:
// Every step submits one micro-batch (two alternate and pipeline across the 2-GPU layer split,
// Engine::mb_submit / mb_wait): one decode row for each decoding session of that half, plus prefill
// chunks of waiting prompts in the same forward, filling a token budget as vLLM's chunked prefill
// does (short prompts complete in one step next to a long one; the expert weights read for the
// decode rows also serve the prompts). Chunks of one prompt may be in both micro-batches at
// once (each GPU queue keeps them in order).
// Out of KV pages: the lowest-priority, most recently admitted session is preempted by recompute
// (pages and GDP slot freed; its fed tokens are prefilled again when it is readmitted, first).
// Sampling is greedy for now (GPU argmax).
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <sycl/sycl.hpp>

#include "engine/engine.hpp"
#include "serve/prefix_cache.hpp"
#include "serve/sampling.hpp"
#include "serve/tool_guard.hpp"
#include "tokenizer/tekken.hpp"
#include "serve/voice_watch.hpp"
#include "vision/image.hpp"

namespace nemo {

class Engine;

using ToolGuard = ToolGuardT<TekkenTokenizer>;
using ThinkLimit = ThinkLimitT<TekkenTokenizer>;

struct GenResult {
    std::string finish;  // "stop", "length", "cancelled", "error: ..."
    int prompt_tokens = 0, completion_tokens = 0;
    int cached_tokens = 0;  // prompt tokens reused (prefix cache: resident session or shared prefix)
    double ttft_ms = 0;    // submit -> first generated token
    double decode_ms = 0;  // first -> last generated token
    int preemptions = 0;
};

struct GenRequest {
    std::vector<int32_t> prompt;
    SampleParams sample;
    std::vector<vision::ImageInput> images;  // image-token runs in the prompt, in order
    int images_end = 0;                      // prompt index after the last image token
    int max_tokens = 256;
    std::vector<int32_t> stop_tokens;  // generation ends on any of these (not passed to on_token)
    int32_t ban_token = -1;            // never generated (tool calls while tools are off)
    float tune[4] = {-1.f, -1.f, -1.f, -1.f};  // drafting: alpha, keep, send, copy (see TpPick)
    std::shared_ptr<ThinkLimit> think;   // ends long stretches of thinking (two-card engine, sampled answers)
    std::shared_ptr<ToolGuard> guard;  // keeps tool calls well formed (two-card engine, sampled answers)
    int priority = 0;                  // higher is scheduled first and preempted last
    int prefix_hint = 0;               // end of a prefix other requests likely share (system prompt + tools): checkpoint there
    std::function<void(int32_t)> on_token;          // scheduler thread
    std::function<void(const GenResult&)> on_done;  // scheduler thread
};

struct SchedOptions {
    std::string voice_url;              // two-card engine: hold back while this speech service is speaking (see voice_watch.hpp)
    double voice_share = 0.0;           // share of the time to keep writing meanwhile (0 = stop until it is silent)
    double voice_max_s = 30.0;          // never hold one step longer than this
    int chunk_idle = 1024;              // prefill token budget per micro-batch when nothing decodes
    int chunk_busy = 0;                 // prefill token budget per micro-batch while sessions decode; 0 = auto (512
                                        // at full expert coverage, else the engine chunk: misses stream per chunk)
    double pcie_share = 0.5;            // below full coverage, while sessions decode: largest share of wall time for
                                        // prefill steps that stream uncached experts over PCIe (1 = no limit)
    int max_prefills = 8;               // prompts that may share one micro-batch's prefill budget (1 = one chunk)
    int headroom_tokens = 4096;         // admission: free pages for prompt + min(max_tokens, this)
    bool pipeline = true;               // two micro-batches in flight
    bool prefix_cache = true;           // finished sessions stay resident (LRU) for the next turn
    double prefix_gb = 4.0;             // shared prefix cache: pinned host memory for GDP checkpoints (0 = off)
    double swap_gb = 8.0;               // preemption: pinned host memory for swapped-out sessions (0 = always recompute)
    int swap_min_tokens = 4096;         // shorter sessions are recomputed (prefill ~4.5K tok/s, prefix cache helps)
    bool mtp = true;                    // MTP speculative rounds while one session decodes alone (engine with MTP)
    double mtp_min_coverage = 0.0;      // ... and the expert cache covers at least this (verify misses go to the CPU)
};

struct SchedStats {
    int64_t decode_rounds = 0, decode_tokens = 0, prefill_chunks = 0, prefill_tokens = 0, preemptions = 0;
    int active = 0, waiting = 0, kv_free_pages = 0, kv_pages = 0;
    int64_t requests = 0, prompt_tokens = 0, cached_tokens = 0;  // finished requests
    int64_t resident_hits = 0, tree_hits = 0, ckpts_taken = 0;
    int64_t swaps = 0;
    int64_t spec_rounds = 0, spec_drafted = 0, spec_accepted = 0;
    int tree_nodes = 0, tree_ckpts = 0, tree_max_ckpts = 0;
};

class Scheduler {
public:
    Scheduler(Engine& eng, SchedOptions o = {});
    ~Scheduler();
    uint64_t submit(GenRequest r);  // thread-safe
    void cancel(uint64_t id);       // thread-safe
    void start();                   // background scheduler thread
    void stop();
    void run_until_idle();          // runs the loop on the calling thread until no work is left
    SchedStats stats() const;

private:
    enum class St { Waiting, Prefill, Decode };
    struct Req {
        uint64_t id = 0;
        GenRequest g;
        St st = St::Waiting;
        int slot = -1, mb = -1;
        std::vector<int32_t> fed;     // tokens fed into the session so far (KV positions)
        std::vector<int32_t> feed;    // still to submit (prompt, or fed + pending after a preemption)
        int target = 0;               // tokens to prefill since admission
        int inflight = 0;             // prefill chunks in flight
        int32_t pending = -1;         // generated, not yet fed
        int generated = 0, preempt = 0;
        uint64_t admit_seq = 0;
        double t_submit = 0, t_first = 0, t_last = 0;
        bool cancelled = false;
        int cached = 0;
        std::mt19937_64 rng;
        std::vector<int32_t> key;               // prefix-cache keys of the sequence prefilled from 0 (image tokens hashed)
        std::vector<std::pair<int, int>> spans;  // image token runs [begin, end) in the prompt
        std::vector<int> ckpts;                 // planned checkpoint positions (ascending) still to take
        std::vector<uint64_t> img_hash;
        bool swapped = false;                   // preempted to pinned host memory (resumes exactly)
        St resume_st = St::Decode;
        Engine::SwapImage* swap = nullptr;
        // two-card engine: set aside for a request of higher priority
        std::vector<int32_t> said;              // tokens given out before that
        int yields = 0, cached_first = -1;
    };
    struct PendingCkpt {  // GDP state copy in flight; the pages are held until it is inserted
        float* buf = nullptr;
        int pos = 0;
        std::vector<int32_t> key;
        std::vector<std::vector<int32_t>> pages;
        std::vector<sycl::event> ev;
    };
    std::deque<PendingCkpt> pend_;
    std::unique_ptr<PrefixCache> pc_;
    std::deque<std::shared_ptr<const std::vector<int32_t>>> recent_;  // recent prompt keys (divergence points)
    void plan_ckpts(Req& r, int from, int tree_match);
    void queue_ckpt(int slot, const std::vector<int32_t>& key, int pos);  // after the session's queued work
    // pending checkpoint whose GDP state lands in buf when ev completes (pages of [0, pos) held now)
    void hold_ckpt(int slot, const std::vector<int32_t>& key, int pos, float* buf, std::vector<sycl::event> ev);
    void flush_ckpts(bool wait);
    bool evict_lru(int protect_node, int keep_slot);
    std::vector<int32_t> fed_key(const Req& r) const;
    struct Resident {  // a finished session kept for prefix reuse
        bool valid = false;
        std::vector<int32_t> fed;
        int snap = 0;  // GDP snapshot position (end of its prompt), 0 = none
        uint64_t used = 0;
    };
    std::vector<Resident> res_;
    std::vector<int> snap_len_;  // per slot: position of the slot's GDP snapshot (0 = none)
    uint64_t clock_ = 0;
    bool evict_resident(int keep_slot = -1);  // LRU; false if none
    int32_t pick(Req& r, int mb, int row, int32_t greedy);
    int32_t pick_from(Req& r, std::vector<std::pair<int32_t, float>>& cand, int32_t greedy);
    int32_t couple_from(Req& r, std::vector<std::pair<int32_t, float>>& cand, int32_t greedy, int32_t draft, const std::vector<std::pair<int32_t, float>>& rd);
    bool prefill_images(Req& r);
    bool step();
    bool step_tp();
    std::unique_ptr<VoiceWatch> voice_;
    double voice_held_ms_ = 0;  // this request  // one scheduling step; false when idle
    Req* spec_candidate();
    void spec_step(Req& r);
    bool spec2_ok() const;                 // exactly two sessions decode, nothing else to do
    bool submit_spec(int k);               // the decoding session of micro-batch k: draft + verify micro-batch
    void wait_spec(int k);
    void emit_spec(Req& r, const std::vector<int32_t>& drafts, int acc, int32_t fin);
    std::vector<int32_t> mbdrafts_[2];
    bool mbslow_[2] = {false, false};      // micro-batch carries a PCIe-bound prefill
    double slow_t0_[2] = {0, 0};
    bool bg_submit_ = false;               // submit_mb builds the piecewise background prefill (1 GPU)
    bool want_bg() const;
    bool any_decoding() const {
        for (Req* r : slots_)
            if (r && r->st == St::Decode) return true;
        return false;
    }
    double slow_ok_ms_ = 0;                // no PCIe-bound prefill step before this time (decode gets its share)
    bool use_mtp_ = false;
    size_t swap_used_ = 0;
    bool resume_swapped(Req& r);  // admission of a swapped-out request; false: no room yet
    void admit();
    void first_token(Req& r, int32_t t);
    void submit_mb(int k);
    void wait_mb(int k);
    void drain();
    void finish(Req& r, const std::string& why);
    bool make_room(int pages, const Req* keep, int avoid_mb);
    void preempt(Req& r);
    void pull_new();

    Engine& eng_;
    SchedOptions o_;
    std::vector<Req*> slots_;  // slot -> request
    std::deque<Req*> waiting_;
    std::vector<std::unique_ptr<Req>> live_;
    bool inflight_[2] = {false, false};
    std::vector<Req*> mbreq_[2];  // members submitted with the in-flight micro-batch
    std::vector<Req*> mbpf_[2];                    // prefill parts submitted with the micro-batch
    std::vector<std::vector<int32_t>> mbchunk_[2];  // their tokens
    int next_mb_ = 0;
    int cache_steps_ = 0;
    uint64_t next_id_ = 1, admit_seq_ = 0;
    SchedStats st_;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Req>> incoming_;
    std::vector<uint64_t> cancels_;
    std::thread th_;
    std::atomic<bool> run_{false};
};

}  // namespace nemo
