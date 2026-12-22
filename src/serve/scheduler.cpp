// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
#include "serve/scheduler.hpp"
#include "engine/tp_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <tuple>

#include "engine/engine.hpp"

namespace nemo {

namespace {
double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

Scheduler::Scheduler(Engine& eng, SchedOptions o) : eng_(eng), o_(o) {
    slots_.assign(size_t(eng_.options().sessions), nullptr);
    res_.assign(slots_.size(), Resident{});
    snap_len_.assign(slots_.size(), 0);
    if (!eng_.is_tp() && slots_.size() < 2) throw std::runtime_error("scheduler needs an engine with --sessions >= 2");
    if (o_.chunk_busy <= 0) o_.chunk_busy = eng_.expert_cache_coverage() < 1.0 ? eng_.options().prefill_chunk : 512;
    o_.chunk_idle = std::min(o_.chunk_idle, eng_.options().prefill_chunk);
    if (eng_.gpus() < 2) o_.pipeline = false;  // nothing to overlap on one GPU
    pc_ = std::make_unique<PrefixCache>(eng_, (!eng_.is_tp() && o_.prefix_cache) ? o_.prefix_gb : 0.0);
    use_mtp_ = o_.mtp && eng_.mtp_enabled() && eng_.expert_cache_coverage() >= o_.mtp_min_coverage;
    if (eng_.mtp_enabled())
        std::fprintf(stderr, "[sched] MTP speculative decoding for a session alone: %s (expert-cache coverage %.1f%%, needs %.0f%%)\n",
                     use_mtp_ ? "on" : "off", 100.0 * eng_.expert_cache_coverage(), 100.0 * o_.mtp_min_coverage);
}

Scheduler::~Scheduler() {
    stop();
    flush_ckpts(true);
}

uint64_t Scheduler::submit(GenRequest g) {
    auto r = std::make_unique<Req>();
    r->g = std::move(g);
    r->t_submit = now_ms();
    for (const auto& im : r->g.images) {  // identity of each image for prefix matching (caller's thread)
        uint64_t h = 1469598103934665603ull ^ (uint64_t(im.width) << 32 | uint32_t(im.height));
        const uint32_t* w = reinterpret_cast<const uint32_t*>(im.chw.data());
        for (size_t i = 0; i < im.chw.size(); ++i) h = (h ^ w[i]) * 1099511628211ull;
        r->img_hash.push_back(h);
    }
    std::lock_guard<std::mutex> lk(mu_);
    r->id = next_id_++;
    const uint64_t id = r->id;
    incoming_.push_back(std::move(r));
    cv_.notify_all();
    return id;
}

void Scheduler::cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu_);
    cancels_.push_back(id);
    cv_.notify_all();
}

void Scheduler::start() {
    if (run_.exchange(true)) return;
    th_ = std::thread([this] {
        while (run_.load()) {
            if (!step()) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait_for(lk, std::chrono::milliseconds(50), [this] { return !incoming_.empty() || !cancels_.empty() || !run_.load(); });
            }
        }
        drain();
    });
}

void Scheduler::stop() {
    if (!run_.exchange(false)) return;
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void Scheduler::run_until_idle() {
    while (step()) {
    }
}

SchedStats Scheduler::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return st_;
}

void Scheduler::pull_new() {
    std::vector<std::unique_ptr<Req>> in;
    std::vector<uint64_t> canc;
    {
        std::lock_guard<std::mutex> lk(mu_);
        in.swap(incoming_);
        canc.swap(cancels_);
    }
    for (auto& up : in) {
        Req* r = up.get();
        r->feed = r->g.prompt;
        r->key = r->g.prompt;
        {  // image token runs: [first image token, image-end token]; their keys carry the image's hash
            const auto& cfg = eng_.config();
            size_t im = 0;
            for (size_t i = 0; i < r->key.size();) {
                if (r->g.prompt[i] != cfg.image_token_id) {
                    ++i;
                    continue;
                }
                size_t j = i;
                while (j < r->key.size() && r->g.prompt[j] != cfg.image_end_token_id) ++j;
                j = std::min(r->key.size(), j + 1);
                const uint64_t h = im < r->img_hash.size() ? r->img_hash[im] : 0;
                ++im;
                for (size_t t = i; t < j; ++t) r->key[t] = -1 - int32_t(((h + t * 0x9E3779B97F4A7C15ull) >> 33) & 0x7FFFFFFF);
                r->spans.push_back({int(i), int(j)});
                i = j;
            }
        }
        if (r->g.sample.has_seed) r->rng.seed(r->g.sample.seed);
        else r->rng.seed(std::random_device{}() ^ (uint64_t(std::random_device{}()) << 32));
        if (r->feed.empty()) {
            live_.push_back(std::move(up));
            finish(*r, "error: empty prompt");
            continue;
        }
        // priority order, FIFO within a priority
        auto it = std::find_if(waiting_.begin(), waiting_.end(), [&](Req* w) { return w->g.priority < r->g.priority; });
        waiting_.insert(it, r);
        live_.push_back(std::move(up));
    }
    for (uint64_t id : canc)
        for (auto& up : live_)
            if (up->id == id) up->cancelled = true;
    // waiting or prefilling requests can be finished at once; decoding ones when their micro-batch is not in flight
    for (size_t i = 0; i < live_.size();) {
        Req* r = live_[i].get();
        if (r->cancelled && r->st != St::Decode && r->inflight == 0) {
            finish(*r, "cancelled");  // erases live_[i]
            continue;
        }
        ++i;
    }
}

bool Scheduler::evict_resident(int keep_slot) {
    int v = -1;
    for (size_t i = 0; i < res_.size(); ++i)
        if (res_[i].valid && int(i) != keep_slot && (v < 0 || res_[i].used < res_[size_t(v)].used)) v = int(i);
    if (v < 0) return false;
    res_[size_t(v)] = Resident{};
    snap_len_[size_t(v)] = 0;
    eng_.release_session(v);
    return true;
}

std::vector<int32_t> Scheduler::fed_key(const Req& r) const {
    if (r.spans.empty()) return r.fed;
    std::vector<int32_t> k(r.key.begin(), r.key.begin() + long(std::min(r.key.size(), r.fed.size())));
    if (r.fed.size() > r.key.size()) k.insert(k.end(), r.fed.begin() + long(r.key.size()), r.fed.end());
    return k;
}

// Evicts the least recently used idle state: a resident session or a prefix-cache leaf / tail.
bool Scheduler::evict_lru(int protect_node, int keep_slot) {
    const uint64_t tl = pc_->lru_item(protect_node);
    int v = -1;
    for (size_t i = 0; i < res_.size(); ++i)
        if (res_[i].valid && int(i) != keep_slot && (v < 0 || res_[i].used < res_[size_t(v)].used)) v = int(i);
    if (v < 0 && tl == UINT64_MAX) return false;
    if (v >= 0 && (tl == UINT64_MAX || res_[size_t(v)].used <= tl)) {
        res_[size_t(v)] = Resident{};
        snap_len_[size_t(v)] = 0;
        eng_.release_session(v);
        return true;
    }
    return pc_->evict_item(protect_node);
}

// Checkpoints to take while prefilling r from position `from`: the prompt end minus one token (the
// agent's next turn resumes there), the end of the shared system/tools prefix (hint), and the point where the
// prompt leaves a cached or recent prompt (the next sibling forks there).
void Scheduler::plan_ckpts(Req& r, int from, int tree_match) {
    r.ckpts.clear();
    if (!pc_->enabled()) return;
    const int len = from + int(r.feed.size());
    auto inside = [&](int p) {
        for (auto& sp : r.spans)
            if (sp.first < p && p < sp.second) return true;
        return false;
    };
    std::vector<int> c;
    // one token before the end: an identical prompt (retry, regeneration) still has a token to
    // prefill for its logits; the next turn recomputes that one token
    if (len >= 128 && len - 1 - from >= 16) c.push_back(len - 1);
    if (r.g.prefix_hint >= 256) c.push_back(r.g.prefix_hint);
    int L = tree_match;
    for (const auto& rp : recent_) {
        const size_t n = std::min(rp->size(), r.key.size());
        size_t i = 0;
        while (i < n && (*rp)[i] == r.key[i]) ++i;
        L = std::max(L, int(i));
    }
    if (std::min(L, len) >= 256) c.push_back(std::min(L, len));
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    for (int p : c)
        if (p > from && p <= len && !inside(p) && pc_->lookup(r.key, p, {}).pos != p) r.ckpts.push_back(p);
}

bool Scheduler::resume_swapped(Req& r) {
    for (;;) {
        int slot = -1;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (!slots_[i] && !res_[i].valid) {
                slot = int(i);
                break;
            }
        if (slot < 0) {
            if (!evict_resident()) return false;
            continue;
        }
        const int rows = r.swap->rows;
        const int head = std::min(r.g.max_tokens - r.generated, o_.headroom_tokens);
        int owed = 0;
        for (Req* a : slots_)
            if (a && a->st == St::Prefill) owed += std::max(0, Engine::kv_pages_for(a->target) - eng_.kv_session_pages(a->slot));
        const int need = Engine::kv_pages_for(rows + std::max(head, 1));
        if (eng_.kv_free_pages() - owed < need) {
            if (evict_lru(0, -1)) continue;
            return false;
        }
        const double t0 = now_ms();
        eng_.swap_in(slot, *r.swap);
        std::fprintf(stderr, "[sched] request %llu swapped back in: %d tokens, %.0f MB in %.1f ms\n", (unsigned long long)r.id, rows,
                     double(r.swap->bytes) / 1e6, now_ms() - t0);
        swap_used_ -= r.swap->bytes;
        delete r.swap;
        r.swap = nullptr;
        r.swapped = false;
        r.slot = slot;
        r.st = r.resume_st;
        r.admit_seq = ++admit_seq_;
        slots_[size_t(slot)] = &r;
        if (r.st == St::Decode) {
            int c[2] = {0, 0};
            for (Req* a : slots_)
                if (a && a != &r && a->st == St::Decode) ++c[a->mb];
            r.mb = (o_.pipeline && c[1] < c[0]) ? 1 : 0;
        }
        if (eng_.mtp_enabled()) eng_.spec_reset(slot);
        return true;
    }
}

void Scheduler::admit() {
    while (!waiting_.empty()) {
        Req* r = waiting_.front();
        if (r->swapped) {
            if (!resume_swapped(*r)) return;  // FIFO: wait for room
            waiting_.pop_front();
            continue;
        }
        const std::vector<int32_t>& pr = r->feed;  // prompt (or fed + pending after a preemption)
        const std::vector<int32_t>& pk = r->key;   // its prefix-cache keys
        auto inside = [&](int p) {
            for (auto& sp : r->spans)
                if (sp.first < p && p < sp.second) return true;
            return false;
        };
        // prefix reuse, best of: a resident session whose history the prompt extends (state current)
        // or whose snapshot point (end of its prompt) the prompt shares; the deepest shared-prefix
        // checkpoint in the prefix cache
        int slot = -1, reuse = 0;
        bool restore = false;
        if (o_.prefix_cache)
            for (size_t i = 0; i < res_.size(); ++i) {
                const Resident& R = res_[i];
                if (!R.valid) continue;
                size_t L = 0;
                while (L < R.fed.size() && L < pk.size() && R.fed[L] == pk[L]) ++L;
                int cand = 0;
                bool rs = false;
                if (L == R.fed.size() && pk.size() > L) cand = int(L);
                else if (R.snap > 0 && int(L) >= R.snap && int(pk.size()) > R.snap) cand = R.snap, rs = true;
                if (inside(cand)) cand = 0;
                if (cand > reuse) reuse = cand, slot = int(i), restore = rs;
            }
        flush_ckpts(false);
        const PrefixCache::Match tm = pc_->lookup(pk, int(pk.size()) - 1, r->spans);
        const bool use_tree = tm.found() && tm.pos > reuse;
        if (use_tree) reuse = tm.pos, slot = -1, restore = false;
        if (slot < 0) {
            for (size_t i = 0; i < slots_.size(); ++i)
                if (!slots_[i] && !res_[i].valid) {
                    slot = int(i);
                    break;
                }
            if (slot < 0) {
                if (!evict_resident()) return;  // all slots busy
                continue;
            }
        }
        const int total = int(pr.size());
        const int head = std::min(r->g.max_tokens - r->generated, o_.headroom_tokens);
        const int need_all = Engine::kv_pages_for(total + std::max(head, 1));
        if (total + 1 > eng_.options().ctx || need_all > eng_.kv_pages_total()) {
            waiting_.pop_front();
            finish(*r, "error: prompt does not fit the context / KV pool");
            continue;
        }
        int held = 0;  // pages the session has (resident) or adopts (fork) without allocating
        if (use_tree) held = reuse / PrefixCache::kBlock;  // (+1 copied page for a tail: inside the headroom)
        else if (reuse > 0) held = std::min(eng_.kv_session_pages(slot), Engine::kv_pages_for(reuse));
        int owed = 0;  // pages still owed to admitted prompts (allocated chunk by chunk)
        for (Req* a : slots_)
            if (a && a->st == St::Prefill)
                owed += std::max(0, Engine::kv_pages_for(a->target) - eng_.kv_session_pages(a->slot));
        if (eng_.kv_free_pages() - owed < need_all - held) {
            // free pages held by idle state first (never the prefix we are about to reuse)
            if (evict_lru(use_tree ? tm.node : 0, (!use_tree && reuse > 0) ? slot : -1)) continue;
            return;  // FIFO: wait for room
        }
        waiting_.pop_front();
        if (use_tree) {
            if (res_[size_t(slot)].valid) {
                res_[size_t(slot)] = Resident{};
                eng_.release_session(slot);
            }
            pc_->fork(slot, tm, ++clock_);
            std::lock_guard<std::mutex> lk(mu_);
            ++st_.tree_hits;
        } else if (reuse > 0) {
            res_[size_t(slot)].valid = false;
            if (restore) eng_.gdp_restore(slot);
            eng_.set_session_pos(slot, reuse);
            std::lock_guard<std::mutex> lk(mu_);
            ++st_.resident_hits;
        } else if (res_[size_t(slot)].valid) {
            res_[size_t(slot)] = Resident{};
            eng_.release_session(slot);
        }
        if (reuse == 0 || use_tree) snap_len_[size_t(slot)] = 0;
        r->slot = slot;
        r->st = St::Prefill;
        r->admit_seq = ++admit_seq_;
        r->fed.assign(pr.begin(), pr.begin() + reuse);
        r->feed.erase(r->feed.begin(), r->feed.begin() + reuse);
        r->cached = reuse;
        r->target = int(r->feed.size());
        slots_[size_t(slot)] = r;
        plan_ckpts(*r, reuse, tm.match_len);
        if (pc_->enabled()) {
            recent_.push_front(std::make_shared<const std::vector<int32_t>>(r->key));
            if (recent_.size() > 32) recent_.pop_back();
        }
    }
}

// Copies the session's GDP state (after all its queued work, i.e. at position `pos`) into a
// checkpoint buffer; the KV pages of [0, pos) are held until the copy has landed and is inserted.
void Scheduler::queue_ckpt(int slot, const std::vector<int32_t>& key, int pos) {
    float* b = pc_->take_buffer();
    if (!b) return;
    hold_ckpt(slot, key, pos, b, eng_.gdp_save(slot, b));
}

void Scheduler::hold_ckpt(int slot, const std::vector<int32_t>& key, int pos, float* b, std::vector<sycl::event> ev) {
    PendingCkpt c;
    c.buf = b;
    c.pos = pos;
    c.key.assign(key.begin(), key.begin() + std::min<long>(long(key.size()), pos));
    const int np = Engine::kv_pages_for(pos);
    for (int d = 0; d < eng_.kv_devices(); ++d) {
        std::vector<int32_t> ids = eng_.kv_page_ids(slot, d);
        if (int(ids.size()) < np) {  // nothing written there yet: cannot happen for fed rows
            for (size_t e = 0; e < c.pages.size(); ++e)
                for (int32_t pg : c.pages[e]) eng_.kv_release(int(e), pg);
            for (auto& x : ev) x.wait();  // the buffer may still be written
            pc_->give_back(b);
            return;
        }
        ids.resize(size_t(np));
        for (int32_t pg : ids) eng_.kv_retain(d, pg);
        c.pages.push_back(std::move(ids));
    }
    c.ev = std::move(ev);
    pend_.push_back(std::move(c));
    std::lock_guard<std::mutex> lk(mu_);
    ++st_.ckpts_taken;
}

void Scheduler::flush_ckpts(bool wait) {
    while (!pend_.empty()) {
        PendingCkpt& c = pend_.front();
        bool done = true;
        for (auto& e : c.ev) {
            if (wait) e.wait();
            else done = done && e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
        }
        if (!done) return;
        pc_->insert(c.key, c.pos, c.pages, c.buf, ++clock_);
        for (size_t d = 0; d < c.pages.size(); ++d)
            for (int32_t pg : c.pages[d]) eng_.kv_release(int(d), pg);
        pend_.pop_front();
    }
}

// A prompt with images goes through Engine::prefill (image rows), with nothing in flight.
bool Scheduler::prefill_images(Req& r) {
    drain();
    eng_.select_session(r.slot);
    int32_t tok = 0;
    std::vector<float> logits;
    const int start = r.cached, len = r.cached + int(r.feed.size());
    std::vector<int> cuts;
    for (int c : r.ckpts)
        if (c > start && c < len) cuts.push_back(c);
    cuts.push_back(len);
    try {
        size_t img = 0;  // images in reused part are already in the KV/GDP state
        while (img < r.spans.size() && r.spans[img].first < start) ++img;
        int pos = start;
        for (int cut : cuts) {
            while (img < r.spans.size() && r.spans[img].first < cut) eng_.encode_image(r.g.images.at(img++));
            const std::vector<int32_t> seg(r.feed.begin() + (pos - start), r.feed.begin() + (cut - start));
            tok = eng_.prefill(seg, cut == len && r.g.sample.temperature > 0.f ? &logits : nullptr);
            pos = cut;
            if (cut < len || std::find(r.ckpts.begin(), r.ckpts.end(), cut) != r.ckpts.end()) queue_ckpt(r.slot, r.key, cut);
        }
        r.ckpts.clear();
    } catch (const std::exception& e) {
        finish(r, std::string("error: ") + e.what());
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.prefill_chunks;
        st_.prefill_tokens += int64_t(r.feed.size());
    }
    r.fed.insert(r.fed.end(), r.feed.begin(), r.feed.end());
    r.feed.clear();
    r.g.images.clear();
    if (!logits.empty()) {  // sample from the full logits (candidates as the GPU would select them)
        const float T = r.g.sample.temperature;
        const float m = *std::max_element(logits.begin(), logits.end());
        const float thr = m + T * std::log(std::max(r.g.sample.min_p, 1e-4f));
        std::vector<std::pair<int32_t, float>> c;
        for (size_t i = 0; i < logits.size(); ++i)
            if (logits[i] >= thr) c.push_back({int32_t(i), logits[i]});
        tok = pick_from(r, c, tok);
    }
    first_token(r, tok);
    return true;
}

bool Scheduler::step() {
    if (eng_.is_tp()) return step_tp();
    pull_new();
    admit();
    for (Req* r : slots_)
        if (r && r->st == St::Prefill && !r->g.images.empty() && !r->cancelled) return prefill_images(*r);
    bool any = inflight_[0] || inflight_[1];
    for (Req* r : slots_) any = any || r != nullptr;
    if (any && use_mtp_ && spec_candidate()) {
        if (inflight_[0] || inflight_[1]) {
            drain();
            return true;
        }
        if (eng_.dynamic_cache() && ++cache_steps_ >= eng_.cache_window()) {
            eng_.cache_update();
            cache_steps_ = 0;
        }
        spec_step(*spec_candidate());
        return true;
    }
    if (any) {
        if (eng_.dynamic_cache() && ++cache_steps_ >= eng_.cache_window() * (o_.pipeline ? 2 : 1) && (o_.pipeline || !inflight_[1])) {
            drain();  // the expert cache swaps slots: nothing may be in flight
            eng_.cache_update();
            cache_steps_ = 0;
        }
        if (o_.pipeline) {
            const int k = next_mb_;
            next_mb_ ^= 1;
            if (inflight_[k]) {
                wait_mb(k);
                pull_new();  // requests that arrived during the wait join this step
                admit();
            }
            if (!(spec2_ok() && submit_spec(k))) submit_mb(k);
        } else {
            // 1 GPU: a PCIe-bound prompt runs as a piecewise prefill on micro-batch 1, one piece
            // per decode step, so decoding sessions don't stall for the whole prefill step.
            if (!inflight_[1] && want_bg()) {
                bg_submit_ = true;
                submit_mb(1);
                bg_submit_ = false;
            }
            submit_mb(0);
            if (inflight_[1] && eng_.mb_pieces_left(1) > 0) eng_.mb_continue(1);
            if (inflight_[0]) wait_mb(0);
            if (inflight_[1] && (eng_.mb_pieces_left(1) == 0 || !inflight_[0])) {
                if (!inflight_[0] && eng_.mb_pieces_left(1) > 0) eng_.mb_continue(1);  // nothing decodes: just go on
                if (eng_.mb_pieces_left(1) == 0 && (eng_.mb_event(1).get_info<sycl::info::event::command_execution_status>() ==
                                                        sycl::info::event_command_status::complete || !any_decoding()))
                    wait_mb(1);
            }
        }
        return true;
    }
    if (!waiting_.empty()) {  // nothing admitted and nothing running: cannot make progress
        Req* r = waiting_.front();
        waiting_.pop_front();
        finish(*r, "error: no KV room");
        return true;
    }
    std::lock_guard<std::mutex> lk(mu_);
    return !incoming_.empty() || !cancels_.empty();
}

// MTP speculative decoding while exactly one session decodes and nothing waits (an agent alone):
// draft + verify in one round; a draft is kept when the token decode would pick (greedy, or
// sampled with the request's stream) equals it. With other sessions the batched step is faster.
Scheduler::Req* Scheduler::spec_candidate() {
    if (!waiting_.empty()) return nullptr;
    Req* c = nullptr;
    for (Req* r : slots_) {
        if (!r) continue;
        if (c || r->st != St::Decode || r->cancelled || r->pending < 0 || r->inflight > 0) return nullptr;
        c = r;
    }
    if (c && eng_.session_pos(c->slot) + 8 > eng_.options().ctx) return nullptr;
    return c;
}

void Scheduler::spec_step(Req& r) {
    const SampleParams& sp = r.g.sample;
    RowSampling x;
    if (sp.temperature > 0.f) {
        x.temperature = sp.temperature;
        x.pfloor = std::max(sp.min_p, 1e-4f);
    }
    const Engine::SpecProposal P = eng_.spec_propose(r.slot, r.pending, &x);
    const int D = int(P.drafts.size());
    int acc = 0;
    int32_t fin = 0;
    if (sp.temperature <= 0.f) {
        while (acc < D && P.drafts[size_t(acc)] == P.vfy[size_t(acc)]) ++acc;
        fin = P.vfy[size_t(acc)];
    } else {
        // Speculative sampling with a greedy (one-hot) draft: draw the token exactly as plain decode
        // would (one draw per emitted token) and keep the draft when they agree. P(keep d) = q(d),
        // and a rejected row emits a draw from q conditioned on != d: the usual acceptance rule, and
        // the same tokens as without MTP for the same seed.
        for (;; ++acc) {
            const int32_t* idx = nullptr;
            const float* val = nullptr;
            const int n = eng_.spec_candidates(acc, idx, val);
            std::vector<std::pair<int32_t, float>> c(static_cast<size_t>(std::max(n, 0)));
            for (int i = 0; i < n; ++i) c[size_t(i)] = {idx[i], val[i]};
            const int32_t t = pick_from(r, c, P.vfy[size_t(acc)]);
            if (acc == D || t != P.drafts[size_t(acc)]) {
                fin = t;
                break;
            }
        }
    }
    eng_.spec_commit(acc);
    emit_spec(r, P.drafts, acc, fin);
}

// the trunk took tn and the first acc drafts; emit drafts[0..acc) and fin in order
void Scheduler::emit_spec(Req& r, const std::vector<int32_t>& drafts, int acc, int32_t fin) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.decode_rounds;
        st_.decode_tokens += acc + 1;
        ++st_.spec_rounds;
        st_.spec_drafted += int64_t(drafts.size());
        st_.spec_accepted += acc;
    }
    const double t = now_ms();
    for (int i = 0; i <= acc; ++i) {
        const int32_t tok = i < acc ? drafts[size_t(i)] : fin;
        r.fed.push_back(r.pending);
        const bool stop = std::find(r.g.stop_tokens.begin(), r.g.stop_tokens.end(), tok) != r.g.stop_tokens.end();
        if (!stop) {
            ++r.generated;
            r.pending = tok;
            r.t_last = t;
            if (r.g.on_token) r.g.on_token(tok);
        }
        if (stop || r.generated >= r.g.max_tokens) {
            // drafts after this one were fed too: the session's state (and its resident key) holds them
            for (int j = i; j < acc; ++j) r.fed.push_back(drafts[size_t(j)]);
            finish(r, stop ? "stop" : "length");
            return;
        }
    }
}

// Two sessions alone (e.g. an agent and one subagent): each micro-batch carries one session's MTP
// round, so the rounds pipeline across the GPUs like batched decode.
bool Scheduler::want_bg() const {
    if (o_.pipeline || eng_.expert_cache_coverage() >= 1.0 || std::getenv("NEMO_NO_BGPF")) return false;
    bool dec = false, longp = false;
    const int fast = eng_.cpu_prefill_rows();
    for (Req* r : slots_) {
        if (!r) continue;
        dec = dec || (r->st == St::Decode && !r->cancelled);
        longp = longp || (r->st == St::Prefill && int(r->feed.size()) > fast && r->g.images.empty() && r->slot >= 0 && !r->cancelled);
    }
    return dec && longp;
}

bool Scheduler::spec2_ok() const {
    if (!use_mtp_ || !o_.pipeline || !waiting_.empty() || !std::getenv("NEMO_SPEC2")) return false;  // opt-in: the draft host-waits behind the other micro-batch (slower, 93 vs 119 tok/s)
    int n = 0;
    for (Req* r : slots_) {
        if (!r) continue;
        if (r->st != St::Decode || r->cancelled || r->pending < 0 || r->inflight > 0) return false;
        if (eng_.session_pos(r->slot) + 8 > eng_.options().ctx) return false;
        ++n;
    }
    return n == 2;
}

bool Scheduler::submit_spec(int k) {
    Req* mine = nullptr;
    Req* other = nullptr;
    for (Req* r : slots_)
        if (r) (r->mb == k ? (mine ? other : mine) : other) = r;
    if (!mine) {  // both in the other micro-batch: take one unless it is in flight
        if (inflight_[k ^ 1] || !other) return false;
        mine = other;
        mine->mb = k;
    } else if (other && other->mb == k) {
        if (inflight_[k ^ 1]) other = nullptr;  // (it stays; this one goes alone)
        else other->mb = k ^ 1;
    }
    Req& r = *mine;
    RowSampling x;
    if (r.g.sample.temperature > 0.f) {
        x.temperature = r.g.sample.temperature;
        x.pfloor = std::max(r.g.sample.min_p, 1e-4f);
    }
    mbdrafts_[k] = eng_.spec_draft(r.slot, r.pending);
    eng_.mb_submit_spec(k, r.slot, r.pending, mbdrafts_[k], r.g.sample.temperature > 0.f ? &x : nullptr);
    inflight_[k] = true;
    mbreq_[k] = {mine};
    mbpf_[k].clear();
    mbchunk_[k].clear();
    return true;
}

void Scheduler::wait_spec(int k) {
    const std::vector<int32_t> out = eng_.mb_wait(k);
    inflight_[k] = false;
    std::vector<Req*> mem;
    mem.swap(mbreq_[k]);
    flush_ckpts(false);
    Req& r = *mem.at(0);
    const std::vector<int32_t>& drafts = mbdrafts_[k];
    const int D = int(drafts.size());
    int acc = 0;
    int32_t fin = 0;
    for (;; ++acc) {  // the token decode would pick (greedy or the request's sampling stream); keep the draft if equal
        const int32_t t = pick(r, k, acc, out[size_t(acc)]);
        if (acc == D || t != drafts[size_t(acc)]) {
            fin = t;
            break;
        }
    }
    eng_.spec_commit_mb(k, acc);
    emit_spec(r, drafts, acc, fin);
}

void Scheduler::first_token(Req& r, int32_t t) {
    r.st = St::Decode;
    if (eng_.mtp_enabled()) eng_.spec_reset(r.slot);
    if (o_.prefix_cache) {  // GDP state at the end of the prompt: later turns may resume here
        eng_.gdp_snapshot(r.slot);
        snap_len_[size_t(r.slot)] = int(r.fed.size());
    }
    int c[2] = {0, 0};
    for (Req* a : slots_)
        if (a && a != &r && a->st == St::Decode) ++c[a->mb];
    r.mb = (o_.pipeline && c[1] < c[0]) ? 1 : 0;
    if (!r.t_first) r.t_first = now_ms();
    if (std::find(r.g.stop_tokens.begin(), r.g.stop_tokens.end(), t) != r.g.stop_tokens.end()) {
        finish(r, "stop");
        return;
    }
    r.t_last = now_ms();
    ++r.generated;
    r.pending = t;
    if (r.g.on_token) r.g.on_token(t);
    if (r.generated >= r.g.max_tokens) finish(r, "length");
}

void Scheduler::submit_mb(int k) {
    std::vector<Req*> mem;
    if (o_.pipeline) {  // keep the two halves balanced: move members of k (not in flight) to the other one
        for (;;) {
            int c[2] = {0, 0};
            Req* newest = nullptr;
            for (Req* r : slots_)
                if (r && r->st == St::Decode) {
                    ++c[r->mb];
                    if (r->mb == k && (!newest || r->admit_seq > newest->admit_seq)) newest = r;
                }
            if (c[k] <= c[k ^ 1] + 1 || !newest) break;
            newest->mb = k ^ 1;
        }
    }
    const int avoid = inflight_[k ^ 1] ? (k ^ 1) : -1;
    int dneed = 0;
    for (;;) {
        mem.clear();
        for (Req* r : slots_)
            if (r && r->st == St::Decode && r->mb == k) mem.push_back(r);
        bool removed = false;
        for (Req* r : mem) {
            if (r->cancelled) finish(*r, "cancelled"), removed = true;
            else if (int(r->fed.size()) + 1 > eng_.options().ctx) finish(*r, "length"), removed = true;
        }
        if (removed) continue;
        dneed = 0;
        for (Req* r : mem) dneed += std::max(0, Engine::kv_pages_for(int(r->fed.size()) + 1) - eng_.kv_session_pages(r->slot));
        if (dneed <= eng_.kv_free_pages()) break;
        if (!make_room(dneed, nullptr, avoid)) {  // only in-flight sessions left to free: give up on the newest member
            Req* newest = *std::max_element(mem.begin(), mem.end(), [](Req* a, Req* b) { return a->admit_seq < b->admit_seq; });
            finish(*newest, "error: out of KV pages");
        }
    }
    // prefill parts (vLLM-style chunked prefill): a token budget per micro-batch, filled by the
    // oldest admitted prompt first (at least a quarter of the budget, so a long document keeps
    // moving), then prompts that complete within what is left (short subagent turns start decoding
    // at once), then by priority / admission order; a part ends at the prompt's next checkpoint.
    const int room = eng_.options().prefill_chunk - int(mem.size());
    int budget = std::min(room, mem.empty() ? o_.chunk_idle : o_.chunk_busy);
    std::vector<Req*> cand;
    for (Req* r : slots_)
        if (r && r->st == St::Prefill && !r->feed.empty() && !r->cancelled && r->g.images.empty() && r->slot >= 0 &&
            !(!o_.pipeline && inflight_[k ^ 1] && std::find(mbpf_[k ^ 1].begin(), mbpf_[k ^ 1].end(), r) != mbpf_[k ^ 1].end()))
            cand.push_back(r);
    std::vector<Req*> order;
    // Fast lane: below 100% expert coverage a micro-batch with more than cpu_prefill_rows() prefill
    // rows streams every uncached expert over PCIe (~0.25 s per step on a B70); short prompts then
    // get a step of their own that stays on the per-token + CPU-miss path, while the long prompts
    // continue in the other steps.
    const int fast = eng_.expert_cache_coverage() < 1.0 ? eng_.cpu_prefill_rows() : 0;
    bool lane = false;
    if (bg_submit_) {  // the oldest long prompt alone, in pieces
        Req* o = nullptr;
        for (Req* r : cand)
            if (int(r->feed.size()) > fast && (!o || r->admit_seq < o->admit_seq)) o = r;
        cand.clear();
        if (o) cand.push_back(o);
        budget = std::min(room, o_.chunk_idle);
    } else if (fast > 0 && cand.size() > 1) {  // fast lane
        std::vector<Req*> shorts;
        for (Req* r : cand)
            if (int(r->feed.size()) <= fast) shorts.push_back(r);
        int srows = 0;
        for (Req* r : shorts) srows += int(r->feed.size());
        if (!shorts.empty() && (shorts.size() < cand.size() || (!mem.empty() && srows > fast))) {  // (several short ones: still <= fast rows)
            std::sort(shorts.begin(), shorts.end(), [](Req* x, Req* y) {
                return std::make_tuple(x->g.priority, -int64_t(x->admit_seq)) > std::make_tuple(y->g.priority, -int64_t(y->admit_seq));
            });
            int rows = 0;
            for (Req* r : shorts)
                if (rows + int(r->feed.size()) <= fast) order.push_back(r), rows += int(r->feed.size());
            budget = std::min(budget, fast);
            cand.clear();
            lane = true;
        }
    }
    // PCIe share: a prefill step that streams uncached experts stalls every decoding session for its
    // whole duration (~0.25 s on a B70), so while sessions decode such steps take at most pcie_share
    // of wall time; decode-only steps run in between.
    if (!lane && !bg_submit_ && fast > 0 && !mem.empty() && !cand.empty() && o_.pcie_share < 1.0) {
        int rows = 0;
        for (Req* r : cand) rows += int(r->feed.size());
        if (std::min(rows, budget) > fast && (now_ms() < slow_ok_ms_ || inflight_[k ^ 1] && mbslow_[k ^ 1])) cand.clear();
    }
    if (!cand.empty()) {
        Req* oldest = *std::min_element(cand.begin(), cand.end(), [](Req* x, Req* y) { return x->admit_seq < y->admit_seq; });
        std::vector<Req*> rest;
        for (Req* r : cand)
            if (r != oldest) rest.push_back(r);
        const int left = budget - std::min(int(oldest->feed.size()), std::max(budget / 4, 1));
        auto key = [&](const Req* r) { return std::make_tuple(int(r->feed.size()) <= left, r->g.priority, -int64_t(r->admit_seq)); };
        std::sort(rest.begin(), rest.end(), [&](Req* x, Req* y) { return key(x) > key(y); });
        order.push_back(oldest);
        order.insert(order.end(), rest.begin(), rest.end());
    }
    std::vector<Req*> parts;
    std::vector<int> pn, pat;
    int pneed_tot = 0;
    for (size_t i = 0; i < order.size() && budget > 0 && int(parts.size()) < std::max(1, o_.max_prefills); ++i) {
        Req* pf = order[i];
        // the oldest prompt takes a quarter of the budget first; the rest is filled afterwards
        int n = std::min<int>(int(pf->feed.size()), !lane && i == 0 && order.size() > 1 ? std::max(budget / 4, 1) : budget);
        const int done = pf->target - int(pf->feed.size());  // fed + in flight
        const int at = pf->cached + done;                    // position of the part's first token
        while (!pf->ckpts.empty() && pf->ckpts.front() <= at) pf->ckpts.erase(pf->ckpts.begin());
        if (n <= 0) continue;
        const int need = std::max(0, Engine::kv_pages_for(done + n) - eng_.kv_session_pages(pf->slot));
        if (dneed + pneed_tot + need > eng_.kv_free_pages() && !make_room(dneed + pneed_tot + need, pf, avoid)) continue;
        if (pf->slot < 0) continue;  // (make_room never preempts pf itself)
        parts.push_back(pf);
        pn.push_back(n);
        pat.push_back(at);
        pneed_tot += need;
        budget -= n;
    }
    if (parts.size() > 1 && budget > 0) {  // leftover budget: extend the oldest prompt's part
        Req* pf = parts[0];
        const int at = pat[0];
        const int n = std::min<int>(int(pf->feed.size()), pn[0] + budget);
        (void)at;
        const int done = pf->target - int(pf->feed.size());
        const int need = std::max(0, Engine::kv_pages_for(done + n) - eng_.kv_session_pages(pf->slot)) -
                         std::max(0, Engine::kv_pages_for(done + pn[0]) - eng_.kv_session_pages(pf->slot));
        if (n > pn[0] && dneed + pneed_tot + need <= eng_.kv_free_pages()) pneed_tot += need, pn[0] = n;
    }
    // (preemption inside make_room may have removed decode members or earlier parts)
    for (size_t i = 0; i < parts.size();)
        if (parts[i]->slot < 0 || parts[i]->st != St::Prefill) {
            parts.erase(parts.begin() + long(i));
            pn.erase(pn.begin() + long(i));
            pat.erase(pat.begin() + long(i));
        } else {
            ++i;
        }
    // (preemption inside make_room may have removed decode members: rebuild the list)
    for (size_t i = 0; i < mem.size();)
        if (mem[i]->slot < 0 || mem[i]->st != St::Decode) mem.erase(mem.begin() + long(i));
        else ++i;
    if (mem.empty() && parts.empty()) return;
    std::vector<int> sess;
    std::vector<int32_t> toks;
    for (Req* r : mem) {
        sess.push_back(r->slot);
        toks.push_back(r->pending);
    }
    mbchunk_[k].assign(parts.size(), {});
    std::vector<Engine::PrefillPart> pfp;
    for (size_t i = 0; i < parts.size(); ++i) {
        Req* pf = parts[i];
        mbchunk_[k][i].assign(pf->feed.begin(), pf->feed.begin() + pn[i]);
        pf->feed.erase(pf->feed.begin(), pf->feed.begin() + pn[i]);
        ++pf->inflight;
    }
    std::vector<std::vector<std::pair<int, float*>>> saves(parts.size());
    for (size_t i = 0; i < parts.size(); ++i) {
        Engine::PrefillPart pp{parts[i]->slot, &mbchunk_[k][i], {}};
        // checkpoints inside this part: copied out of the forward (no chunk split, no extra step)
        while (!parts[i]->ckpts.empty() && parts[i]->ckpts.front() <= pat[i] + pn[i]) {
            const int c = parts[i]->ckpts.front();
            parts[i]->ckpts.erase(parts[i]->ckpts.begin());
            if (c <= pat[i]) continue;
            if (float* b = pc_->take_buffer()) pp.saves.push_back({c - pat[i], b});
        }
        saves[i] = pp.saves;
        pfp.push_back(pp);
    }
    std::vector<RowSampling> samp;
    bool any_samp = false;
    auto rs = [&](const Req* r, bool needed) {
        RowSampling x;
        if (needed && r->g.sample.temperature > 0.f) {
            x.temperature = r->g.sample.temperature;
            x.pfloor = std::max(r->g.sample.min_p, 1e-4f);
            any_samp = true;
        }
        samp.push_back(x);
    };
    for (Req* r : mem) rs(r, true);
    for (Req* pf : parts) rs(pf, pf->feed.empty());  // the token after the prompt's last chunk
    static const bool trace = std::getenv("NEMO_SCHED_TRACE") != nullptr;
    const double tsub = now_ms();
    if (bg_submit_) eng_.set_mb_pieces(std::max(2, eng_.moe_layers_on(0) / 2));  // ~2 MoE layers per piece
    eng_.mb_submit(k, sess, toks, pfp, any_samp ? &samp : nullptr);
    if (trace) {
        static double t0 = tsub;
        std::fprintf(stderr, "[sched] %8.1f submit mb%d decode %zu parts", tsub - t0, k, mem.size());
        for (size_t i = 0; i < parts.size(); ++i) std::fprintf(stderr, " s%d:%d%s", parts[i]->slot, pn[i], parts[i]->feed.empty() ? "*" : "");
        std::fprintf(stderr, " (enqueue %.1f ms)\n", now_ms() - tsub);
    }
    for (size_t i = 0; i < parts.size(); ++i)
        for (const auto& [r, b] : saves[i]) hold_ckpt(parts[i]->slot, parts[i]->key, pat[i] + r, b, {eng_.mb_event(k)});
    inflight_[k] = true;
    mbreq_[k] = mem;
    mbpf_[k] = parts;
    {
        int rows = 0;
        for (int n : pn) rows += n;
        mbslow_[k] = eng_.expert_cache_coverage() < 1.0 && rows > eng_.cpu_prefill_rows();
        slow_t0_[k] = tsub;
    }
}

void Scheduler::wait_mb(int k) {
    if (eng_.mb_is_spec(k)) {
        wait_spec(k);
        return;
    }
    const double tw = now_ms();
    const std::vector<int32_t> out = eng_.mb_wait(k);
    if (std::getenv("NEMO_SCHED_TRACE")) std::fprintf(stderr, "[sched] wait mb%d %.1f ms\n", k, now_ms() - tw);
    if (mbslow_[k]) {  // next PCIe-bound step only after decode had (1 - share) / share of this one's time
        mbslow_[k] = false;
        const double t = now_ms(), dur = t - slow_t0_[k], sh = std::clamp(o_.pcie_share, 0.05, 1.0);
        slow_ok_ms_ = t + dur * (1.0 - sh) / sh;
    }
    inflight_[k] = false;
    std::vector<Req*> mem;
    mem.swap(mbreq_[k]);
    std::vector<Req*> pfs;
    pfs.swap(mbpf_[k]);
    flush_ckpts(false);
    {
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.decode_rounds;
        st_.decode_tokens += int64_t(mem.size());
        st_.prefill_chunks += int64_t(pfs.size());
        for (auto& c : mbchunk_[k]) st_.prefill_tokens += int64_t(c.size());
    }
    const double t = now_ms();
    for (size_t i = 0; i < mem.size(); ++i) {
        Req& r = *mem[i];
        r.fed.push_back(r.pending);
        const int32_t tok = pick(r, k, int(i), out[i]);
        if (std::find(r.g.stop_tokens.begin(), r.g.stop_tokens.end(), tok) != r.g.stop_tokens.end()) {
            finish(r, "stop");
            continue;
        }
        ++r.generated;
        r.pending = tok;
        r.t_last = t;
        if (r.g.on_token) r.g.on_token(tok);
        if (r.generated >= r.g.max_tokens) finish(r, "length");
    }
    for (size_t i = 0; i < pfs.size(); ++i) {
        Req* pf = pfs[i];
        pf->fed.insert(pf->fed.end(), mbchunk_[k][i].begin(), mbchunk_[k][i].end());
        --pf->inflight;
        if (pf->cancelled && pf->inflight == 0) finish(*pf, "cancelled");
        else if (pf->feed.empty() && pf->inflight == 0) first_token(*pf, pick(*pf, k, int(mem.size() + i), out[mem.size() + i]));
    }
}

int32_t Scheduler::pick(Req& r, int mb, int row, int32_t greedy) {
    if (r.g.sample.temperature <= 0.f) return greedy;
    const int32_t* idx = nullptr;
    const float* val = nullptr;
    const int n = eng_.mb_candidates(mb, row, idx, val);
    if (n <= 0) return greedy;
    std::vector<std::pair<int32_t, float>> c(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) c[size_t(i)] = {idx[i], val[i]};
    return pick_from(r, c, greedy);
}

int32_t Scheduler::pick_from(Req& r, std::vector<std::pair<int32_t, float>>& c, int32_t greedy) { return draw_token(r.g.sample, r.rng, c, greedy); }
int32_t Scheduler::couple_from(Req& r, std::vector<std::pair<int32_t, float>>& c, int32_t greedy, int32_t draft, const std::vector<std::pair<int32_t, float>>& rd) {
    return draw_coupled(r.g.sample, r.rng, c, greedy, draft, rd);
}

void Scheduler::drain() {
    const int k = next_mb_;  // the older of the two in-flight micro-batches
    if (inflight_[k]) wait_mb(k);
    if (inflight_[k ^ 1]) wait_mb(k ^ 1);
    flush_ckpts(true);
}

// Frees pages until `pages` are free: victims are the lowest-priority, most recently admitted
// sessions, never `keep` and never members of the in-flight micro-batch `avoid_mb`.
bool Scheduler::make_room(int pages, const Req* keep, int avoid_mb) {
    while (eng_.kv_free_pages() < pages && evict_lru(0, -1)) {
    }
    while (eng_.kv_free_pages() < pages) {
        Req* v = nullptr;
        for (Req* r : slots_) {
            if (!r || r == keep || r->inflight > 0 || eng_.kv_session_pages(r->slot) == 0 || r->g.images_end > 0) continue;
            if (avoid_mb >= 0 && r->st == St::Decode && r->mb == avoid_mb) continue;
            if (!v || r->g.priority < v->g.priority || (r->g.priority == v->g.priority && r->admit_seq > v->admit_seq)) v = r;
        }
        if (!v) return false;
        preempt(*v);
    }
    return true;
}

void Scheduler::preempt(Req& r) {
    const int rows = eng_.session_pos(r.slot);
    if (o_.swap_gb > 0 && rows >= o_.swap_min_tokens && int(r.fed.size()) == rows &&
        double(swap_used_ + eng_.swap_bytes(rows)) <= o_.swap_gb * 1e9) {
        // long context: swap the exact state out instead of recomputing it later
        try {
            r.swap = new Engine::SwapImage(eng_.swap_out(r.slot));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[sched] %s: recomputing instead\n", e.what());
            o_.swap_gb = 0;  // don't retry: host memory is short
            r.swap = nullptr;
        }
    }
    if (r.swap) {
        std::fprintf(stderr, "[sched] request %llu swapped out to host memory: %d tokens, %.0f MB\n", (unsigned long long)r.id, rows,
                     double(r.swap->bytes) / 1e6);
        swap_used_ += r.swap->bytes;
        r.swapped = true;
        r.resume_st = r.st;
        slots_[size_t(r.slot)] = nullptr;
        snap_len_[size_t(r.slot)] = 0;
        r.st = St::Waiting;
        r.slot = r.mb = -1;
        ++r.preempt;
        waiting_.push_front(&r);  // resumes first
        std::lock_guard<std::mutex> lk(mu_);
        ++st_.preemptions;
        ++st_.swaps;
        return;
    }
    eng_.release_session(r.slot);
    slots_[size_t(r.slot)] = nullptr;
    std::vector<int32_t> f = r.fed;
    if (r.st == St::Decode) f.push_back(r.pending);
    else f.insert(f.end(), r.feed.begin(), r.feed.end());
    r.feed.swap(f);
    r.key = r.feed;  // (sessions with images are never preempted)
    r.ckpts.clear();
    r.fed.clear();
    r.pending = -1;
    r.st = St::Waiting;
    r.slot = r.mb = -1;
    ++r.preempt;
    waiting_.push_front(&r);  // resumes first
    std::lock_guard<std::mutex> lk(mu_);
    ++st_.preemptions;
}

void Scheduler::finish(Req& r, const std::string& why) {
    // checkpoint at the end of the response: the next turn resumes after it when the client sends
    // the assistant message back as generated (no reasoning stripped)
    if (r.slot >= 0 && pc_->enabled() && (why == "stop" || why == "length") && r.inflight == 0 && r.generated >= 16)
        queue_ckpt(r.slot, fed_key(r), int(r.fed.size()));
    if (r.slot >= 0) {
        if (o_.prefix_cache && (why == "stop" || why == "length") && r.inflight == 0 && !r.fed.empty()) {
            Resident& R = res_[size_t(r.slot)];
            R.valid = true;
            R.fed = fed_key(r);  // the last generated token was not fed
            R.snap = snap_len_[size_t(r.slot)];
            R.used = ++clock_;
        } else {
            eng_.release_session(r.slot);
            snap_len_[size_t(r.slot)] = 0;
        }
        slots_[size_t(r.slot)] = nullptr;
    }
    auto wit = std::find(waiting_.begin(), waiting_.end(), &r);
    if (wit != waiting_.end()) waiting_.erase(wit);
    if (r.swap) {  // cancelled while swapped out
        swap_used_ -= r.swap->bytes;
        eng_.swap_free(*r.swap);
        delete r.swap;
        r.swap = nullptr;
    }
    GenResult res;
    res.finish = why;
    res.prompt_tokens = int(r.g.prompt.size());
    res.completion_tokens = r.generated;
    res.ttft_ms = r.t_first ? r.t_first - r.t_submit : 0;
    res.decode_ms = r.t_first ? r.t_last - r.t_first : 0;
    res.preemptions = r.preempt;
    res.cached_tokens = r.cached;
    if (r.g.on_done) r.g.on_done(res);
    for (size_t i = 0; i < live_.size(); ++i)
        if (live_[i].get() == &r) {
            live_.erase(live_.begin() + long(i));
            break;
        }
    std::lock_guard<std::mutex> lk(mu_);
    int act = 0;
    for (Req* a : slots_) act += a != nullptr;
    st_.active = act;
    st_.waiting = int(waiting_.size());
    st_.kv_free_pages = eng_.kv_free_pages();
    st_.kv_pages = eng_.kv_pages_total();
    if (why == "stop" || why == "length") {
        ++st_.requests;
        st_.prompt_tokens += res.prompt_tokens;
        st_.cached_tokens += res.cached_tokens;
    }
    const auto ps = pc_->stats();
    st_.tree_nodes = ps.nodes;
    st_.tree_ckpts = ps.ckpts;
    st_.tree_max_ckpts = ps.max_ckpts;
}


bool Scheduler::step_tp() {
    pull_new();
    if (waiting_.empty()) return false;
    if (!o_.voice_url.empty() && !voice_) voice_ = std::make_unique<VoiceWatch>(o_.voice_url, 25);
    if (voice_) voice_->active(true);
    voice_held_ms_ = 0;
    int cached = 0;
    double step_ms = 10.0;
    Req* rp = waiting_.front();
    waiting_.erase(waiting_.begin());
    Req& r = *rp;
    r.inflight = 1;  // being worked on: pull_new() must not finish (and free) it on a cancel, this function does
    auto is_cancelled = [&]() {
        pull_new();
        return r.cancelled;
    };
    // While the voice speaks: let through voice_share of the time, one step at a time. False if the request was cancelled meanwhile.
    auto hold = [&](bool all) {
        if (!voice_ || !voice_->busy()) return !is_cancelled();
        const double t0 = now_ms(), cap = !all && o_.voice_share > 0 ? step_ms * (1.0 / o_.voice_share - 1.0) : o_.voice_max_s * 1e3;
        bool alive = true;
        while (voice_->busy() && now_ms() - t0 < cap && (alive = !is_cancelled())) std::this_thread::sleep_for(std::chrono::microseconds(500));
        voice_held_ms_ += now_ms() - t0;
        return alive;
    };
    auto finish_tp = [&](const std::string& why) {
        const double t = now_ms();
        GenResult res;
        res.finish = why;
        res.prompt_tokens = int(r.g.prompt.size());
        res.completion_tokens = r.generated;
        res.cached_tokens = r.cached_first >= 0 ? r.cached_first : cached;
        res.ttft_ms = r.t_first > 0 ? (r.t_first - r.t_submit) : (t - r.t_submit);
        res.decode_ms = (r.t_first > 0 && r.t_last > r.t_first) ? (r.t_last - r.t_first) : 0.0;
        if (voice_) {
            voice_->active(false);
            if (voice_held_ms_ > 0) std::fprintf(stderr, "[voice] held back %.1f s for speech\n", voice_held_ms_ * 1e-3);
        }
        if (r.g.on_done) r.g.on_done(res);
        for (size_t i = 0; i < live_.size(); ++i) if (live_[i].get() == &r) { live_.erase(live_.begin() + long(i)); break; }
    };
    if (r.cancelled) { finish_tp("cancelled"); return true; }
    if (r.g.prompt.empty() || int(r.g.prompt.size()) >= eng_.options().ctx) {
        finish_tp("error: prompt empty or exceeds context");
        return true;
    }
    try {
        const bool again = !r.said.empty();  // was set aside: goes on after what it has already given out
        std::vector<int32_t> text = r.g.prompt;
        text.insert(text.end(), r.said.begin(), r.said.end());
        cached = std::getenv("M5_NO_REUSE") ? (eng_.reset(), 0) : eng_.tp_begin(text, r.g.prefix_hint);
        if (r.cached_first < 0) r.cached_first = cached;
        eng_.tp_between([&] { return hold(true); });
        eng_.tp_ban(r.g.ban_token);
        const bool sampled = r.g.sample.temperature > 0.f && !std::getenv("NEMO_TP_SPEC_ALWAYS");
        std::vector<float> logits;
        // Every token picked here is one that is given out, in order, so the guard can follow along.
        using Cand = std::vector<std::pair<int32_t, float>>;
        auto choose = [&](Cand& c, int32_t greedy, int32_t draft, const Cand* rd) {
            auto draw = [&] { return rd ? couple_from(r, c, greedy, draft, *rd) : pick_from(r, c, greedy); };
            ToolGuard* gd = r.g.guard.get();
            int32_t t = r.g.think ? r.g.think->forced() : -1;
            if (t >= 0) {
                std::fprintf(stderr, "[think] ended a long stretch of thinking\n");
            } else {
                if (gd && gd->active()) {
                    auto all = c;
                    if (gd->filter(c)) {
                        const auto rng = r.rng;
                        const int32_t free_choice = pick_from(r, all, greedy);
                        r.rng = rng;
                        if (!gd->allows(free_choice)) std::fprintf(stderr, "[guard] kept a tool call well formed\n");
                    }
                }
                t = draw();
            }
            if (gd) gd->push(t);
            if (r.g.think) r.g.think->push(t);
            return t;
        };
        auto guarded = [&](Cand& c, int32_t greedy) { return choose(c, greedy, -1, nullptr); };
        int32_t cur = eng_.prefill(std::vector<int32_t>(text.begin() + cached, text.end()), sampled ? &logits : nullptr);
        eng_.tp_between({});
        if (cur < 0) { finish_tp("cancelled"); return true; }
        if (sampled && !logits.empty()) {
            const float T = r.g.sample.temperature;
            const float mx = *std::max_element(logits.begin(), logits.end());
            const float thr = mx + T * std::log(std::max(r.g.sample.min_p, 1e-4f));
            std::vector<std::pair<int32_t, float>> c;
            for (size_t i = 0; i < logits.size(); ++i)
                if (logits[i] >= thr) c.push_back({int32_t(i), logits[i]});
            cur = guarded(c, cur);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!again) ++st_.requests, st_.prompt_tokens += int64_t(r.g.prompt.size());
            st_.prefill_tokens += int64_t(text.size()) - cached;
        }
        auto emit_one = [&](int32_t tok) -> bool {
            const bool stop = std::find(r.g.stop_tokens.begin(), r.g.stop_tokens.end(), tok) != r.g.stop_tokens.end();
            const double t = now_ms();
            if (!stop) {
                if (r.t_first == 0) r.t_first = t;
                r.t_last = t;
                ++r.generated;
                r.said.push_back(tok);
                if (r.g.on_token) r.g.on_token(tok);
            }
            if (stop) { finish_tp("stop"); return true; }
            if (r.generated >= r.g.max_tokens) { finish_tp("length"); return true; }
            return false;
        };
        if (emit_one(cur)) { eng_.tp_end(0); return true; }

        const bool use_spec = use_mtp_ && (!sampled || eng_.can_sample_spec());
        const TpPick pick{r.g.sample.temperature, r.g.sample.min_p, guarded, [&](Cand& c, int32_t greedy, int32_t draft, const Cand& rd) { return choose(c, greedy, draft, &rd); },
                          [&] { return std::uniform_real_distribution<double>(0.0, 1.0)(r.rng); }, r.g.tune[0], r.g.tune[1], r.g.tune[2], r.g.tune[3]};
        while (hold(false)) {
            if (eng_.pos() + 16 >= eng_.options().ctx) { finish_tp("length"); return true; }
            // A request of higher priority is waiting (a step of the work itself, while this is a session title, say): let it go first. This one keeps
            // its place, its random numbers and its text, and is not set aside more than 20 times or once it is 20 s old.
            if (sampled && !waiting_.empty() && waiting_.front()->g.priority > r.g.priority && r.yields < 20 && now_ms() - r.t_submit < 20e3) {
                ++r.yields;
                r.inflight = 0;
                eng_.tp_end(0);
                waiting_.insert(std::find_if(waiting_.begin(), waiting_.end(), [&](Req* w) { return w->g.priority <= r.g.priority; }), &r);
                return true;
            }
            const double t_step = now_ms();
            if (use_spec) {
                const auto sp0 = eng_.spec_stats();
                const auto toks = sampled ? eng_.spec_round_sampled(cur, pick) : eng_.spec_round(cur);
                const auto sp1 = eng_.spec_stats();
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    st_.decode_rounds += 1;
                    st_.decode_tokens += int64_t(toks.size());
                    st_.spec_rounds += (sp1.rounds - sp0.rounds);
                    st_.spec_drafted += (sp1.drafted - sp0.drafted);
                    st_.spec_accepted += (sp1.accepted - sp0.accepted);
                }
                step_ms = now_ms() - t_step;
                for (size_t i = 0; i < toks.size(); ++i)
                    if (emit_one(toks[i])) {
                        eng_.tp_end(std::max(0, int(toks.size()) - 2 - int(i)));
                        return true;
                    }
                cur = toks.back();
            } else {
                cur = eng_.step(cur, sampled ? &logits : nullptr);
                if (sampled && !logits.empty()) {
                    const float T = r.g.sample.temperature;
                    const float mx = *std::max_element(logits.begin(), logits.end());
                    const float thr = mx + T * std::log(std::max(r.g.sample.min_p, 1e-4f));
                    std::vector<std::pair<int32_t, float>> c;
                    for (size_t i = 0; i < logits.size(); ++i)
                        if (logits[i] >= thr) c.push_back({int32_t(i), logits[i]});
                    cur = pick_from(r, c, cur);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    st_.decode_rounds += 1;
                    st_.decode_tokens += 1;
                }
                step_ms = now_ms() - t_step;
                if (emit_one(cur)) { eng_.tp_end(0); return true; }
            }
        }
        finish_tp("cancelled");
        eng_.tp_end(0);
    } catch (const std::exception& e) {
        eng_.tp_between({});
        eng_.reset();
        finish_tp(std::string("error: ") + e.what());
    }
    return true;
}

}  // namespace nemo
