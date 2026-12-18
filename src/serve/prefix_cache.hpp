// Shared prefix cache for multi-session serving (docs/design.md, "Prefix cache").
//
// A tree over 64-token blocks (one KV page each). A node holds the KV pages of its block on every
// KV GPU (one pool reference each) and, optionally, a GDP checkpoint: the recurrent state of all
// GDP layers after the node's last token (28 MB, pinned host memory). The model is hybrid, so a
// prefix is reusable only up to a checkpoint. Checkpoints at positions inside a block are "tails" of
// the node before them: the partial tokens, a reference to the page that holds their rows and the
// checkpoint. A new session forks from the deepest checkpoint on its prompt's path: it adopts the
// full pages (shared, never written again), gets a private copy of a tail's partial page, loads
// the GDP state and prefills the rest.
//
// Keys are token ids, except image tokens, which carry a hash of the image (different images with
// the same grid must not match). Every leaf has a checkpoint or tails; eviction is LRU over leaves
// and tails (KV pressure) or over checkpoints (checkpoint pool full).
#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nemo {

class Engine;

class PrefixCache {
public:
    static constexpr int kBlock = 64;
    PrefixCache(Engine& eng, double gb);
    ~PrefixCache();
    bool enabled() const { return max_ckpts_ > 0; }

    struct Match {
        int node = 0;       // node of the deepest usable checkpoint (0 and tail < 0: none)
        int tail = -1;      // >= 0: the checkpoint is this tail of `node`
        int pos = 0;        // checkpoint position (tokens)
        int match_len = 0;  // tokens matched in whole blocks (may extend past the checkpoint)
        bool found() const { return pos > 0; }
    };
    // Deepest checkpoint on key's path with pos <= limit and pos not strictly inside a span.
    Match lookup(const std::vector<int32_t>& key, int limit, const std::vector<std::pair<int, int>>& spans) const;
    void fork(int slot, const Match& m, uint64_t now);  // empty session -> shared pages + GDP state

    float* take_buffer();  // checkpoint buffer (evicts the LRU checkpoint when full); nullptr if disabled
    void give_back(float* buf);
    // GDP state at pos was saved into buf; pages[d] holds the page ids of blocks [0, ceil(pos / 64))
    // on KV GPU d (the caller keeps its own references). buf is owned by the cache afterwards.
    void insert(const std::vector<int32_t>& key, int pos, const std::vector<std::vector<int32_t>>& pages, float* buf, uint64_t now);

    uint64_t lru_item(int protect) const;  // last use of the LRU evictable leaf or tail, UINT64_MAX if none
    bool evict_item(int protect);          // drops it (and ancestors left without purpose)

    struct Stats {
        int nodes = 0, ckpts = 0, max_ckpts = 0;
    };
    Stats stats() const;

private:
    struct Tail {
        std::vector<int32_t> key;    // < kBlock tokens after the node
        std::vector<int32_t> pages;  // per KV GPU: page holding these rows (other rows: don't care)
        float* ckpt = nullptr;
        uint64_t used = 0;
    };
    struct Node {
        int parent = -1, pos = 0, nkids = 0;
        std::vector<int32_t> key;    // kBlock tokens
        std::vector<int32_t> pages;  // per KV GPU
        float* ckpt = nullptr;
        uint64_t used = 0;
        std::unordered_map<uint64_t, int> kids;  // block hash -> node
        std::vector<Tail> tails;
        bool live = false;
    };
    static uint64_t hash_block(const int32_t* k);
    int child(int n, const int32_t* k) const;
    bool useless(int n) const { return n > 0 && nodes_[size_t(n)].nkids == 0 && nodes_[size_t(n)].tails.empty() && !nodes_[size_t(n)].ckpt; }
    void prune_up(int n, int protect);
    void remove_node(int n);
    void remove_tail(int n, size_t t);

    Engine& eng_;
    int ndev_ = 0;
    size_t floats_ = 0;
    int max_ckpts_ = 0, nbuf_ = 0, nckpt_ = 0;
    std::vector<Node> nodes_;
    std::vector<int> free_nodes_;
    std::vector<float*> free_bufs_, all_bufs_;
};

}  // namespace nemo
