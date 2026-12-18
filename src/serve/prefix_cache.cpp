#include "serve/prefix_cache.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "engine/engine.hpp"

namespace nemo {

PrefixCache::PrefixCache(Engine& eng, double gb) : eng_(eng) {
    ndev_ = eng_.kv_devices();
    floats_ = eng_.gdp_state_floats();
    if (gb > 0 && floats_ > 0 && ndev_ > 0) max_ckpts_ = int(gb * 1e9 / double(floats_ * 4));
    nodes_.resize(1);
    nodes_[0].live = true;  // root: position 0, no pages
}

PrefixCache::~PrefixCache() {
    for (size_t n = 0; n < nodes_.size(); ++n) {
        if (!nodes_[n].live) continue;
        for (auto& t : nodes_[n].tails)
            for (int d = 0; d < ndev_; ++d) eng_.kv_release(d, t.pages[size_t(d)]);
        if (n > 0)
            for (int d = 0; d < ndev_; ++d) eng_.kv_release(d, nodes_[n].pages[size_t(d)]);
    }
    for (float* b : all_bufs_) eng_.free_pinned(b);
}

uint64_t PrefixCache::hash_block(const int32_t* k) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < kBlock; ++i) {
        h ^= uint32_t(k[i]);
        h *= 1099511628211ull;
        h ^= h >> 29;
    }
    return h;
}

int PrefixCache::child(int n, const int32_t* k) const {
    const auto& kids = nodes_[size_t(n)].kids;
    auto it = kids.find(hash_block(k));
    if (it == kids.end()) return -1;
    const Node& c = nodes_[size_t(it->second)];
    return std::memcmp(c.key.data(), k, kBlock * sizeof(int32_t)) == 0 ? it->second : -1;
}

PrefixCache::Match PrefixCache::lookup(const std::vector<int32_t>& key, int limit, const std::vector<std::pair<int, int>>& spans) const {
    Match m;
    if (!enabled()) return m;
    auto inside = [&](int p) {
        for (auto& s : spans)
            if (s.first < p && p < s.second) return true;
        return false;
    };
    int n = 0;
    for (;;) {
        const Node& N = nodes_[size_t(n)];
        if (n > 0) m.match_len = N.pos;
        if (n > 0 && N.ckpt && N.pos <= limit && N.pos > m.pos && !inside(N.pos)) m.node = n, m.tail = -1, m.pos = N.pos;
        for (size_t t = 0; t < N.tails.size(); ++t) {
            const Tail& T = N.tails[t];
            const int p = N.pos + int(T.key.size());
            if (p > limit || p <= m.pos || p > int(key.size()) || inside(p)) continue;
            if (std::memcmp(T.key.data(), key.data() + N.pos, T.key.size() * sizeof(int32_t)) == 0) m.node = n, m.tail = int(t), m.pos = p;
        }
        if (size_t(N.pos) + kBlock > key.size()) break;
        const int c = child(n, key.data() + N.pos);
        if (c < 0) break;
        n = c;
    }
    return m;
}

void PrefixCache::fork(int slot, const Match& m, uint64_t now) {
    std::vector<int> path;
    for (int n = m.node; n > 0; n = nodes_[size_t(n)].parent) path.push_back(n);
    std::reverse(path.begin(), path.end());
    std::vector<std::vector<int32_t>> pages(static_cast<size_t>(ndev_));
    for (int n : path) {
        nodes_[size_t(n)].used = now;
        for (int d = 0; d < ndev_; ++d) pages[size_t(d)].push_back(nodes_[size_t(n)].pages[size_t(d)]);
    }
    Node& N = nodes_[size_t(m.node)];
    if (m.tail >= 0) {
        Tail& T = N.tails.at(size_t(m.tail));
        T.used = now;
        eng_.kv_fork(slot, pages, m.pos, &T.pages);
        eng_.gdp_load(slot, T.ckpt);
    } else {
        if (!N.ckpt) throw std::runtime_error("prefix cache: fork from a node without checkpoint");
        eng_.kv_fork(slot, pages, m.pos);
        eng_.gdp_load(slot, N.ckpt);
    }
}

float* PrefixCache::take_buffer() {
    if (!enabled()) return nullptr;
    if (free_bufs_.empty() && nbuf_ < max_ckpts_) {
        if (float* b = eng_.alloc_pinned_floats(floats_)) {
            all_bufs_.push_back(b);
            free_bufs_.push_back(b);
            ++nbuf_;
        }
    }
    if (free_bufs_.empty()) {  // evict the LRU checkpoint (node or tail)
        int vn = -1, vt = -1;
        uint64_t vu = UINT64_MAX;
        for (size_t n = 1; n < nodes_.size(); ++n) {
            const Node& N = nodes_[n];
            if (!N.live) continue;
            if (N.ckpt && N.used < vu) vn = int(n), vt = -1, vu = N.used;
            for (size_t t = 0; t < N.tails.size(); ++t)
                if (N.tails[t].used < vu) vn = int(n), vt = int(t), vu = N.tails[t].used;
        }
        for (size_t t = 0; t < nodes_[0].tails.size(); ++t)
            if (nodes_[0].tails[t].used < vu) vn = 0, vt = int(t), vu = nodes_[0].tails[t].used;
        if (vn < 0) return nullptr;
        if (vt >= 0) {
            remove_tail(vn, size_t(vt));
        } else {
            free_bufs_.push_back(nodes_[size_t(vn)].ckpt);
            nodes_[size_t(vn)].ckpt = nullptr;
            --nckpt_;
        }
        prune_up(vn, -1);
    }
    float* b = free_bufs_.back();
    free_bufs_.pop_back();
    return b;
}

void PrefixCache::give_back(float* buf) {
    if (buf) free_bufs_.push_back(buf);
}

void PrefixCache::insert(const std::vector<int32_t>& key, int pos, const std::vector<std::vector<int32_t>>& pages, float* buf,
                         uint64_t now) {
    if (!buf) return;
    const int nfull = pos / kBlock, rem = pos % kBlock;
    bool bad = pos <= 0 || pos > int(key.size()) || int(pages.size()) != ndev_;
    for (const auto& p : pages) bad = bad || int(p.size()) < nfull + (rem ? 1 : 0);
    if (bad) {
        give_back(buf);
        return;
    }
    int n = 0;
    for (int b = 0; b < nfull; ++b) {
        const int32_t* k = key.data() + size_t(b) * kBlock;
        int c = child(n, k);
        if (c < 0) {
            const uint64_t h = hash_block(k);
            if (nodes_[size_t(n)].kids.count(h)) {  // hash collision with a different block: stop here
                prune_up(n, -1);
                give_back(buf);
                return;
            }
            if (!free_nodes_.empty()) {
                c = free_nodes_.back();
                free_nodes_.pop_back();
            } else {
                c = int(nodes_.size());
                nodes_.emplace_back();
            }
            Node& C = nodes_[size_t(c)];
            C = Node{};
            C.live = true;
            C.parent = n;
            C.pos = (b + 1) * kBlock;
            C.key.assign(k, k + kBlock);
            for (int d = 0; d < ndev_; ++d) {
                C.pages.push_back(pages[size_t(d)][size_t(b)]);
                eng_.kv_retain(d, C.pages.back());
            }
            nodes_[size_t(n)].kids[h] = c;
            ++nodes_[size_t(n)].nkids;
        }
        n = c;
        nodes_[size_t(n)].used = now;
    }
    Node& N = nodes_[size_t(n)];
    if (rem == 0) {
        if (N.ckpt) give_back(buf);
        else N.ckpt = buf, ++nckpt_;
        return;
    }
    const int32_t* k = key.data() + size_t(nfull) * kBlock;
    for (auto& t : N.tails)
        if (int(t.key.size()) == rem && std::memcmp(t.key.data(), k, size_t(rem) * sizeof(int32_t)) == 0) {
            t.used = now;
            give_back(buf);
            return;
        }
    Tail T;
    T.key.assign(k, k + rem);
    for (int d = 0; d < ndev_; ++d) {
        T.pages.push_back(pages[size_t(d)][size_t(nfull)]);
        eng_.kv_retain(d, T.pages.back());
    }
    T.ckpt = buf;
    T.used = now;
    N.tails.push_back(std::move(T));
    ++nckpt_;
}

void PrefixCache::remove_tail(int n, size_t t) {
    Tail& T = nodes_[size_t(n)].tails[t];
    for (int d = 0; d < ndev_; ++d) eng_.kv_release(d, T.pages[size_t(d)]);
    free_bufs_.push_back(T.ckpt);
    --nckpt_;
    nodes_[size_t(n)].tails.erase(nodes_[size_t(n)].tails.begin() + long(t));
}

void PrefixCache::remove_node(int n) {
    Node& N = nodes_[size_t(n)];
    while (!N.tails.empty()) remove_tail(n, N.tails.size() - 1);
    if (N.ckpt) {
        free_bufs_.push_back(N.ckpt);
        N.ckpt = nullptr;
        --nckpt_;
    }
    for (int d = 0; d < ndev_; ++d) eng_.kv_release(d, N.pages[size_t(d)]);
    Node& P = nodes_[size_t(N.parent)];
    P.kids.erase(hash_block(N.key.data()));
    --P.nkids;
    N = Node{};
    free_nodes_.push_back(n);
}

void PrefixCache::prune_up(int n, int protect) {
    while (useless(n) && n != protect) {
        const int p = nodes_[size_t(n)].parent;
        remove_node(n);
        n = p;
    }
}

uint64_t PrefixCache::lru_item(int protect) const {
    uint64_t u = UINT64_MAX;
    for (size_t n = 0; n < nodes_.size(); ++n) {
        const Node& N = nodes_[n];
        if (!N.live || int(n) == protect) continue;
        for (auto& t : N.tails) u = std::min(u, t.used);
        if (n > 0 && N.nkids == 0 && N.tails.empty()) u = std::min(u, N.used);
    }
    return u;
}

bool PrefixCache::evict_item(int protect) {
    int vn = -1, vt = -1;
    uint64_t vu = UINT64_MAX;
    for (size_t n = 0; n < nodes_.size(); ++n) {
        const Node& N = nodes_[n];
        if (!N.live || int(n) == protect) continue;
        for (size_t t = 0; t < N.tails.size(); ++t)
            if (N.tails[t].used < vu) vn = int(n), vt = int(t), vu = N.tails[t].used;
        if (n > 0 && N.nkids == 0 && N.tails.empty() && N.used < vu) vn = int(n), vt = -1, vu = N.used;
    }
    if (vn < 0) return false;
    if (vt >= 0) {
        remove_tail(vn, size_t(vt));
        prune_up(vn, protect);
    } else {
        const int p = nodes_[size_t(vn)].parent;
        remove_node(vn);
        prune_up(p, protect);
    }
    return true;
}

PrefixCache::Stats PrefixCache::stats() const {
    Stats s;
    s.max_ckpts = max_ckpts_;
    s.ckpts = nckpt_;
    for (size_t n = 1; n < nodes_.size(); ++n)
        if (nodes_[n].live) ++s.nodes;
    return s;
}

}  // namespace nemo
