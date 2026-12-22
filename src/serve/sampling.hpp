// Drawing the next token from the candidates of one row of the output head.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace nemo {

// Sampling over the candidates the engine returns (p >= max(min_p, 1e-4) x p_max, at most 2048
// tokens): temperature 0 = greedy.
struct SampleParams {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    bool has_seed = false;
    uint64_t seed = 0;
};

using Candidates = std::vector<std::pair<int32_t, float>>;

// (weight, token), the likeliest first, after min_p, top_k and top_p; z: the sum of the weights
inline std::vector<std::pair<double, int32_t>> token_weights(const SampleParams& sp, Candidates& c, double& z) {
    std::sort(c.begin(), c.end());  // by token id: the GPU's order is not deterministic
    float m = -INFINITY;
    for (auto& x : c) m = std::max(m, x.second);
    std::vector<std::pair<double, int32_t>> p;
    for (auto& x : c) {
        const double q = std::exp(double(x.second - m) / sp.temperature);
        if (q >= double(sp.min_p)) p.push_back({q, x.first});
    }
    std::stable_sort(p.begin(), p.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (sp.top_k > 0 && int(p.size()) > sp.top_k) p.resize(size_t(sp.top_k));
    z = 0;
    for (auto& x : p) z += x.first;
    if (sp.top_p < 1.f) {
        double cum = 0;
        size_t keep = 0;
        while (keep < p.size()) {
            cum += p[keep].first / z;
            ++keep;
            if (cum >= double(sp.top_p)) break;
        }
        p.resize(keep);
        z = 0;
        for (auto& x : p) z += x.first;
    }
    return p;
}

template <class Rng> int32_t draw_token(const SampleParams& sp, Rng& rng, Candidates& c, int32_t greedy) {
    if (c.empty()) return greedy;
    double z = 0;
    const auto p = token_weights(sp, c, z);
    const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * z;
    double acc = 0;
    for (auto& x : p) {
        acc += x.first;
        if (u < acc) return x.second;
    }
    return p.empty() ? greedy : p.back().second;
}

// One draw from the same distribution p, coupled to a draft that was itself drawn from rd (tokens and their probabilities, any distribution): the
// draft stays with probability min(1, p/rd), else the draw is from the part of p above rd. Either way the result is distributed exactly as p.
template <class Rng> int32_t draw_coupled(const SampleParams& sp, Rng& rng, Candidates& c, int32_t greedy, int32_t draft, const Candidates& rd) {
    if (c.empty()) return greedy;
    double z = 0;
    auto p = token_weights(sp, c, z);
    auto of = [&](int32_t t) {
        for (const auto& x : rd) if (x.first == t) return double(x.second);
        return 0.0;
    };
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double pd = 0;
    for (const auto& x : p) if (x.second == draft) pd = x.first / z;
    if (U(rng) * of(draft) < pd) return draft;
    double left = 0;
    for (auto& x : p) left += x.first = std::max(0.0, x.first / z - of(x.second));
    if (left <= 0) return p.front().second;  // p == rd up to rounding
    double u = U(rng) * left;
    for (const auto& x : p) if ((u -= x.first) < 0) return x.second;
    for (auto it = p.rbegin(); it != p.rend(); ++it) if (it->first > 0) return it->second;
    return p.front().second;
}

}  // namespace nemo
