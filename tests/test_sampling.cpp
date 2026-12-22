// Drawing a word must follow the exact probabilities, for the plain draw and for the draw coupled to a random draft.
// Each case is a chi-square test over many draws; its p-value says how often pure chance would look at least this far off.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>
#include "serve/sampling.hpp"
using namespace nemo;

// The probabilities a request asks for, worked out on their own rather than with the engine's token_weights.
static std::map<int, double> exact(const SampleParams& sp, const Candidates& c) {
    std::vector<std::pair<double, int>> p;
    double top = 0, z = 0;
    for (auto& [t, logit] : c) p.push_back({std::exp(double(logit) / sp.temperature), -t}), top = std::max(top, p.back().first);
    std::sort(p.rbegin(), p.rend());
    while (!p.empty() && p.back().first < double(sp.min_p) * top) p.pop_back();
    if (sp.top_k > 0 && int(p.size()) > sp.top_k) p.resize(size_t(sp.top_k));
    for (auto& x : p) z += x.first;
    if (sp.top_p < 1.f) {
        double cum = 0; size_t keep = 0;
        while (keep < p.size() && cum < double(sp.top_p)) cum += p[keep++].first / z;
        p.resize(keep); z = 0;
        for (auto& x : p) z += x.first;
    }
    std::map<int, double> out;
    for (auto& x : p) out[-x.second] = x.first / z;
    return out;
}

// Upper tail of the chi-square distribution with a whole number of degrees of freedom.
static double tail(double x, int df) {
    double q = df % 2 ? std::erfc(std::sqrt(x / 2)) : std::exp(-x / 2), term = df % 2 ? std::sqrt(2 * x / M_PI) * std::exp(-x / 2) : std::exp(-x / 2) * x / 2;
    for (int k = df % 2 ? 3 : 4; k <= df; k += 2) q += term, term *= x / k;
    return q;
}

struct Tally {
    int cases = 0, below = 0; double least = 1;
    // false: a word was drawn that has no probability
    bool add(const std::map<int, double>& want, const std::map<int, long>& got, long n) {
        for (auto& [t, k] : got) if (!want.count(t)) return std::printf("word %d has probability 0 but was drawn\n", t), false;
        double x2 = 0, e_rest = 0, g_rest = 0; int bins = 0;
        auto bin = [&](double e, double g) { x2 += (g - e) * (g - e) / e; ++bins; };
        for (auto& [t, w] : want) {
            const double e = w * n, g = got.count(t) ? double(got.at(t)) : 0;
            if (e < 25) e_rest += e, g_rest += g; else bin(e, g);  // rare words are tested together
        }
        if (e_rest >= 5) bin(e_rest, g_rest);
        if (bins < 2) return true;
        const double p = tail(x2, bins - 1);
        ++cases; below += p < 0.01; least = std::min(least, p);
        return true;
    }
    bool report(const char* name, long n) const {
        std::printf("%s: %d cases of %ld draws, %d with p < 0.01 (chance: %.1f), smallest p %.4f (chance: about %.4f)\n", name, cases, n, below, cases * 0.01, least, 1.0 / cases);
        return least > 1e-4 / cases && below < cases * 0.01 + 5 * std::sqrt(cases * 0.01);
    }
};

int main() {
    std::mt19937_64 g(7); std::uniform_real_distribution<double> U(0, 1);
    const long N = 40000; Tally plain, coupled;
    for (int k = 0; k < 1000; ++k) {
        SampleParams sp; sp.temperature = k % 3 == 0 ? 0.6f : 1.f; sp.min_p = k % 5 == 0 ? 0.05f : 0.005f; sp.top_p = k % 7 == 0 ? 0.9f : 1.f; sp.top_k = k % 11 == 0 ? 3 : 0;
        const int n = 1 + int(U(g) * 9); Candidates c, q;
        for (int i = 0; i < n; ++i) c.push_back({i, float(-6.0 * U(g) * U(g))});
        // what the drafts are drawn from: near the target, with words missing and words the target lacks
        for (int i = 0; i < n + 2; ++i) if (U(g) < 0.8) q.push_back({i, 0.f});
        if (q.empty()) q.push_back({0, 0.f});
        double z = 0;
        for (auto& x : q) {
            const bool near = x.first < n && U(g) < 0.8;
            x.second = float(near ? std::exp(double(c[size_t(x.first)].second)) * (0.6 + 0.8 * U(g)) : U(g) * 0.3); z += x.second;
        }
        for (auto& x : q) x.second = float(x.second / z);
        const auto want = exact(sp, c); std::map<int, long> got_plain, got_coupled;
        for (long t = 0; t < N; ++t) {
            Candidates cc = c; ++got_plain[draw_token(sp, g, cc, 0)];
            double u = U(g); size_t a = 0;
            while (a + 1 < q.size() && u >= q[a].second) u -= q[a++].second;
            cc = c; ++got_coupled[draw_coupled(sp, g, cc, 0, q[a].first, q)];
        }
        if (!plain.add(want, got_plain, N) || !coupled.add(want, got_coupled, N)) return std::printf("in case %d\n", k), 1;
    }
    const bool a = plain.report("plain draw", N), b = coupled.report("coupled to a draft", N);
    return !(a && b);
}
