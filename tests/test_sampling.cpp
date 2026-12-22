// The coupled draw against plain sampling: same distribution whatever the drafts are drawn from (chi-square over many random cases).
#include <cstdio>
#include <map>
#include "serve/sampling.hpp"
using namespace nemo;
int main() {
    std::mt19937_64 g(7); std::uniform_real_distribution<double> U(0, 1); double worst = 0, keep_r = 0, keep_g = 0; int cases = 0, over = 0; const int N = 40000;
    for (int k = 0; k < 400; ++k) {
        SampleParams sp; sp.temperature = k % 3 == 0 ? 0.6f : 1.f; sp.min_p = 0.005f; sp.top_p = k % 7 == 0 ? 0.9f : 1.f; sp.top_k = k % 11 == 0 ? 3 : 0;
        const int n = 1 + int(U(g) * 9); Candidates c, q;
        for (int i = 0; i < n; ++i) c.push_back({i, float(-6.0 * U(g) * U(g))});
        for (int i = 0; i < n + 2; ++i) if (U(g) < 0.8) q.push_back({i, 0.f});  // support differs from the target's
        if (q.empty()) q.push_back({0, 0.f});
        double z = 0; for (auto& x : q) { const double b = x.first < n && U(g) < 0.8 ? std::exp(double(c[size_t(x.first)].second)) * (0.6 + 0.8 * U(g)) : U(g) * 0.3; x.second = float(b); z += b; }
        for (auto& x : q) x.second = float(x.second / z);
        double zp = 0; Candidates cc = c; const auto p = token_weights(sp, cc, zp); std::map<int, double> want, got; for (auto& x : p) want[x.second] = x.first / zp;
        long kept = 0;
        for (int t = 0; t < N; ++t) { double u = U(g); size_t a = 0; while (a + 1 < q.size() && u >= q[a].second) u -= q[a++].second; cc = c; const int d = q[a].first, r = draw_coupled(sp, g, cc, 0, d, q); got[r] += 1; kept += r == d; }
        double x2 = 0; int df = -1; for (auto& [t, w] : want) { const double e = w * N; if (e < 5) continue; x2 += (got[t] - e) * (got[t] - e) / e; ++df; }
        for (auto& [t, w] : got) if (!want.count(t)) { std::printf("case %d: token %d has probability 0 but was drawn\n", k, t); return 1; }
        if (df > 0) { const double s = (x2 - df) / std::sqrt(2.0 * df); worst = std::max(worst, s); over += s > 3; ++cases; }
        keep_r += double(kept) / N; keep_g += want.count(std::max_element(q.begin(), q.end(), [](auto& a, auto& b) { return a.second < b.second; })->first) ? want[std::max_element(q.begin(), q.end(), [](auto& a, auto& b) { return a.second < b.second; })->first] : 0;
    }
    std::printf("%d cases of %d draws: worst deviation %.1f sigma, %d beyond 3; drafts kept %.3f drawn at random, %.3f always the best one\n", cases, N, worst, over, keep_r / 400, keep_g / 400);
    return over > cases / 50;
}
