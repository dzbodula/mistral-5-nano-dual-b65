#include <cstdlib>
// Benchmark + quality harness for the TP2 engine (one load, many prompts).
//   m5_bench --model DIR [engine flags] [--jobs FILE] [--out DIR] [--score FILE] [--ref-write F | --ref-read F] [--score-m 4]
// jobs:  "name cap id id id ..." per line (names starting with "warm" are not counted in the pooled rate)
// score: "name id id id ..." per line, teacher-forced through the same M-row path the verifier uses.
#include <sycl/sycl.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <random>
#include <vector>
#include "engine/engine.hpp"
#include "engine/tp_engine.hpp"

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    setenv("SYCL_UR_L0_RESTRICT_USM_RESIDENCY_TO_P2P", "1", 0);  // before the driver loads: weights stay on their own card (see share_with_peer)
    std::string model, jobs, out, score, ref_write, ref_read;
    int score_m = 4, samp_n = 0;
    bool score_wide = false, both = false;
    std::string wide_check, reuse_check, turns_check, pause_check;
    float samp_t = 1.f;
    nemo::EngineOptions opt;
    opt.tp = true;
    opt.mtp = std::getenv("M5_OLD") ? 3 : 5;  // the most drafts per round; the fast path stops earlier when the drafter is unsure
    opt.lookup = 0;
    opt.tp_w8_router = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--jobs") jobs = next();
        else if (a == "--out") out = next();
        else if (a == "--score") score = next();
        else if (a == "--score-m") score_m = std::stoi(next());
        else if (a == "--wide-check") wide_check = next();
        else if (a == "--reuse-check") reuse_check = next();
        else if (a == "--turns-check") turns_check = next();
        else if (a == "--pause-check") pause_check = next();
        else if (a == "--both") both = true;
        else if (a == "--score-wide") score_wide = true, score_m = 512;
        else if (a == "--ref-write") ref_write = next();
        else if (a == "--ref-read") ref_read = next();
        else if (a == "--samptest") samp_n = std::stoi(next());
        else if (a == "--temp") samp_t = std::stof(next());
        else if (a == "--ctx") opt.ctx = std::stoi(next());
        else if (a == "--mtp") opt.mtp = std::stoi(next());
        else if (a == "--lookup") opt.lookup = std::stoi(next());
        else if (a == "--draft-vocab") opt.draft_vocab = std::stoi(next());
        else if (a == "--bf16") { opt.w8 = false; opt.tp_w8_router = false; }
        else if (a == "--tp-w4-ffn") opt.tp_w4_ffn = true;
        else if (a == "--tp-w4-lm") opt.tp_w4_lm = true;
        else if (a == "--tp-w4-dense") opt.tp_w4_dense = true;
        else if (a == "--bf16-router") opt.tp_w8_router = false;
        else if (a == "--tree") opt.tp_tree = std::stoi(next());
        else if (a == "--no-graph") opt.graphs = false;
        else if (a == "--profile") { opt.profile = true; opt.graphs = false; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    try {
        std::vector<sycl::device> gpus;
        for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu))
            if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) gpus.push_back(d);
        if (gpus.size() < 2) throw std::runtime_error("needs two Level Zero GPUs");
        gpus.resize(2);
        sycl::context ctx(gpus);
        std::vector<std::unique_ptr<sycl::queue>> qs;
        std::vector<sycl::queue*> qp;
        for (auto& d : gpus) {
            if (opt.profile) qs.push_back(std::make_unique<sycl::queue>(ctx, d, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}));
            else qs.push_back(std::make_unique<sycl::queue>(ctx, d, sycl::property::queue::in_order{}));
            qp.push_back(qs.back().get());
        }
        nemo::TpEngine eng(qp, model, opt);
        std::printf("ready coverage %.3f\n", eng.coverage());
        std::fflush(stdout);

        if (!reuse_check.empty()) {  // two turns: the second prompt read fresh against continued from the first turn
            std::ifstream f(reuse_check);
            std::string line;
            while (std::getline(f, line)) {
                std::istringstream is(line); std::string name; is >> name; std::vector<int32_t> ids; for (int32_t t; is >> t;) ids.push_back(t);
                const size_t cut = ids.size() * 3 / 5;
                const std::vector<int32_t> p1(ids.begin(), ids.begin() + long(cut));
                for (int kind = 0; kind < 3; ++kind) {  // 0: the answer stays in the history; 1: it is left out; 2: the history changes in the middle
                    eng.begin(ids.size() > 40 ? std::vector<int32_t>(ids.rbegin(), ids.rend()) : ids);  // something unrelated first
                    eng.begin(p1);
                    std::vector<int32_t> gen{eng.prefill(p1)}, last;
                    while (gen.size() < 40) { last = eng.spec_round(gen.back()); gen.insert(gen.end(), last.begin(), last.end()); }
                    gen.resize(gen.size() - last.size() + 1);  // the answer ends with the first token of the last round
                    eng.end(std::max(0, int(last.size()) - 2));
                    std::vector<int32_t> p2 = p1;
                    if (kind == 0) p2.insert(p2.end(), gen.begin(), gen.end());
                    if (kind == 2) p2[cut / 2] = p2[cut / 2] == 1000 ? 1001 : 1000;
                    p2.insert(p2.end(), ids.begin() + long(cut), ids.end());
                    std::vector<float> A, B;
                    const double t0 = now_s();
                    const int c = eng.begin(p2);
                    eng.prefill(std::vector<int32_t>(p2.begin() + c, p2.end()), &B);
                    const double t1 = now_s();
                    eng.reset();
                    eng.prefill(p2, &A);
                    const double t2 = now_s();
                    const float ma = *std::max_element(A.begin(), A.end()), mb = *std::max_element(B.begin(), B.end());
                    double Za = 0, Zb = 0, kl = 0; for (size_t i = 0; i < A.size(); ++i) Za += std::exp(double(A[i] - ma)), Zb += std::exp(double(B[i] - mb));
                    for (size_t i = 0; i < A.size(); ++i) { const double la = A[i] - ma - std::log(Za), lb = B[i] - mb - std::log(Zb); if (la > -27.0) kl += std::exp(la) * (la - lb); }
                    std::printf("REUSE %-10s kind %d: prompt %zu (first turn %zu + answer %zu), kept %d, %.0f ms against %.0f ms fresh, KL %.5f, same next token %s\n", name.c_str(), kind, p2.size(), cut, gen.size(), c,
                                (t1 - t0) * 1e3, (t2 - t1) * 1e3, kl, std::max_element(A.begin(), A.end()) - A.begin() == std::max_element(B.begin(), B.end()) - B.begin() ? "yes" : "NO");
                    std::fflush(stdout);
                }
            }
        }

        if (!turns_check.empty()) {  // several conversations taking turns (shared start, forks, an unrelated short one), each answer against a fresh reading
            std::ifstream f(turns_check);
            std::string line; std::vector<std::vector<int32_t>> doc;
            while (std::getline(f, line)) { std::istringstream is(line); std::string name; is >> name; std::vector<int32_t> ids; for (int32_t t; is >> t;) ids.push_back(t); doc.push_back(ids); }
            std::vector<int32_t> all; for (auto& d : doc) all.insert(all.end(), d.begin(), d.end());
            const size_t S = std::min<size_t>(3700, all.size() / 4); std::mt19937 rng(5);
            const std::vector<int32_t> sys(all.begin(), all.begin() + long(S));
            const size_t C = 5; std::vector<std::vector<int32_t>> conv(C, sys);
            conv[4] = std::vector<int32_t>(all.rbegin(), all.rbegin() + 200);  // unrelated, like dan's title request
            struct Rec { std::vector<int32_t> prompt; std::vector<float> L; int kept; }; std::vector<Rec> recs; double t_turns = 0; size_t rows = 0, kept_rows = 0;
            for (int turn = 0; turn < 26; ++turn) {
                const size_t c = turn < 5 ? size_t(turn) : rng() % C; auto& h = conv[c];
                const size_t add = c == 4 ? 20 : 100 + rng() % 1500, off = rng() % (all.size() - add);
                if (turn % 9 == 8 && h.size() > S + 300) h[h.size() * 2 / 3] = 1234;  // an edit in the middle, like dropped tool output
                h.insert(h.end(), all.begin() + long(off), all.begin() + long(off + add));
                Rec r; r.prompt = h; const double t0 = now_s(); r.kept = eng.begin(h, int(S)); int32_t tn = eng.prefill(std::vector<int32_t>(h.begin() + r.kept, h.end()), &r.L); t_turns += now_s() - t0; rows += h.size(); kept_rows += size_t(r.kept);
                std::vector<int32_t> gen{tn}, last; while (gen.size() < 30) { last = eng.spec_round(gen.back()); gen.insert(gen.end(), last.begin(), last.end()); }
                gen.resize(gen.size() - last.size() + 1); eng.end(std::max(0, int(last.size()) - 2)); h.insert(h.end(), gen.begin(), gen.end()); recs.push_back(std::move(r));
            }
            double worst = 0, sum = 0; int same = 0; double t_fresh = 0;
            for (size_t i = 0; i < recs.size(); ++i) {
                std::vector<float> A; const auto& B = recs[i].L; const double t0 = now_s(); eng.reset(); eng.prefill(recs[i].prompt, &A); t_fresh += now_s() - t0;
                const float ma = *std::max_element(A.begin(), A.end()), mb = *std::max_element(B.begin(), B.end()); double Za = 0, Zb = 0, kl = 0;
                for (size_t j = 0; j < A.size(); ++j) Za += std::exp(double(A[j] - ma)), Zb += std::exp(double(B[j] - mb));
                for (size_t j = 0; j < A.size(); ++j) { const double la = A[j] - ma - std::log(Za), lb = B[j] - mb - std::log(Zb); if (la > -27.0) kl += std::exp(la) * (la - lb); }
                worst = std::max(worst, kl); sum += kl; same += std::max_element(A.begin(), A.end()) - A.begin() == std::max_element(B.begin(), B.end()) - B.begin();
                if (kl > 0.02) std::printf("turn %zu: prompt %zu kept %d KL %.4f\n", i, recs[i].prompt.size(), recs[i].kept, kl);
            }
            std::printf("TURNS %zu over %zu conversations: %zu prompt tokens, %.0f%% kept, %.2f s against %.2f s fresh; KL mean %.5f worst %.5f, same next token %d\n", recs.size(), C, rows, 100.0 * double(kept_rows) / double(rows), t_turns, t_fresh, sum / double(recs.size()), worst, same);
            std::fflush(stdout);
        }

        if (!pause_check.empty()) {  // answers set aside in the middle for another request, then continued: the next token against a fresh reading of the same text
            std::ifstream f(pause_check);
            std::string line; std::vector<std::vector<int32_t>> doc;
            while (std::getline(f, line)) { std::istringstream is(line); std::string name; is >> name; std::vector<int32_t> ids; for (int32_t t; is >> t;) ids.push_back(t); if (ids.size() > 200) doc.push_back(ids); }
            auto kl_of = [](const std::vector<float>& A, const std::vector<float>& B) {
                const float ma = *std::max_element(A.begin(), A.end()), mb = *std::max_element(B.begin(), B.end()); double Za = 0, Zb = 0, kl = 0;
                for (size_t j = 0; j < A.size(); ++j) Za += std::exp(double(A[j] - ma)), Zb += std::exp(double(B[j] - mb));
                for (size_t j = 0; j < A.size(); ++j) { const double la = A[j] - ma - std::log(Za), lb = B[j] - mb - std::log(Zb); if (la > -27.0) kl += std::exp(la) * (la - lb); }
                return kl;
            };
            auto top = [](const std::vector<float>& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
            struct Rec { std::vector<int32_t> text; std::vector<float> L; int fed; }; std::vector<Rec> recs; std::mt19937 rng(11);
            for (size_t d = 0; d < doc.size(); ++d) {
                std::vector<int32_t> h(doc[d].begin(), doc[d].begin() + long(std::min<size_t>(doc[d].size(), 1200)));
                const std::vector<int32_t> other(doc[(d + 1) % doc.size()].begin(), doc[(d + 1) % doc.size()].begin() + 180);
                eng.reset(); int32_t cur = eng.prefill(h, nullptr); h.push_back(cur);
                for (int p = 0; p < 6; ++p) {
                    for (const size_t want = h.size() + 5 + rng() % 90; h.size() < want;) { const auto o = eng.spec_round(cur); h.insert(h.end(), o.begin(), o.end()); cur = o.back(); }
                    eng.end(0);
                    const int k0 = eng.begin(other, 0); int32_t t = eng.prefill(std::vector<int32_t>(other.begin() + k0, other.end()), nullptr);  // the request that goes first
                    for (int i = 0; i < 5; ++i) t = eng.spec_round(t).back();
                    eng.end(0);
                    Rec r; r.text = h; const int kept = eng.begin(h, 0); r.fed = int(h.size()) - kept;
                    cur = eng.prefill(std::vector<int32_t>(h.begin() + kept, h.end()), &r.L); h.push_back(cur); recs.push_back(std::move(r));
                }
            }
            double sum = 0, worst = 0, sum1 = 0; int same = 0, one = 0;
            for (auto& r : recs) { std::vector<float> A; eng.reset(); eng.prefill(r.text, &A); const double kl = kl_of(A, r.L); sum += kl; worst = std::max(worst, kl); same += top(A) == top(r.L); if (r.fed == 1) ++one, sum1 += kl; }
            std::printf("PAUSES %zu in %zu answers (%d continued with one token): KL mean %.5f worst %.5f, one-token ones %.5f, same next token %d\n", recs.size(), doc.size(), one, sum / double(recs.size()), worst, one ? sum1 / one : 0.0, same);
            std::fflush(stdout);
        }

        if (!wide_check.empty()) {  // every position of each passage through the small steps and through one prompt chunk
            std::ifstream f(wide_check);
            std::string line;
            double KL = 0, KLm = 0, ds = 0, dw = 0; long N = 0, AG = 0;
            while (std::getline(f, line)) {
                std::istringstream is(line); std::string name; is >> name; std::vector<int32_t> ids; for (int32_t t; is >> t;) ids.push_back(t);
                std::vector<float> ref, all, r;
                eng.reset();
                for (size_t o = 0; o + 1 < ids.size(); o += 12) { eng.forward_rows(std::vector<int32_t>(ids.begin() + long(o), ids.begin() + long(std::min(o + 12, ids.size() - 1))), r); ref.insert(ref.end(), r.begin(), r.end()); }
                eng.reset();
                if (std::getenv("M5_CHECK_ROWS")) {  // the noise floor: the small steps against themselves with another step size
                    const size_t R = size_t(std::atoi(std::getenv("M5_CHECK_ROWS")));
                    for (size_t o = 0; o + 1 < ids.size(); o += R) { eng.forward_rows(std::vector<int32_t>(ids.begin() + long(o), ids.begin() + long(std::min(o + R, ids.size() - 1))), r); all.insert(all.end(), r.begin(), r.end()); }
                } else eng.forward_wide(ids, all);
                const size_t n = ids.size() - 1, V = all.size() / n;
                double kl = 0, km = 0, ns = 0, nw = 0; long ag = 0; size_t worst = 0;
                for (size_t m = 0; m < n; ++m) {
                    const float *a = ref.data() + m * V, *z = all.data() + m * V;
                    const float ma = *std::max_element(a, a + V), mz = *std::max_element(z, z + V);
                    double Za = 0, Zz = 0; for (size_t i = 0; i < V; ++i) Za += std::exp(double(a[i] - ma)), Zz += std::exp(double(z[i] - mz));
                    const double la = ma + std::log(Za), lz = mz + std::log(Zz);
                    double k = 0; for (size_t i = 0; i < V; ++i) { const double lp = a[i] - la; if (lp > -27.0) k += std::exp(lp) * (lp - (z[i] - lz)); }
                    kl += k; if (k > km) km = k, worst = m;
                    ag += (std::max_element(a, a + V) - a) == (std::max_element(z, z + V) - z);
                    ns += la - a[ids[m + 1]]; nw += lz - z[ids[m + 1]];
                }
                std::printf("WIDE %-14s n %zu ppl small %.4f wide %.4f KL %.6f max %.4f at %zu top1 same %.2f%%\n", name.c_str(), n, std::exp(ns / n), std::exp(nw / n), kl / n, km, worst, 100.0 * ag / n);
                std::fflush(stdout);
                KL += kl; KLm = std::max(KLm, km); ds += ns; dw += nw; N += long(n); AG += ag;
            }
            std::printf("SCORE wide-against-small n %ld ppl small %.4f wide %.4f KL %.6f max %.4f top1 same %.2f%%\n", N, std::exp(ds / N), std::exp(dw / N), KL / N, KLm, 100.0 * AG / N);
        }

        if (!score.empty()) {
            FILE* fw = ref_write.empty() ? nullptr : std::fopen(ref_write.c_str(), "wb");
            FILE* fr = ref_read.empty() ? nullptr : std::fopen(ref_read.c_str(), "rb");
            if (!ref_read.empty() && !fr) throw std::runtime_error("cannot read " + ref_read);
            std::ifstream f(score);
            std::string line;
            double NLL = 0, KL = 0, KLmax = 0, RNLL = 0;
            long N = 0, AG = 0;
            std::vector<float> all, ref;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name;
                if (!(ss >> name)) continue;
                std::vector<int32_t> ids;
                for (int32_t t; ss >> t;) ids.push_back(t);
                eng.reset();
                double nll = 0, kls = 0, rnll = 0;
                long n = 0, ag = 0;
                for (size_t off = 0; off + 1 < ids.size();) {
                    const int M = int(std::min<size_t>(size_t(score_m), ids.size() - 1 - off));
                    const std::vector<int32_t> c(ids.begin() + long(off), ids.begin() + long(off) + M);
                    if (score_wide) eng.forward_wide(std::vector<int32_t>(ids.begin() + long(off), ids.begin() + long(off) + M + 1), all);
                    else eng.forward_rows(c, all);
                    const size_t V = all.size() / size_t(M);
                    for (int m = 0; m < M; ++m) {
                        const float* z = all.data() + size_t(m) * V;
                        const int32_t tgt = ids[off + size_t(m) + 1];
                        if (fw) std::fwrite(z, 4, V, fw);
                        double mx = -1e30; size_t am = 0;
                        for (size_t i = 0; i < V; ++i) if (z[i] > mx) mx = z[i], am = i;
                        double Z = 0;
                        for (size_t i = 0; i < V; ++i) Z += std::exp(double(z[i]) - mx);
                        const double lz = mx + std::log(Z);
                        nll += lz - z[tgt];
                        if (fr) {
                            ref.resize(V);
                            if (std::fread(ref.data(), 4, V, fr) != V) throw std::runtime_error("truncated reference");
                            double rm = -1e30; size_t ra = 0;
                            for (size_t i = 0; i < V; ++i) if (ref[i] > rm) rm = ref[i], ra = i;
                            double RZ = 0;
                            for (size_t i = 0; i < V; ++i) RZ += std::exp(double(ref[i]) - rm);
                            const double lr = rm + std::log(RZ);
                            double k = 0;
                            for (size_t i = 0; i < V; ++i) {
                                const double lp = double(ref[i]) - lr;
                                if (lp > -27.0) k += std::exp(lp) * (lp - (double(z[i]) - lz));
                            }
                            kls += k; KLmax = std::max(KLmax, k);
                            ag += (ra == am);
                            rnll += lr - ref[size_t(tgt)];
                        }
                        ++n;
                    }
                    off += size_t(M);
                }
                std::printf("score %-14s n %ld ppl %.4f", name.c_str(), n, std::exp(nll / n));
                if (fr) std::printf(" ref_ppl %.4f KL %.5f top1 %.2f%%", std::exp(rnll / n), kls / n, 100.0 * ag / n);
                std::printf("\n");
                NLL += nll; KL += kls; RNLL += rnll; N += n; AG += ag;
            }
            std::printf("SCORE n %ld ppl %.4f", N, std::exp(NLL / N));
            if (fr) std::printf(" ref_ppl %.4f delta %+.3f%% KL %.5f KLmax %.3f top1 %.2f%%", std::exp(RNLL / N), 100.0 * (std::exp((NLL - RNLL) / N) - 1), KL / N, KLmax, 100.0 * AG / N);
            std::printf("\n");
            eng.screen_report();
            std::fflush(stdout);
            if (fw) std::fclose(fw);
            if (fr) std::fclose(fr);
        }

        if (samp_n > 0) {
            // Are sampled drafting rounds exact? Draw the next one and two tokens samp_n times per prompt and compare with the probabilities of plain steps.
            std::ifstream f(jobs);
            std::string line;
            std::mt19937_64 rng(std::getenv("M5_SEED") ? std::atol(std::getenv("M5_SEED")) : 1);
            const float T = samp_t, minp = 0.005f;
            auto dist = [&](const std::vector<float>& l) {
                const float mx = *std::max_element(l.begin(), l.end());
                std::map<int32_t, double> p;
                double z = 0;
                for (size_t i = 0; i < l.size(); ++i) { const double e = std::exp(double(l[i] - mx) / T); if (e >= minp) p[int32_t(i)] = e, z += e; }
                for (auto& x : p) x.second /= z;
                return p;
            };
            auto draw = [&](std::vector<std::pair<int32_t, float>>& c, int32_t) {
                std::sort(c.begin(), c.end());
                float mx = -1e30f; for (auto& x : c) mx = std::max(mx, x.second);
                double z = 0; std::vector<double> w; for (auto& x : c) { double e = std::exp(double(x.second - mx) / T); if (e < minp) e = 0; w.push_back(e); z += e; }
                double u = std::uniform_real_distribution<double>(0, z)(rng);
                for (size_t i = 0; i < w.size(); ++i) { u -= w[i]; if (u < 0) return c[i].first; }
                return c.back().first;
            };
            auto tv = [&](const std::map<int32_t, double>& p, const std::map<int32_t, long>& n, long N) { double d = 0; for (auto& x : p) d += std::fabs(x.second - (n.count(x.first) ? double(n.at(x.first)) / N : 0.0)); for (auto& x : n) if (!p.count(x.first)) d += double(x.second) / N; return d / 2; };
            auto noise = [&](const std::map<int32_t, double>& p, long N) { std::vector<int32_t> id; std::vector<double> w; for (auto& x : p) id.push_back(x.first), w.push_back(x.second); std::discrete_distribution<int> D(w.begin(), w.end()); std::vector<double> t; for (int r = 0; r < 400; ++r) { std::map<int32_t, long> n; for (long i = 0; i < N; ++i) ++n[id[size_t(D(rng))]]; t.push_back(tv(p, n, N)); } std::sort(t.begin(), t.end()); return std::pair<double, double>(t[200], t[380]); };
            while (std::getline(f, line)) {
                std::istringstream is(line); std::string name; int cap; is >> name >> cap; std::vector<int32_t> ids; for (int32_t t; is >> t;) ids.push_back(t);
                if (name == "warm") continue;
                // the most open position among the first 40 greedy tokens
                std::vector<float> l;
                eng.reset();
                std::vector<int32_t> g{eng.prefill(ids)};
                double hb = -1; size_t cut = 0;
                for (int i = 0; i < 40; ++i) {
                    const int32_t nx = eng.step(g.back(), &l);
                    double h = 0; for (auto& x : dist(l)) h -= x.second * std::log(x.second);
                    if (h > hb) hb = h, cut = g.size() - 1;
                    g.push_back(nx);
                }
                const int32_t tn = g[cut];
                ids.insert(ids.end(), g.begin(), g.begin() + long(cut));
                // the probabilities, from the full W8 head on exactly the rows a round verifies
                eng.reset(); eng.prefill(ids); eng.spec_round_sampled(tn, nemo::TpPick{T, minp, draw});
                const std::vector<int32_t> rows = eng.last_round();
                eng.reset(); eng.prefill(ids); eng.forward_rows(rows, l);
                const size_t V = l.size() / rows.size();
                const auto p1 = dist(std::vector<float>(l.begin(), l.begin() + long(V))), p2 = dist(std::vector<float>(l.begin() + long(V), l.begin() + long(2 * V)));
                const int32_t a1 = rows[1];
                std::map<int32_t, long> n1, n2; long N2 = 0, em = 0;
                for (int r = 0; r < samp_n; ++r) {
                    eng.reset(); eng.prefill(ids);
                    const auto o = eng.spec_round_sampled(tn, nemo::TpPick{T, minp, draw});
                    ++n1[o[0]]; em += long(o.size());
                    if (o[0] == a1 && o.size() > 1) ++n2[o[1]], ++N2;
                }
                const auto q1 = noise(p1, samp_n);
                std::printf("SAMPLE %-8s T %.2f first token: %zu choices, distance %.4f (pure chance: median %.4f, 95%% %.4f)", name.c_str(), T, p1.size(), tv(p1, n1, samp_n), q1.first, q1.second);
                if (N2 > 50) { const auto q2 = noise(p2, N2); std::printf("; second: %zu choices, n %ld, distance %.4f (median %.4f, 95%% %.4f)", p2.size(), N2, tv(p2, n2, N2), q2.first, q2.second); }
                std::printf("; %.2f tok/round\n", double(em) / samp_n); std::fflush(stdout);
            }
            return 0;
        }
        if (!jobs.empty()) {
            std::ifstream f(jobs);
            std::string line;
            long T = 0; double S = 0; long R = 0; double DR = 0, VF = 0; long EM = 0;
            while (std::getline(f, line)) {
                std::istringstream ss(line);
                std::string name; int cap = 0;
                if (!(ss >> name >> cap)) continue;
                std::vector<int32_t> ids, gen;
                for (int32_t t; ss >> t;) ids.push_back(t);
                if (both) {  // the same prompt through the small steps: time and the first tokens
                    const int old = eng.set_wide_min(1 << 30);
                    eng.reset();
                    const double a0 = now_s();
                    std::vector<int32_t> g{eng.prefill(ids)};
                    const double a1 = now_s();
                    while (opt.mtp > 0 && int(g.size()) < std::min(cap, 64) && g.back() != 2) for (int32_t t : eng.spec_round(g.back())) g.push_back(t);
                    eng.set_wide_min(old);
                    eng.reset();
                    std::vector<int32_t> h{eng.prefill(ids)};
                    while (opt.mtp > 0 && int(h.size()) < std::min(cap, 64) && h.back() != 2) for (int32_t t : eng.spec_round(h.back())) h.push_back(t);
                    size_t same = 0; while (same < std::min(g.size(), h.size()) && g[same] == h[same]) ++same;
                    std::printf("job %-12s small steps: prefill_ms %.1f; same first tokens %zu of %zu\n", name.c_str(), (a1 - a0) * 1e3, same, std::min(g.size(), h.size()));
                }
                eng.reset();
                const double p0 = now_s();
                int32_t nx = eng.prefill(ids);
                const double t0 = now_s();
                gen.push_back(nx);
                bool done = nx == 2;
                while (!done && int(gen.size()) < cap) {
                    if (opt.mtp > 0) {
                        const auto o = eng.spec_round(nx);
                        for (int32_t t : o) { gen.push_back(t); if (t == 2 || int(gen.size()) >= cap) { done = true; break; } }
                        nx = o.back();
                    } else { nx = eng.step(nx); gen.push_back(nx); done = nx == 2; }
                }
                const double dt = now_s() - t0;
                const auto& st = eng.spec_stats();
                const long n = long(gen.size()) - 1;
                std::printf("job %-12s prompt %zu gen %ld %s prefill_ms %.1f decode_tps %.2f tok/round %.3f draft_ms %.3f verify_ms %.3f\n", name.c_str(), ids.size(), n + 1,
                            gen.back() == 2 ? "eos" : "cap", (t0 - p0) * 1e3, n / dt, st.rounds ? double(st.emitted) / st.rounds : 1.0,
                            st.rounds ? st.ms_draft / st.rounds : 0.0, st.rounds ? st.ms_verify / st.rounds : 0.0);
                std::fflush(stdout);
                if (!out.empty()) { std::ofstream o(out + "/" + name + ".tokens"); for (int32_t t : gen) o << t << ' '; }
                if (name.rfind("warm", 0) == 0) continue;
                T += n; S += dt; R += st.rounds; DR += st.ms_draft; VF += st.ms_verify; EM += st.emitted;
            }
            std::printf("POOLED tokens %ld seconds %.3f decode_tps %.2f tok/round %.3f draft_ms %.3f verify_ms %.3f\n", T, S, T / S,
                        R ? double(EM) / R : 1.0, R ? DR / R : 0.0, R ? VF / R : 0.0);
            eng.depth_report();
        }
        if (opt.profile) eng.print_profile();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
