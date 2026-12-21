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
#include <vector>
#include "engine/engine.hpp"
#include "engine/tp_engine.hpp"

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    std::string model, jobs, out, score, ref_write, ref_read;
    int score_m = 4;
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
        else if (a == "--ref-write") ref_write = next();
        else if (a == "--ref-read") ref_read = next();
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
                    eng.forward_rows(c, all);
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
