// Kernel correctness + bandwidth bench on real checkpoint tensors.
//   nemo_kbench --model DIR [--gpu N] [--iters N] [--only bf16|w8|mxfp4|gdp|small|mqa]
#include <sycl/sycl.hpp>
#include "kernels/spills.hpp"
#include "kernels/gdp_prefill.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <type_traits>
#include <thread>
#include <utility>
#include <chrono>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sycl/ext/intel/info/kernel.hpp>

#include "device/devices.hpp"
#include "kernels/gemv_bf16_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"
#include "kernels/gdp_decode.hpp"
#include "kernels/gemv_w8_esimd.hpp"
#include "model/q8.hpp"
#include "model/fp8.hpp"
#include "kernels/small_ops.hpp"
#include "kernels/sparse_mqa_decode.hpp"
#include "kernels/gemm_w8a8_esimd.hpp"
#include "kernels/vision_ops.hpp"
#include "kernels/gemm_bf16_esimd.hpp"
#include "ref/ref_gdp.hpp"
#include "model/catalog.hpp"
#include "model/config.hpp"
#include "model/safetensors.hpp"
#include "ref/ref_ops.hpp"

namespace {

struct Ctx {
    sycl::queue q;
    int iters = 20;
};

double ev_s(const sycl::event& e) {
    return double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                  e.get_profiling_info<sycl::info::event_profiling::command_start>()) *
           1e-9;
}

double median_time(Ctx& c, const std::function<sycl::event()>& f) {
    f().wait();
    std::vector<double> t;
    for (int i = 0; i < c.iters; ++i) {
        auto e = f();
        e.wait();
        t.push_back(ev_s(e));
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

struct ErrStats {
    double max_rel = 0, rms_rel = 0;
};

ErrStats compare(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0, den = 0, maxabs = 0, refmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = double(got[i]) - ref[i];
        num += d * d;
        den += double(ref[i]) * ref[i];
        maxabs = std::max(maxabs, std::fabs(d));
        refmax = std::max(refmax, std::fabs(double(ref[i])));
    }
    return {maxabs / std::max(refmax, 1e-30), std::sqrt(num / std::max(den, 1e-30))};
}

void bench_bf16(Ctx& c, const nemo::Checkpoint& ck, const std::string& name) {
    const auto& t = ck.at(name);
    const int N = int(t.shape[0]), K = int(t.shape[1]);
    auto host = nemo::read_tensor(ck, name);
    std::vector<float> x(K);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    std::vector<float> ref(N);
    nemo::ref::gemv_bf16(reinterpret_cast<const uint16_t*>(host.data()), x.data(), ref.data(), N, K);

    // Rotate through enough weight copies (>= 768 MB) that every timed run streams from VRAM, not L2.
    const int copies = int(std::max<size_t>(1, (768ull << 20) / host.size() + 1));
    std::vector<uint16_t*> dWs;
    for (int i = 0; i < copies; ++i) {
        dWs.push_back(sycl::malloc_device<uint16_t>(size_t(N) * K, c.q));
        c.q.memcpy(dWs.back(), host.data(), host.size()).wait();
    }
    int rot = 0;
    auto nextW = [&] { return dWs[rot++ % copies]; };
    auto* dx = sycl::malloc_device<float>(K, c.q);
    auto* dy = sycl::malloc_device<float>(N, c.q);
    c.q.memcpy(dx, x.data(), K * sizeof(float)).wait();
    std::printf("BF16 GEMV %-40s [%6d x %5d] %7.1f MB (%d copies, cold L2)\n", name.c_str(), N, K, host.size() / 1e6, copies);

    auto run = [&](const char* label, const std::function<sycl::event()>& f) {
        const double s = median_time(c, f);
        std::vector<float> got(N);
        c.q.memcpy(got.data(), dy, N * sizeof(float)).wait();
        const auto e = compare(got, ref);
        std::printf("   %-12s %7.1f us  %6.1f GB/s   max_rel %.2e rms_rel %.2e %s\n", label, s * 1e6,
                    host.size() / 1e9 / s, e.max_rel, e.rms_rel, e.rms_rel < 1e-5 ? "OK" : "BAD");
    };
    using namespace nemo::kernels;
    run("R1 T8", [&] { return gemv_bf16<1, 8>(c.q, nextW(), dx, dy, N, K); });
    run("R2 T8", [&] { return gemv_bf16<2, 8>(c.q, nextW(), dx, dy, N, K); });
    run("R4 T8", [&] { return gemv_bf16<4, 8>(c.q, nextW(), dx, dy, N, K); });
    run("R4 T4", [&] { return gemv_bf16<4, 4>(c.q, nextW(), dx, dy, N, K); });
    run("R8 T4", [&] { return gemv_bf16<8, 4>(c.q, nextW(), dx, dy, N, K); });
    run("R2 T16", [&] { return gemv_bf16<2, 16>(c.q, nextW(), dx, dy, N, K); });
    run("R1 T16 KC256", [&] { return gemv_bf16<1, 16, 256>(c.q, nextW(), dx, dy, N, K); });
    for (auto* p : dWs) sycl::free(p, c.q);
    sycl::free(dx, c.q);
    sycl::free(dy, c.q);
}

void bench_w8(Ctx& c, const nemo::Checkpoint& ck, const std::string& name) {
    const auto& t = ck.at(name);
    const int N = int(t.shape[0]), K = int(t.shape[1]);
    auto host = nemo::read_tensor(ck, name);
    const uint16_t* W = reinterpret_cast<const uint16_t*>(host.data());
    const auto m = nemo::q8::quantize_bf16(W, N, K);
    std::vector<float> x(K);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    std::vector<float> ref_bf16(N), ref_q8(N);
    nemo::ref::gemv_bf16(W, x.data(), ref_bf16.data(), N, K);
    {
        std::vector<std::thread> ts;
        const int th = 16, per = (N + th - 1) / th;
        for (int tt = 0; tt < th; ++tt)
            ts.emplace_back([&, tt] {
                for (int r = tt * per; r < std::min(N, (tt + 1) * per); ++r) {
                    double acc = 0;
                    for (int b = 0; b < K / 32; ++b) {
                        double sb = 0;
                        for (int i = 0; i < 32; ++i) sb += double(m.qs[size_t(r) * K + b * 32 + i]) * x[b * 32 + i];
                        acc += sb * nemo::q8::f16_to_f32(m.d[size_t(r) * (K / 32) + b]);
                    }
                    ref_q8[r] = float(acc);
                }
            });
        for (auto& th2 : ts) th2.join();
    }
    const int copies = int(std::max<size_t>(1, (768ull << 20) / m.bytes() + 1));
    std::vector<std::pair<int8_t*, uint16_t*>> dWs;
    for (int i = 0; i < copies; ++i) {
        auto* dq = sycl::malloc_device<int8_t>(m.qs.size(), c.q);
        auto* dd = sycl::malloc_device<uint16_t>(m.d.size(), c.q);
        c.q.memcpy(dq, m.qs.data(), m.qs.size());
        c.q.memcpy(dd, m.d.data(), m.d.size() * 2).wait();
        dWs.push_back({dq, dd});
    }
    int rot = 0;
    auto nextW = [&] { return dWs[rot++ % copies]; };
    auto* dx = sycl::malloc_device<float>(K, c.q);
    auto* dy = sycl::malloc_device<float>(N, c.q);
    c.q.memcpy(dx, x.data(), K * sizeof(float)).wait();
    const auto ql = compare(ref_q8, ref_bf16);
    std::printf("W8 GEMV %-42s [%6d x %5d] %7.1f MB (BF16 %7.1f MB; quantization loss rms_rel %.2e)\n", name.c_str(), N, K,
                m.bytes() / 1e6, host.size() / 1e6, ql.rms_rel);
    auto run = [&](const char* label, const std::function<sycl::event()>& f) {
        const double s = median_time(c, f);
        std::vector<float> got(N);
        c.q.memcpy(got.data(), dy, N * sizeof(float)).wait();
        const auto e = compare(got, ref_q8);
        std::printf("   %-12s %7.1f us  %6.1f GB/s   rms_rel vs Q8 ref %.2e %s\n", label, s * 1e6, m.bytes() / 1e9 / s, e.rms_rel,
                    e.rms_rel < 1e-5 ? "OK" : "BAD");
    };
    using namespace nemo::kernels;
    run("R2 T8", [&] { auto w = nextW(); return gemv_w8<2, 8>(c.q, w.first, w.second, dx, dy, N, K); });
    run("R4 T8", [&] { auto w = nextW(); return gemv_w8<4, 8>(c.q, w.first, w.second, dx, dy, N, K); });
    run("R4 T4", [&] { auto w = nextW(); return gemv_w8<4, 4>(c.q, w.first, w.second, dx, dy, N, K); });
    run("R8 T4", [&] { auto w = nextW(); return gemv_w8<8, 4>(c.q, w.first, w.second, dx, dy, N, K); });
    run("R4 T8 KC128", [&] { auto w = nextW(); return gemv_w8<4, 8, 128>(c.q, w.first, w.second, dx, dy, N, K); });
    run("R2 T16 KC128", [&] { auto w = nextW(); return gemv_w8<2, 16, 128>(c.q, w.first, w.second, dx, dy, N, K); });
    for (auto& p : dWs) {
        sycl::free(p.first, c.q);
        sycl::free(p.second, c.q);
    }
    sycl::free(dx, c.q);
    sycl::free(dy, c.q);
}

// Reference for 10 routed experts: y = sum_e g_e * W2_e act(W1_e z)
std::vector<float> ref_experts(const std::vector<std::vector<uint8_t>>& slots, const std::vector<float>& z,
                               const std::vector<float>& gate) {
    const nemo::kernels::ExpertSlotLayout L;
    std::vector<float> y(nemo::kernels::kLatent, 0.f), h(nemo::kernels::kExpertHidden), t(nemo::kernels::kLatent);
    for (size_t e = 0; e < slots.size(); ++e) {
        const uint8_t* s = slots[e].data();
        nemo::ref::gemv_mxfp4(s + L.w1, s + L.w1_scale, z.data(), h.data(), 4096, 768);
        for (auto& v : h) v = nemo::ref::clamped_relu2(v);
        nemo::ref::gemv_mxfp4(s + L.w2, s + L.w2_scale, h.data(), t.data(), 768, 4096);
        for (int i = 0; i < 768; ++i) y[i] += gate[e] * t[i];
    }
    return y;
}

void bench_mxfp4(Ctx& c, const nemo::Checkpoint& ck, const nemo::Catalog& cat) {
    constexpr int E = 10;
    const uint64_t slot = cat.expert_bytes;
    // Groups of 10 experts from different layers so every timed run reads cold data.
    constexpr int G = 16;
    std::vector<std::vector<std::vector<uint8_t>>> host(G);
    std::mt19937 rng(11);
    for (int g = 0; g < G; ++g)
        for (int e = 0; e < E; ++e) {
            const auto& ref = cat.experts[(g * 3) % cat.experts.size()][(rng() % 512)];
            std::vector<uint8_t> buf(slot);
            const auto& t0 = ck.tensors[ref.tensors[0]];
            nemo::TensorInfo span = t0;
            span.file_offset = ref.file_offset;
            span.nbytes = ref.bytes;
            nemo::read_tensor(ck, span, buf.data());
            host[g].push_back(std::move(buf));
        }
    std::vector<float> z(768), gate(E);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : z) v = nd(rng);
    float gs = 0;
    for (auto& v : gate) gs += (v = 0.05f + float(rng() % 1000) / 1000.f);
    for (auto& v : gate) v *= 3.16f / gs;
    const auto ref0 = ref_experts(host[0], z, gate);

    auto* dz = sycl::malloc_device<float>(768, c.q);
    auto* dh = sycl::malloc_device<float>(E * 4096, c.q);
    auto* dhh = sycl::malloc_device<sycl::half>(E * 4096, c.q);
    auto* dy = sycl::malloc_device<float>(768, c.q);
    auto* dg = sycl::malloc_device<float>(E, c.q);
    c.q.memcpy(dz, z.data(), 768 * 4).wait();
    c.q.memcpy(dg, gate.data(), E * 4).wait();

    // Pointer tables: VRAM copies and pinned-host copies of every group.
    auto* vram = sycl::malloc_device<uint8_t>(slot * E * G, c.q);
    auto* pinned = static_cast<uint8_t*>(sycl::malloc_host(slot * E * G, c.q));
    std::vector<const uint8_t*> tab_v(E * G), tab_h(E * G);
    for (int g = 0; g < G; ++g)
        for (int e = 0; e < E; ++e) {
            const uint64_t off = (uint64_t(g) * E + e) * slot;
            c.q.memcpy(vram + off, host[g][e].data(), slot);
            std::memcpy(pinned + off, host[g][e].data(), slot);
            tab_v[g * E + e] = vram + off;
            tab_h[g * E + e] = pinned + off;
        }
    c.q.wait();
    auto* dtab_v = sycl::malloc_device<const uint8_t*>(E * G, c.q);
    auto* dtab_h = sycl::malloc_device<const uint8_t*>(E * G, c.q);
    c.q.memcpy(dtab_v, tab_v.data(), sizeof(void*) * E * G).wait();
    c.q.memcpy(dtab_h, tab_h.data(), sizeof(void*) * E * G).wait();

    const double mb = double(E * slot) / 1e6;
    std::printf("\nMXFP4 routed experts: top-%d, %.1f MB per layer-token\n", E, mb);
    using UpDown = std::function<std::pair<sycl::event, sycl::event>(const uint8_t* const*)>;
    const UpDown v1 = [&](const uint8_t* const* t) {
        auto a = nemo::kernels::expert_up_mxfp4<4>(c.q, t, E, dz, dh);
        return std::make_pair(a, nemo::kernels::expert_down_mxfp4<2>(c.q, t, E, dh, dg, dy, {}, {a}));
    };
    auto v2 = [&](auto up_rows, auto down_rows) -> UpDown {
        return [&](const uint8_t* const* t) {
            auto a = nemo::kernels::expert_up_mxfp4_v2<decltype(up_rows)::value>(c.q, t, E, dz, dhh);
            return std::make_pair(a, nemo::kernels::expert_down_mxfp4_v2<decltype(down_rows)::value>(c.q, t, E, dhh, dg, dy, {}, {a}));
        };
    };
    auto run = [&](const char* label, const uint8_t* const* tab, const UpDown& kern) {
        // correctness on group 0
        auto [e1, e2] = kern(tab);
        e2.wait();
        std::vector<float> got(768);
        c.q.memcpy(got.data(), dy, 768 * 4).wait();
        const auto err = compare(got, ref0);
        std::vector<double> tu, td;
        for (int i = 0; i < c.iters; ++i) {
            const uint8_t* const* t = tab + (i % G) * E;
            auto [a, b] = kern(t);
            b.wait();
            tu.push_back(ev_s(a));
            td.push_back(ev_s(b));
        }
        std::sort(tu.begin(), tu.end());
        std::sort(td.begin(), td.end());
        const double up = tu[tu.size() / 2], dn = td[td.size() / 2];
        std::printf("   %-22s up %7.1f us  down %7.1f us  = %7.1f us/layer (%6.1f GB/s)  x28 = %5.2f ms/token   rms_rel %.2e %s\n",
                    label, up * 1e6, dn * 1e6, (up + dn) * 1e6, mb / 1e3 / (up + dn), 28 * (up + dn) * 1e3, err.rms_rel,
                    err.rms_rel < 2e-3 ? "OK" : "BAD");
    };
    using I2 = std::integral_constant<int, 2>;
    using I4 = std::integral_constant<int, 4>;
    using I8 = std::integral_constant<int, 8>;
    run("v1 VRAM (cache hit)", dtab_v, v1);
    run("v2 up4/dn2 VRAM", dtab_v, v2(I4{}, I2{}));
    run("v2 up8/dn2 VRAM", dtab_v, v2(I8{}, I2{}));
    run("v2 up4/dn4 VRAM", dtab_v, v2(I4{}, I4{}));
    run("v2 up2/dn2 VRAM", dtab_v, v2(I2{}, I2{}));
    auto v3 = [&](auto ur, auto us, auto dr, auto ds, auto mode) -> UpDown {
        return [&](const uint8_t* const* t) {
            constexpr int MD = decltype(mode)::value;
            auto a = nemo::kernels::expert_up_mxfp4_v3<decltype(ur)::value, decltype(us)::value, MD>(c.q, t, E, dz, dhh);
            return std::make_pair(
                a, nemo::kernels::expert_down_mxfp4_v3<decltype(dr)::value, decltype(ds)::value, MD>(c.q, t, E, dhh, dg, dy, {}, {a}));
        };
    };
    using I0 = std::integral_constant<int, 0>;
    using I1 = std::integral_constant<int, 1>;
    using I3 = std::integral_constant<int, 3>;
    using I16 = std::integral_constant<int, 16>;
    run("v3 up16x3/dn4x2 VRAM", dtab_v, v3(I16{}, I3{}, I4{}, I2{}, I0{}));
    run("v3 up8x3/dn4x4 VRAM", dtab_v, v3(I8{}, I3{}, I4{}, I4{}, I0{}));
    run("v3 FAKE up16x3/dn4x2", dtab_v, v3(I16{}, I3{}, I4{}, I2{}, I2{}));  // bandwidth probe: no nibble decode
    run("v3 up16x3/dn4x2 host", dtab_h, v3(I16{}, I3{}, I4{}, I2{}, I0{}));
    run("v1 host zero-copy", dtab_h, v1);
    run("v2 host zero-copy", dtab_h, v2(I4{}, I2{}));
    for (void* p : {(void*)dz, (void*)dh, (void*)dhh, (void*)dy, (void*)dg, (void*)vram, (void*)dtab_v, (void*)dtab_h}) sycl::free(p, c.q);
    sycl::free(pinned, c.q);
}

std::vector<float> bf16_tensor_f32(const nemo::Checkpoint& ck, const std::string& name) {
    const auto raw = nemo::read_tensor(ck, name);
    std::vector<float> out(raw.size() / 2);
    for (size_t i = 0; i < out.size(); ++i) out[i] = nemo::ref::bf16_to_f32(uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8)));
    return out;
}

void bench_gdp(Ctx& c, const nemo::Checkpoint& ck) {
    using namespace nemo::gdp;
    const std::string L = "layers.0.attention.";
    nemo::ref::GdpHostParams hp;
    for (const char* n : {"q_conv1d", "k_conv1d", "v_conv1d"}) {
        auto w = bf16_tensor_f32(ck, L + n + ".weight");
        hp.conv_w.insert(hp.conv_w.end(), w.begin(), w.end());
    }
    hp.a_log = bf16_tensor_f32(ck, L + "decay.A_log");
    hp.dt_bias = bf16_tensor_f32(ck, L + "decay.dt_bias");
    hp.o_norm = bf16_tensor_f32(ck, L + "o_norm.weight");
    if (hp.conv_w.size() != size_t(kConvChannels) * kConv) throw std::runtime_error("gdp conv size");

    auto upload = [&](const std::vector<float>& v) {
        float* d = sycl::malloc_device<float>(v.size(), c.q);
        c.q.memcpy(d, v.data(), v.size() * 4).wait();
        return d;
    };
    nemo::gdp::SmallParams dp{upload(hp.conv_w), upload(hp.a_log), upload(hp.dt_bias), upload(hp.o_norm)};
    float* dstate = sycl::malloc_device<float>(kStateFloats, c.q);
    float* dconv = sycl::malloc_device<float>(kConvStateFloats, c.q);
    float* dproj = sycl::malloc_device<float>(kProjRows, c.q);
    float* dout = sycl::malloc_device<float>(kGate, c.q);
    c.q.memset(dstate, 0, kStateFloats * 4);
    c.q.memset(dconv, 0, kConvStateFloats * 4).wait();

    std::vector<float> state(kStateFloats, 0.f), conv(kConvStateFloats, 0.f), proj(kProjRows), ref(kGate), got(kGate);
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    double worst = 0;
    const int T = 48;
    for (int t = 0; t < T; ++t) {
        for (auto& v : proj) v = nd(rng);
        nemo::ref::gdp_step(hp, proj.data(), state.data(), conv.data(), ref.data());
        c.q.memcpy(dproj, proj.data(), kProjRows * 4).wait();
        nemo::kernels::gdp_decode(c.q, dproj, dstate, dconv, dp, dout).wait();
        c.q.memcpy(got.data(), dout, kGate * 4).wait();
        worst = std::max(worst, compare(got, ref).rms_rel);
    }
    std::vector<float> gstate(kStateFloats);
    c.q.memcpy(gstate.data(), dstate, kStateFloats * 4).wait();
    const auto se = compare(gstate, state);
    // Timing (state keeps evolving; fine for timing).
    const double s = median_time(c, [&] { return nemo::kernels::gdp_decode(c.q, dproj, dstate, dconv, dp, dout); });
    std::printf("\nGDP decode step (layer 0, real conv/decay/norm params), %d tokens vs FP64 reference:\n", T);
    std::printf("   out worst rms_rel %.2e, final state rms_rel %.2e %s | %.1f us/layer, x32 = %.2f ms/token\n", worst,
                se.rms_rel, (worst < 1e-4 && se.rms_rel < 1e-4) ? "OK" : "BAD", s * 1e6, 32 * s * 1e3);
    for (void* p : {(void*)dp.conv_w, (void*)dp.a_log, (void*)dp.dt_bias, (void*)dp.o_norm, (void*)dstate, (void*)dconv,
                    (void*)dproj, (void*)dout})
        sycl::free(p, c.q);
}

float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

void bench_small(Ctx& c, const nemo::Checkpoint& ck) {
    using namespace nemo::kernels;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int n = kDim;
    // ---- wide residual read+norm and write (layer 5 real logits / norm weights)
    const auto rl = bf16_tensor_f32(ck, "layers.5.attention_connection.reader.read_logit");
    const auto wl = bf16_tensor_f32(ck, "layers.5.attention_connection.writer.write_logit");
    const auto tl = bf16_tensor_f32(ck, "layers.5.attention_connection.writer.discount.retention_logit");
    const auto nw = bf16_tensor_f32(ck, "layers.5.attention_norm.weight");
    ReadCoef rc{};
    WriteCoef wc{};
    for (int k = 0; k < 3; ++k) {
        rc.w[k] = sigm(rl[k]);
        wc.gamma[k] = 1.f - 0.1f * sigm(-tl[k]);
        wc.w[k] = 2.f * sigm(wl[k]);
    }
    std::vector<float> S(3 * n), u(n), x(n), xr(n), S2(3 * n);
    for (auto& v : S) v = nd(rng);
    for (auto& v : u) v = nd(rng);
    float* dS = sycl::malloc_device<float>(3 * n, c.q);
    float* du = sycl::malloc_device<float>(n, c.q);
    float* dx = sycl::malloc_device<float>(n, c.q);
    float* dnw = sycl::malloc_device<float>(n, c.q);
    c.q.memcpy(dS, S.data(), 3 * n * 4);
    c.q.memcpy(du, u.data(), n * 4);
    c.q.memcpy(dnw, nw.data(), n * 4).wait();
    wide_read_norm(c.q, dS, rc, dnw, dx).wait();
    c.q.memcpy(x.data(), dx, n * 4).wait();
    {
        double ss = 0;
        std::vector<double> m(n);
        for (int j = 0; j < n; ++j) {
            m[j] = double(rc.w[0]) * S[j] + double(rc.w[1]) * S[n + j] + double(rc.w[2]) * S[2 * n + j];
            ss += m[j] * m[j];
        }
        const double r = 1.0 / std::sqrt(ss / n + 1e-5);
        for (int j = 0; j < n; ++j) xr[j] = float(m[j] * r * nw[j]);
    }
    const auto e1 = compare(x, xr);
    wide_write(c.q, dS, wc, du).wait();
    c.q.memcpy(S2.data(), dS, 3 * n * 4).wait();
    for (int k = 0; k < 3; ++k)
        for (int j = 0; j < n; ++j) S[k * n + j] = wc.gamma[k] * S[k * n + j] + wc.w[k] * u[j];
    const auto e2 = compare(S2, S);
    const double t1 = median_time(c, [&] { return wide_read_norm(c.q, dS, rc, dnw, dx); });
    const double t2 = median_time(c, [&] { return wide_write(c.q, dS, wc, du); });
    std::printf("\nWide residual (layer 5 coefficients):\n");
    std::printf("   read+RMSNorm  rms_rel %.2e %s  %5.1f us\n", e1.rms_rel, e1.rms_rel < 1e-6 ? "OK" : "BAD", t1 * 1e6);
    std::printf("   write         rms_rel %.2e %s  %5.1f us\n", e2.rms_rel, e2.rms_rel < 1e-6 ? "OK" : "BAD", t2 * 1e6);

    // ---- router (layer 5 real gate + biases)
    const auto graw = nemo::read_tensor(ck, "layers.5.gate.weight");
    const auto braw = nemo::read_tensor(ck, "layers.5.router_biases");
    std::vector<float> bias(512);
    std::memcpy(bias.data(), braw.data(), 512 * 4);
    uint16_t* dW = sycl::malloc_device<uint16_t>(512 * n, c.q);
    float* dlog = sycl::malloc_device<float>(512, c.q);
    float* dbias = sycl::malloc_device<float>(512, c.q);
    int32_t* dids = sycl::malloc_device<int32_t>(16, c.q);
    float* dw = sycl::malloc_device<float>(16, c.q);
    int32_t* hids = sycl::malloc_host<int32_t>(16, c.q);
    float* hw = sycl::malloc_host<float>(16, c.q);
    c.q.memcpy(dW, graw.data(), graw.size());
    c.q.memcpy(dbias, bias.data(), 512 * 4).wait();
    int mism = 0, trials = 64;
    double werr = 0;
    std::vector<float> logits(512);
    for (int t = 0; t < trials; ++t) {
        for (auto& v : x) v = nd(rng);
        c.q.memcpy(dx, x.data(), n * 4).wait();
        auto ev = gemv_bf16<4, 8>(c.q, dW, dx, dlog, 512, n);
        router_topk(c.q, dlog, dbias, 3.16f, dids, dw, hids, hw, {ev}).wait();
        c.q.memcpy(logits.data(), dlog, 512 * 4).wait();
        // CPU top-k from the same logits
        std::vector<int> order(512);
        std::vector<float> sc(512), key(512);
        for (int e = 0; e < 512; ++e) {
            sc[e] = sigm(logits[e]);
            key[e] = sc[e] + bias[e];
            order[e] = e;
        }
        std::partial_sort(order.begin(), order.begin() + 10, order.end(),
                          [&](int a, int b) { return key[a] != key[b] ? key[a] > key[b] : a < b; });
        double sum = 0;
        for (int k = 0; k < 10; ++k) sum += sc[order[k]];
        for (int k = 0; k < 10; ++k) {
            if (hids[k] != order[k]) ++mism;
            werr = std::max(werr, std::abs(hw[k] - sc[order[k]] / sum * 3.16) / 0.316);
        }
    }
    const double tg = median_time(c, [&] { return gemv_bf16<4, 8>(c.q, dW, dx, dlog, 512, n); });
    const double tk = median_time(c, [&] { return router_topk(c.q, dlog, dbias, 3.16f, dids, dw, hids, hw); });
    std::printf("Router (layer 5 gate 512x3072 + bias, %d random inputs): id mismatches %d, max weight rel err %.1e %s\n",
                trials, mism, werr, (mism == 0 && werr < 1e-5) ? "OK" : "BAD");
    std::printf("   gate GEMV %4.1f us + top-10 (with pinned host mirror) %4.1f us, x28 = %.2f ms/token\n", tg * 1e6, tk * 1e6,
                28 * (tg + tk) * 1e3);
    for (void* p : {(void*)dS, (void*)du, (void*)dx, (void*)dnw, (void*)dW, (void*)dlog, (void*)dbias, (void*)dids, (void*)dw,
                    (void*)hids, (void*)hw})
        sycl::free(p, c.q);
}

void bench_mqa(Ctx& c) {
    using namespace nemo::kernels;
    using namespace nemo::kernels::mqa;
    std::printf("\nSparse MQA decode (16 q heads, 1 KV head, d=256; indexer 4x128; top-%d; paged FP8 cache, random data):\n", kTopK);
    const int cap = 1 << 20;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.f, 1.f);
    // paged pool, one layer, pages in reverse order (exercises the page table)
    const int npages = cap / KvView::kPage;
    const uint64_t pb = KvView::kLayerBytes;
    auto* pool = sycl::malloc_device<uint8_t>(pb * npages, c.q);
    auto* table = sycl::malloc_device<int32_t>(npages, c.q);
    std::vector<int32_t> htab(npages);
    for (int p = 0; p < npages; ++p) htab[size_t(p)] = npages - 1 - p;
    c.q.memcpy(table, htab.data(), size_t(npages) * 4).wait();
    const KvView kv{pool, table, pb, 0};
    // encode random rows on the GPU with the engine's encoder (per-row scale amax / 448)
    {
        const int CH = 65536;
        std::vector<float> src(size_t(CH) * 640);
        auto* dsrc = sycl::malloc_device<float>(src.size(), c.q);
        for (int r0 = 0; r0 < cap; r0 += CH) {
            for (auto& v : src) v = nd(rng);
            c.q.memcpy(dsrc, src.data(), src.size() * 4).wait();
            c.q.parallel_for(sycl::nd_range<1>(size_t(CH) * 256, 256), [=](sycl::nd_item<1> it) {
                const int i = int(it.get_local_id(0)), j = int(it.get_group(0)), r = r0 + j;
                const float* x = dsrc + size_t(j) * 640;
                const auto g = it.get_group();
                const float ka = sycl::reduce_over_group(g, sycl::fabs(x[i]), sycl::maximum<float>());
                const float va = sycl::reduce_over_group(g, sycl::fabs(x[256 + i]), sycl::maximum<float>());
                const float ia = sycl::reduce_over_group(g, i < 128 ? sycl::fabs(x[512 + i]) : 0.f, sycl::maximum<float>());
                kv.k(r)[i] = f2e4m3(x[i] / (ka / 448.f));
                kv.v(r)[i] = f2e4m3(x[256 + i] / (va / 448.f));
                if (i < 128) kv.ki(r)[i] = f2e4m3(x[512 + i] / (ia / 448.f));
                if (i == 0) {
                    *kv.sk(r) = ka / 448.f;
                    *kv.sv(r) = va / 448.f;
                    *kv.si(r) = ia / 448.f;
                }
            }).wait();
            if (r0 == 0) {  // encoder exactness vs the host E4M3 rounding on the first chunk
                std::vector<uint8_t> hp(size_t(CH / KvView::kPage) * pb);
                long bad = 0, near = 0;
                for (int pg = 0; pg < CH / KvView::kPage; ++pg)
                    c.q.memcpy(hp.data() + size_t(pg) * pb, pool + uint64_t(htab[size_t(pg)]) * pb, pb);
                c.q.wait();
                for (int r = 0; r < CH; ++r) {
                    const uint8_t* rg = hp.data() + size_t(r / 64) * pb;
                    const float sk = reinterpret_cast<const float*>(rg + KvView::kSOff)[r % 64];
                    for (int d = 0; d < 256; ++d) {
                        const uint8_t b = rg[KvView::kKOff + (r % 64) * 256 + d];
                        const float want = nemo::fp8::e4m3_round(src[size_t(r) * 640 + d] / sk);
                        const int e = (b >> 3) & 15, m = b & 7;
                        float got = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
                        if (b & 0x80) got = -got;
                        if (got != want) {  // fast-math x / s may differ from the host quotient by an ulp at a midpoint
                            ++near;
                            if (std::abs(got - want) > std::abs(want) * 0.13f + 0.002f) ++bad;
                        }
                    }
                }
                std::printf("   FP8 encoder vs host E4M3 RNE (65536 K rows, 16.8M values): %ld off by one code (midpoints), %ld wrong %s\n",
                            near, bad, bad ? "BAD" : "OK");
            }
        }
        sycl::free(dsrc, c.q);
    }
    // host copy of the pool in row order for the FP64 references
    std::vector<uint8_t> hpool(pb * npages);
    for (int p = 0; p < npages; ++p) c.q.memcpy(hpool.data() + size_t(p) * pb, pool + uint64_t(htab[size_t(p)]) * pb, pb);
    c.q.wait();
    auto dec = [](uint8_t b) {
        const int e = (b >> 3) & 15, m = b & 7;
        const float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
        return (b & 0x80) ? -v : v;
    };
    auto rowp = [&](int r) { return hpool.data() + size_t(r / 64) * pb; };
    auto Kf = [&](int r, int d) { return dec(rowp(r)[KvView::kKOff + (r % 64) * 256 + d]) * reinterpret_cast<const float*>(rowp(r) + KvView::kSOff)[r % 64]; };
    auto Vf = [&](int r, int d) { return dec(rowp(r)[KvView::kVOff + (r % 64) * 256 + d]) * reinterpret_cast<const float*>(rowp(r) + KvView::kSOff)[64 + r % 64]; };
    auto If = [&](int r, int d) { return dec(rowp(r)[KvView::kIOff + (r % 64) * 128 + d]) * reinterpret_cast<const float*>(rowp(r) + KvView::kSOff)[128 + r % 64]; };
    std::vector<float> qv(kHeads * kD), qi(kIdxHeads * kIdxD), w(kIdxHeads);
    for (auto& v : qv) v = 2.f * nd(rng);  // sharper softmax than unit scale
    for (auto& v : qi) v = nd(rng);
    for (auto& v : w) v = std::abs(nd(rng)) / std::sqrt(512.f);
    auto* dq = sycl::malloc_device<float>(qv.size(), c.q);
    auto* dqi = sycl::malloc_device<float>(qi.size(), c.q);
    auto* dw = sycl::malloc_device<float>(w.size(), c.q);
    auto* dout = sycl::malloc_device<float>(kHeads * kD, c.q);
    c.q.memcpy(dq, qv.data(), qv.size() * 4);
    c.q.memcpy(dqi, qi.data(), qi.size() * 4);
    c.q.memcpy(dw, w.data(), w.size() * 4).wait();
    auto S = MqaScratch::alloc(c.q, cap);
    for (int n : {1000, 2048, 2049, 8192, 65536, 262144, 1 << 20}) {
        c.q.memcpy(S.n, &n, 4).wait();
        // graph-bucket grid (ngrid > n) must give bit-identical output to the exact grid
        const int ngrid_big = n <= kTopK ? kTopK : std::min(cap, n + n / 4 + 1000);
        std::vector<float> got_big(kHeads * kD);
        sparse_mqa_decode(c.q, dq, dqi, dw, kv, ngrid_big, S, dout).wait();
        c.q.memcpy(got_big.data(), dout, got_big.size() * 4).wait();
        std::vector<int32_t> rows_big(kTopK);
        if (n > kTopK) c.q.memcpy(rows_big.data(), S.rows, kTopK * 4).wait();
        sparse_mqa_decode(c.q, dq, dqi, dw, kv, n, S, dout).wait();
        std::vector<float> got(kHeads * kD);
        c.q.memcpy(got.data(), dout, got.size() * 4).wait();
        // dense: bit-identical; sparse: ties at the threshold are broken by atomic order, so compare
        // the multiset of selected scores below instead of the outputs
        bool grid_ok = n <= kTopK ? got_big == got : true;
        std::vector<int> rows;
        double score_err = 0;
        bool sel_ok = true;
        if (n > kTopK) {
            std::vector<float> gs(n);
            std::vector<int32_t> gr(kTopK);
            c.q.memcpy(gs.data(), S.scores, size_t(n) * 4);
            c.q.memcpy(gr.data(), S.rows, kTopK * 4).wait();
            // indexer score accuracy (FP64 reference)
            double num = 0, den = 0;
            for (int t = 0; t < n; t += (n > 100000 ? 97 : 1)) {
                double sc = 0;
                for (int h = 0; h < kIdxHeads; ++h) {
                    double a = 0;
                    for (int d = 0; d < kIdxD; ++d) a += double(qi[h * kIdxD + d]) * If(t, d);
                    sc += std::max(a, 0.0) * w[h];
                }
                num += (gs[t] - sc) * (gs[t] - sc);
                den += sc * sc;
            }
            score_err = std::sqrt(num / den);
            // selection exactness vs the GPU scores: the selected set must be a valid top-K
            std::vector<float> sorted = gs;
            std::nth_element(sorted.begin(), sorted.begin() + (kTopK - 1), sorted.end(), std::greater<float>());
            const float kth = sorted[kTopK - 1];
            std::vector<char> seen(n, 0);
            int above = 0;
            for (int t = 0; t < n; ++t) above += gs[t] > kth;
            int sel_above = 0;
            for (int r : gr) {
                if (r < 0 || r >= n || seen[r] || gs[r] < kth) sel_ok = false;
                else {
                    seen[r] = 1;
                    sel_above += gs[r] > kth;
                }
            }
            if (sel_above != above) sel_ok = false;
            std::vector<float> sa, sb;
            for (int i = 0; i < kTopK; ++i) {
                sa.push_back(gs[size_t(gr[size_t(i)])]);
                sb.push_back(rows_big[size_t(i)] >= 0 && rows_big[size_t(i)] < n ? gs[size_t(rows_big[size_t(i)])] : NAN);
            }
            std::sort(sa.begin(), sa.end());
            std::sort(sb.begin(), sb.end());
            grid_ok = sa == sb;
            rows.assign(gr.begin(), gr.end());
        } else {
            for (int t = 0; t < n; ++t) rows.push_back(t);
        }
        // attention reference over the selected rows
        std::vector<float> ref(kHeads * kD);
        for (int h = 0; h < kHeads; ++h) {
            std::vector<double> sc(rows.size());
            double mx = -1e300;
            for (size_t i = 0; i < rows.size(); ++i) {
                double a = 0;
                for (int d = 0; d < kD; ++d) a += double(qv[h * kD + d]) * Kf(rows[i], d);
                sc[i] = a / 16.0;
                mx = std::max(mx, sc[i]);
            }
            double L = 0;
            std::vector<double> o(kD, 0.0);
            for (size_t i = 0; i < rows.size(); ++i) {
                const double p = std::exp(sc[i] - mx);
                L += p;
                for (int d = 0; d < kD; ++d) o[d] += p * Vf(rows[i], d);
            }
            for (int d = 0; d < kD; ++d) ref[h * kD + d] = float(o[d] / L);
        }
        const auto err = compare(got, ref);
        // timing: full call (sum of the kernels via wall clock on an idle queue)
        std::vector<double> ts;
        for (int it = 0; it < c.iters; ++it) {
            c.q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            sparse_mqa_decode(c.q, dq, dqi, dw, kv, n, S, dout).wait();
            ts.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        const double ti = n > kTopK ? median_time(c, [&] { return indexer_scores(c.q, dqi, dw, kv, S.n, n, S.scores); }) : 0.0;
        const int32_t* rp = n > kTopK ? S.rows : nullptr;
        const double tp = median_time(c, [&] { return mqa_partial(c.q, dq, kv, rp, S.n, n, S.part_o, S.part_ml); });
        const double tc = median_time(c, [&] { return mqa_combine(c.q, S.part_o, S.part_ml, S.n, dout); });
        double tsel = 0;
        if (n > kTopK) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < c.iters; ++it) topk_select(c.q, S, n);
            c.q.wait();
            tsel = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / c.iters;
        }
        std::printf("              device: partial %5.1f us, combine %4.1f us; top-k chain (pipelined, 8 launches) %6.1f us/call\n",
                    tp * 1e6, tc * 1e6, tsel * 1e6);
        std::printf("   n=%8d  attn rms_rel %.2e  %s%s  wall %7.1f us (indexer scan %6.1f us = %5.1f GB/s)\n", n, err.rms_rel,
                    n > kTopK ? (score_err < 1e-5 ? "scores OK " : "scores BAD ") : "dense ",
                    !sel_ok ? "SELECT BAD" : !grid_ok ? "GRID MISMATCH" : (err.rms_rel < 1e-5 ? "OK" : "BAD"), ts[ts.size() / 2] * 1e6, ti * 1e6,
                    ti > 0 ? n * 132.0 / ti / 1e9 : 0.0);
    }
    S.free(c.q);
    for (void* p : {(void*)pool, (void*)table, (void*)dq, (void*)dqi, (void*)dw, (void*)dout}) sycl::free(p, c.q);
}

}  // namespace


// gdp_scan alone on random normalized inputs: time per token and FP64 check of outputs and state.
void bench_gdpscan(Ctx& c) {
    using namespace nemo::gdp;
    using namespace nemo::kernels;
    for (int T : {64, 1024}) {
        GdpScratch s = GdpScratch::alloc(c.q, T);
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::uniform_real_distribution<float> ud(0.f, 1.f);
        std::vector<float> qk(size_t(T) * gdpp::kQK), vv(size_t(T) * gdpp::kVV), be(size_t(T) * kBeta), al(size_t(T) * kDecay),
            gr(size_t(T) * gdpp::kGram, 0.f), st(kStateFloats);
        for (auto& x : vv) x = nd(rng);
        for (auto& x : be) x = ud(rng);
        for (auto& x : al) x = 0.8f + 0.2f * ud(rng);
        for (auto& x : st) x = 0.1f * nd(rng);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < kHeads; ++h) {
                float* b = &qk[(size_t(t) * kHeads + h) * 4 * kDk];
                for (int v = 0; v < 4; ++v) {
                    double n2 = 0;
                    for (int d = 0; d < kDk; ++d) { b[v * kDk + d] = nd(rng); n2 += double(b[v * kDk + d]) * b[v * kDk + d]; }
                    const float sc = float(1.0 / std::sqrt(n2)) * (v == 0 ? kQScale : 1.f);
                    for (int d = 0; d < kDk; ++d) b[v * kDk + d] *= sc;
                }
                auto dot = [&](int a, int bb) { double x = 0; for (int d = 0; d < kDk; ++d) x += double(b[a * kDk + d]) * b[bb * kDk + d]; return float(x); };
                float* g = &gr[(size_t(t) * kHeads + h) * 8];
                g[0] = dot(1, 2); g[1] = dot(1, 3); g[2] = dot(2, 3); g[3] = dot(1, 0); g[4] = dot(2, 0); g[5] = dot(3, 0);
                g[6] = std::log(al[size_t(t) * kDecay + h]);
            }
        c.q.memcpy(s.qk, qk.data(), qk.size() * 4);
        c.q.memcpy(s.v, vv.data(), vv.size() * 4);
        c.q.memcpy(s.beta, be.data(), be.size() * 4);
        c.q.memcpy(s.alpha, al.data(), al.size() * 4);
        c.q.memcpy(s.gram, gr.data(), gr.size() * 4);
        for (int variant = 0; variant < 2; ++variant) {
        auto run = [&](float* stp) {
            if (variant == 0) return gdp_scan(c.q, stp, T, s);
            gdp_chunk_a(c.q, T, s);
            return gdp_chunk_b(c.q, stp, T, s);
        };
        float* dst = sycl::malloc_device<float>(kStateFloats, c.q);
        c.q.memcpy(dst, st.data(), st.size() * 4).wait();
        run(dst).wait();
        std::vector<float> og(size_t(T) * kGate), sg(kStateFloats);
        c.q.memcpy(og.data(), s.o, og.size() * 4);
        c.q.memcpy(sg.data(), dst, sg.size() * 4).wait();
        // FP64 reference: plain sequential delta steps
        std::vector<double> S(st.begin(), st.end());
        double e2 = 0, r2 = 0;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < kHeads; ++h) {
                const float* b = &qk[(size_t(t) * kHeads + h) * 4 * kDk];
                for (int i = 0; i < kDv; ++i) {
                    double* Si = &S[(size_t(h) * kDv + i) * kDk];
                    for (int d = 0; d < kDk; ++d) Si[d] *= al[size_t(t) * kDecay + h];
                    for (int j = 0; j < kSteps; ++j) {
                        double u = 0;
                        for (int d = 0; d < kDk; ++d) u += Si[d] * b[(1 + j) * kDk + d];
                        const double cf = be[size_t(t) * kBeta + h * kSteps + j] * (vv[(size_t(t) * kHeads + h) * kSteps * kDv + j * kDv + i] - u);
                        for (int d = 0; d < kDk; ++d) Si[d] += cf * b[(1 + j) * kDk + d];
                    }
                    double r = 0;
                    for (int d = 0; d < kDk; ++d) r += Si[d] * b[d];
                    const double e = og[size_t(t) * kGate + h * kDv + i] - r;
                    e2 += e * e;
                    r2 += r * r;
                }
            }
        double se2 = 0, sr2 = 0;
        for (size_t i = 0; i < S.size(); ++i) { se2 += (sg[i] - S[i]) * (sg[i] - S[i]); sr2 += S[i] * S[i]; }
        double tm;
        if (variant == 0) tm = median_time(c, [&] { return run(dst); });
        else {
            const double ta = median_time(c, [&] { return gdp_chunk_a(c.q, T, s); });
            const double tb = median_time(c, [&] { return gdp_chunk_b(c.q, dst, T, s); });
            std::printf("    chunk A %.1f us, B %.1f us\n", ta * 1e6, tb * 1e6);
            tm = ta + tb;
        }
        std::printf("  %s T=%5d  out rms_rel %.2e  state rms_rel %.2e  %8.1f us = %.2f us/token\n", variant ? "gdp_chunk" : "gdp_scan ", T,
                    std::sqrt(e2 / r2), std::sqrt(se2 / sr2), tm * 1e6, tm * 1e6 / T);
        sycl::free(dst, c.q);
        }
        s.free(c.q);
    }
}

// Batched W8A8 GEMM (XMX int8 DPAS) on a real weight matrix, M tokens.
void bench_gemm(Ctx& c, const nemo::Checkpoint& ck, const std::string& name) {
    using namespace nemo::kernels;
    const auto& t = ck.at(name);
    const int N = int(t.shape[0]), K = int(t.shape[1]), KB = K / 32;
    auto host = nemo::read_tensor(ck, name);
    const auto m = nemo::q8::quantize_bf16(reinterpret_cast<const uint16_t*>(host.data()), N, K);
    auto* dq = sycl::malloc_device<int8_t>(m.qs.size(), c.q);
    const auto dTh = transpose_scales(m.d.data(), N, K);
    auto* dd = sycl::malloc_device<uint16_t>(dTh.size(), c.q);
    c.q.memcpy(dq, m.qs.data(), m.qs.size());
    c.q.memcpy(dd, dTh.data(), dTh.size() * 2).wait();
    std::printf("W8A8 GEMM %-40s [%6d x %5d] %6.1f MB\n", name.c_str(), N, K, m.bytes() / 1e6);
    const int MMAX = 512;
    std::vector<float> x(size_t(MMAX) * K);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    auto* dx = sycl::malloc_device<float>(x.size(), c.q);
    auto* dy = sycl::malloc_device<float>(size_t(MMAX) * N, c.q);
    c.q.memcpy(dx, x.data(), x.size() * 4).wait();
    auto A = ActQ8::alloc(c.q, MMAX, K);
    for (int M : {1, 4, 16, 64, 256, 512}) {
        // references on a row subset: exact FP32 activations, and host-quantized int8 activations
        const int rstep = N > 4096 ? 37 : 7;
        std::vector<float> ref_x, ref_q, got;
        std::vector<float> yall(size_t(M) * N);
        quantize_act_q8(c.q, dx, K, M, K, A).wait();
        gemm_w8a8<4, 2>(c.q, dq, dd, A, dy, N, N).wait();
        c.q.memcpy(yall.data(), dy, yall.size() * 4).wait();
        // device-quantized activations (to separate GEMM exactness from host/device rounding ties)
        std::vector<int8_t> aq(size_t(A.Mpad) * K);
        std::vector<float> as(size_t(A.Mpad) * KB);
        c.q.memcpy(aq.data(), A.q, aq.size());
        c.q.memcpy(as.data(), A.s, as.size() * 4).wait();
        int qdiff = 0;
        for (int tk = 0; tk < M; ++tk) {
            const float* xr = &x[size_t(tk) * K];
            std::vector<float> sx(KB);
            std::vector<int> qx(K);
            for (int b = 0; b < KB; ++b) {
                float amax = 0.f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xr[b * 32 + i]));
                sx[b] = amax / 127.f;
                const float inv = amax > 0.f ? 127.f / amax : 0.f;
                for (int i = 0; i < 32; ++i) {
                    qx[b * 32 + i] = int(std::nearbyint(xr[b * 32 + i] * inv));
                    const int kk = b * 32 + i;
                    const int dv = aq[(size_t(b) * (A.Mpad / 16) + tk / 16) * 512 + (kk % 32 / 4) * 64 + (tk % 16) * 4 + kk % 4];
                    qdiff += dv != qx[kk];
                    qx[kk] = dv;
                }
                sx[b] = as[size_t(b) * A.Mpad + tk];
            }
            for (int r = 0; r < N; r += rstep) {
                double ax = 0, aq = 0;
                for (int b = 0; b < KB; ++b) {
                    double sbx = 0;
                    long long sbq = 0;
                    for (int i = 0; i < 32; ++i) {
                        const int w = m.qs[size_t(r) * K + b * 32 + i];
                        sbx += double(w) * xr[b * 32 + i];
                        sbq += (long long)w * qx[b * 32 + i];
                    }
                    const double sw = nemo::q8::f16_to_f32(m.d[size_t(r) * KB + b]);
                    ax += sbx * sw;
                    aq += double(sbq) * sw * sx[b];
                }
                ref_x.push_back(float(ax));
                ref_q.push_back(float(aq));
                got.push_back(yall[size_t(tk) * N + r]);
            }
        }
        const auto eq = compare(got, ref_q), ex = compare(got, ref_x);
        const double tq = median_time(c, [&] { return quantize_act_q8(c.q, dx, K, M, K, A); });
        const double tg = median_time(c, [&] { return gemm_w8a8<4, 2>(c.q, dq, dd, A, dy, N, N); });
        const double tg44 = median_time(c, [&] { return gemm_w8a8<2, 2>(c.q, dq, dd, A, dy, N, N); });
        const double tg24 = median_time(c, [&] { return gemm_w8a8<2, 4>(c.q, dq, dd, A, dy, N, N); });
        const double best = std::min({tg, tg44, tg24});
        std::printf("   M=%4d  R4T2 %8.1f us  R2T2 %8.1f us  R2T4 %8.1f us | act-quant %5.1f us | best %6.1f TOPS %6.1f GB/s W | "
                    "rms_rel vs q-ref %.1e %s, vs fp32-act %.1e (act ties %d)\n",
                    M, tg * 1e6, tg44 * 1e6, tg24 * 1e6, tq * 1e6, 2.0 * M * N * K / best / 1e12, m.bytes() / best / 1e9, eq.rms_rel,
                    eq.rms_rel < 1e-5 ? "OK" : "BAD", ex.rms_rel, qdiff);
    }
    A.free(c.q);
    for (void* p : {(void*)dq, (void*)dd, (void*)dx, (void*)dy}) sycl::free(p, c.q);
}

// Vision attention: SIMT flash_attn vs DPAS flash_attn_dpas on random qkv; FP64 check of sampled queries.
void bench_vitattn(Ctx& c) {
    namespace vit = nemo::kernels::vit;
    for (int N : {1001, 1656, 6380}) {
        const int Wp = N == 6380 ? 110 : (N == 1656 ? 46 : 77);
        const int N16 = vit::pad16(N);
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> qkv(size_t(N) * 3 * vit::kDim);
        for (auto& x : qkv) x = nd(rng) * 1.5f;
        float* dq = sycl::malloc_device<float>(qkv.size(), c.q);
        sycl::half* h[6];
        for (auto& p : h) p = sycl::malloc_device<sycl::half>(size_t(N16) * vit::kDim, c.q);
        float* o1 = sycl::malloc_device<float>(size_t(N) * vit::kDim, c.q);
        float* o2 = sycl::malloc_device<float>(size_t(N) * vit::kDim, c.q);
        c.q.memcpy(dq, qkv.data(), qkv.size() * 4).wait();
        vit::rope2d_split(c.q, dq, N, Wp, 10000.f, h[0], h[1], h[2]);
        vit::rope2d_split_dpas(c.q, dq, N, Wp, 10000.f, h[3], h[4], h[5]).wait();
        auto time = [&](auto&& f) {
            f().wait();
            double best = 1e30;
            for (int i = 0; i < 3; ++i) {
                auto e = f();
                e.wait();
                best = std::min(best, 1e-6 * double(e.template get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                    e.template get_profiling_info<sycl::info::event_profiling::command_start>()));
            }
            return best;
        };
        const double t1 = time([&] { return vit::flash_attn(c.q, h[0], h[1], h[2], N, o1); });
        const double t2 = time([&] { return vit::flash_attn_dpas(c.q, h[3], h[4], h[5], N, o2); });
        std::vector<float> a(size_t(N) * vit::kDim), b(a.size());
        c.q.memcpy(a.data(), o1, a.size() * 4);
        c.q.memcpy(b.data(), o2, b.size() * 4).wait();
        double e2 = 0, r2 = 0;
        for (size_t i = 0; i < a.size(); ++i) { e2 += double(a[i] - b[i]) * (a[i] - b[i]); r2 += double(a[i]) * a[i]; }
        // FP64 reference (with the same 2D RoPE, unquantized) for sampled queries
        std::vector<float> qh(a.size()), kh(a.size()), vh(a.size());
        for (int t = 0; t < N; ++t)
            for (int hh = 0; hh < vit::kHeads; ++hh)
                for (int j = 0; j < 64; ++j) {
                    const double pos = j < 32 ? t / Wp : t % Wp;
                    const int fi = j < 32 ? 2 * j : 2 * (j - 32) + 1;
                    const double ang = pos * std::pow(10000.0, -double(2 * fi) / 128.0);
                    const float* row = &qkv[size_t(t) * 3 * vit::kDim + hh * 128 + 2 * j];
                    const size_t o = size_t(t) * vit::kDim + hh * 128 + 2 * j;
                    qh[o] = float(row[0] * std::cos(ang) - row[1] * std::sin(ang));
                    qh[o + 1] = float(row[0] * std::sin(ang) + row[1] * std::cos(ang));
                    kh[o] = float(row[vit::kDim] * std::cos(ang) - row[vit::kDim + 1] * std::sin(ang));
                    kh[o + 1] = float(row[vit::kDim] * std::sin(ang) + row[vit::kDim + 1] * std::cos(ang));
                    vh[o] = row[2 * vit::kDim];
                    vh[o + 1] = row[2 * vit::kDim + 1];
                }
        double f1 = 0, f2 = 0, fr = 0;
        for (int qi : {0, 7, N / 3, N - 1})
            for (int hh : {0, 9, 15}) {
                std::vector<double> sc(static_cast<size_t>(N));
                double mx = -1e300;
                for (int k = 0; k < N; ++k) {
                    double d = 0;
                    for (int e = 0; e < 128; ++e) d += double(qh[size_t(qi) * vit::kDim + hh * 128 + e]) * kh[size_t(k) * vit::kDim + hh * 128 + e];
                    sc[size_t(k)] = d / std::sqrt(128.0);
                    mx = std::max(mx, sc[size_t(k)]);
                }
                double den = 0;
                for (auto& x : sc) { x = std::exp(x - mx); den += x; }
                for (int e = 0; e < 128; ++e) {
                    double r = 0;
                    for (int k = 0; k < N; ++k) r += sc[size_t(k)] * vh[size_t(k) * vit::kDim + hh * 128 + e];
                    r /= den;
                    const size_t o = size_t(qi) * vit::kDim + hh * 128 + e;
                    f1 += (a[o] - r) * (a[o] - r);
                    f2 += (b[o] - r) * (b[o] - r);
                    fr += r * r;
                }
            }
        const double fl = 4.0 * N * double(N) * 128 * vit::kHeads;
        std::printf("vit attn N=%5d  simt %8.3f ms (%5.1f TFLOPS)  dpas %7.3f ms (%5.1f TFLOPS)  rel(dpas-simt) %.2e  "
                    "fp64: simt %.2e dpas %.2e\n",
                    N, t1, fl / t1 * 1e-9, t2, fl / t2 * 1e-9, std::sqrt(e2 / r2), std::sqrt(f1 / fr), std::sqrt(f2 / fr));
        sycl::free(dq, c.q);
        for (auto& p : h) sycl::free(p, c.q);
        sycl::free(o1, c.q);
        sycl::free(o2, c.q);
    }
}

// BF16 XMX GEMM on random data at vision-tower shapes; FP64 check of sampled outputs (BF16-rounded inputs).
void bench_gemmbf16(Ctx& c) {
    using namespace nemo::kernels;
    struct Shape { int M, N, K; };
    for (Shape sh : {Shape{6380, 6144, 2048}, Shape{6380, 2048, 2048}, Shape{2048, 12288, 2048}, Shape{2048, 2048, 6144}, Shape{1001, 3072, 640}}) {
        const int M = sh.M, N = sh.N, K = sh.K, Np = (N + 31) / 32 * 32;
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<uint16_t> w(size_t(Np) * K, 0);
        std::vector<float> x(size_t(M) * K);
        auto bf = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); };
        auto fb = [](uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; };
        for (size_t i = 0; i < size_t(N) * K; ++i) w[i] = bf(nd(rng) * 0.02f);
        for (size_t i = 0; i < x.size(); ++i) x[i] = nd(rng) * (i % 997 == 0 ? 3e4f : 1.f);  // some outliers > FP16 range after accumulation tests
        uint16_t* dw = sycl::malloc_device<uint16_t>(w.size(), c.q);
        float* dx = sycl::malloc_device<float>(x.size(), c.q);
        float* dy = sycl::malloc_device<float>(size_t(M) * N, c.q);
        c.q.memcpy(dw, w.data(), w.size() * 2);
        c.q.memcpy(dx, x.data(), x.size() * 4).wait();
        ActBF16 a = ActBF16::alloc(c.q, M, K);
        std::vector<uint16_t> wh(w.size());
        for (size_t i = 0; i < w.size(); ++i) wh[i] = sycl::bit_cast<uint16_t>(sycl::half(fb(w[i])));
        uint16_t* dwh = sycl::malloc_device<uint16_t>(wh.size(), c.q);
        c.q.memcpy(dwh, wh.data(), wh.size() * 2).wait();
        auto run = [&](int v) {
            pack_act_bf16(c.q, dx, K, M, K, a);
            if (v == 0) return gemm_bf16<4, 2>(c.q, dw, a, dy, N, N);
            pack_act_f16(c.q, dx, K, M, K, a);
            return gemm_f16<4, 2>(c.q, dwh, a, dy, N, N);
        };
        const char* names[2] = {"BF16", "FP16"};
        for (int v = 0; v < 2; ++v) {
            run(v).wait();
            double best = 1e30;
            for (int i = 0; i < 3; ++i) {
                auto e = run(v);
                e.wait();
                best = std::min(best, 1e-6 * double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                                    e.get_profiling_info<sycl::info::event_profiling::command_start>()));
            }
            std::vector<float> y(size_t(M) * N);
            c.q.memcpy(y.data(), dy, y.size() * 4).wait();
            double e2 = 0, r2 = 0;
            for (int t : {0, 1, M / 2, M - 1})
                for (int n = 0; n < N; n += 97) {
                    double r = 0;
                    for (int k = 0; k < K; ++k) r += double(x[size_t(t) * K + k]) * fb(w[size_t(n) * K + k]);  // exact FP32 x
                    const double e = y[size_t(t) * N + n] - r;
                    e2 += e * e;
                    r2 += r * r;
                }
            std::printf("gemm_bf16 %-8s M=%5d N=%5d K=%5d: %7.3f ms  %6.1f TFLOPS  rel %.2e\n", names[v], M, N, K, best,
                        2.0 * M * N * K / best * 1e-9, std::sqrt(e2 / r2));
        }
        a.free(c.q);
        sycl::free(dw, c.q);
        sycl::free(dwh, c.q);
        sycl::free(dx, c.q);
        sycl::free(dy, c.q);
    }
}

int main(int argc, char** argv) {
    std::string model, only;
    int gpu = 0;
    Ctx c;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--model" && i + 1 < argc) model = argv[++i];
        else if (s == "--gpu" && i + 1 < argc) gpu = std::stoi(argv[++i]);
        else if (s == "--iters" && i + 1 < argc) c.iters = std::stoi(argv[++i]);
        else if (s == "--only" && i + 1 < argc) only = argv[++i];
        else {
            std::fprintf(stderr, "usage: nemo_kbench --model DIR [--gpu N] [--iters N] [--only bf16|w8|mxfp4|gdp|small|mqa]\n");
            return 2;
        }
    }
    try {
        auto gpus = nemo::enumerate_gpus();
        c.q = sycl::queue(gpus.at(gpu).dev, sycl::property_list{sycl::property::queue::enable_profiling{},
                                                                 sycl::property::queue::in_order{}});
        const auto ck = nemo::open_checkpoint(model);
        if (only.empty() || only == "bf16") {
            for (const char* n : {"layers.0.attention.wq.weight", "layers.0.attention.wk.weight", "layers.0.attention.wo.weight",
                                  "layers.1.ffn.ffn.w2.weight", "layers.5.shared_experts.w1.weight", "output.weight"})
                bench_bf16(c, ck, n);
        }
        if (only.empty() || only == "w8") {
            for (const char* n : {"layers.0.attention.wq.weight", "layers.0.attention.wk.weight", "layers.0.attention.wo.weight",
                                  "layers.1.ffn.ffn.w2.weight", "layers.5.shared_experts.w1.weight", "output.weight"})
                bench_w8(c, ck, n);
        }
        if (only.empty() || only == "mxfp4") {
            const auto cfg = nemo::load_model_config(model + "/params.json");
            const auto cat = nemo::build_catalog(cfg, ck);
            bench_mxfp4(c, ck, cat);
        }
        if (only.empty() || only == "gdp") bench_gdp(c, ck);
        if (only.empty() || only == "small") bench_small(c, ck);
        if (only.empty() || only == "mqa") bench_mqa(c);
        if (only == "gdpscan") bench_gdpscan(c);
        if (only == "vitattn") bench_vitattn(c);
        if (only == "gemmbf16") bench_gemmbf16(c);
        if (only == "gemm")
            for (const char* n : {"layers.0.attention.wk.weight", "layers.5.shared_experts.w1.weight", "layers.5.shared_experts.w2.weight",
                                  "layers.0.attention.wo.weight"})
                bench_gemm(c, ck, n);
        nemo::kernels::report_spills(c.q);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
