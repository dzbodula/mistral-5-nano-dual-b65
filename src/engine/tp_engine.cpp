// Modified 2026 by dzbodula from NemoChonkXe2 (see NOTICE).
#include <level_zero/ze_api.h>
#include "engine/tp_engine.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <utility>

#include "engine/engine.hpp"
#include "engine/mat.hpp"
#include "kernels/expert_fast_esimd.hpp"
#include "kernels/expert_packed_esimd.hpp"
#include "kernels/gdp_decode.hpp"
#include "kernels/gdp_fast_esimd.hpp"
#include "kernels/small_fast_esimd.hpp"
#include "kernels/mxfp4_expert_esimd.hpp"
#include "kernels/small_ops.hpp"
#include "kernels/sparse_mqa_decode.hpp"
#include "kernels/tp_ops.hpp"
#include "kernels/wide_prefill_esimd.hpp"
#include "kernels/wide_attn_esimd.hpp"
#include "kernels/big_regs.hpp"
#include "model/catalog.hpp"
#include "model/gdp_layout.hpp"
#include "model/q8.hpp"
#include "model/safetensors.hpp"
#include "runtime/expert_store.hpp"
#include "runtime/kv_pool.hpp"
#include <sycl/ext/oneapi/backend/level_zero.hpp>

namespace nemo {

namespace {
constexpr int D = 3072;
constexpr int NHG = gdp::kHeads / 2;      // 12 GDP heads per GPU
constexpr int NHA = k::mqa::kHeads / 2;   // 8 attention q heads per GPU
using GL = gdp::Layout<NHG>;
constexpr int kAttnRows = NHA * k::mqa::kD + 2 * k::mqa::kD + k::mqa::kIdxD + k::mqa::kIdxHeads;  // 2692
constexpr int kRed = D + 768;             // 3840: shared partial (3072) | routed latent partial (768)
constexpr int kMaxM = k::tp::kMaxRows;    // 16 (supports linear MTP + up to 12-node Draft Tree!)
// Lets the other card read and write one allocation of this card (nothing else is mapped across).
void share_with_peer(void* p, size_t bytes, sycl::queue& owner, sycl::queue& peer) {
    const auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(owner.get_context());
    const auto dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(peer.get_device());
    const ze_result_t r = zeContextMakeMemoryResident(ctx, dev, p, bytes);
    if (r != ZE_RESULT_SUCCESS) throw std::runtime_error("sharing the mailbox with the other card failed (" + std::to_string(int(r)) + ")");
}

constexpr int kMailSlots = 96;            // >= 72 trunk + 8 MTP all-reduces per graph

float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }
float bf16f(uint16_t v) {
    const uint32_t u = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
std::vector<uint16_t> rows_of(const std::vector<uint16_t>& v, int K, int r0, int nr) {
    return std::vector<uint16_t>(v.begin() + size_t(r0) * K, v.begin() + size_t(r0 + nr) * K);
}
std::vector<uint16_t> cols_of(const std::vector<uint16_t>& v, int N, int K, int c0, int nc) {
    std::vector<uint16_t> o(size_t(N) * nc);
    for (int r = 0; r < N; ++r) std::memcpy(&o[size_t(r) * nc], &v[size_t(r) * K + c0], size_t(nc) * 2);
    return o;
}
template <class T>
std::vector<T> slice(const std::vector<T>& v, size_t a, size_t n) {
    return std::vector<T>(v.begin() + a, v.begin() + a + n);
}
template <class T>
void append(std::vector<T>& a, const std::vector<T>& b) {
    a.insert(a.end(), b.begin(), b.end());
}
double now_ms_tp() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

struct TDev {
    sycl::queue* q = nullptr;
    int g = 0;
    std::vector<void*> allocs;
    uint64_t vram = 0;
    // Trunk activation buffers sized for up to kMaxM rows
    float *S = nullptr, *x = nullptr, *r = nullptr, *h = nullptr, *proj = nullptr, *mix = nullptr, *u = nullptr, *u2 = nullptr,
          *t = nullptr, *gz = nullptr, *yn768 = nullptr, *xn = nullptr, *qi = nullptr, *wi = nullptr, *logits = nullptr;
    float *pHm = nullptr;  // [kMaxM][D] post-norm trunk hidden (saved for MTP carry)
    // MTP buffers (sharded across both GPUs)
    float *mtpH = nullptr;       // [kMaxM][D] pending trunk/MTP hidden
    float *mtpH_tree = nullptr;  // [kMaxM][D] saved tree node hidden states on GPU1
    float *mtpX = nullptr;       // [kMaxM][D] MTP residual
    float *mtp_h = nullptr;      // [4][D] post-norm MTP hidden (up to 4 batched tree rows)
    float *mtp_in = nullptr;     // [kMaxM][D] normed embed (GPU0) or normed H (GPU1)
    float *mtp_logits = nullptr; // [4][draft_vh] draft logits
    sycl::half* eh = nullptr;    // single-token [10*2048] or multi-token fallback
    sycl::half* zVnni = nullptr; // [24*512] even/odd VNNI2 FP16 latent activations for XMX MoE
    sycl::half* hVnni = nullptr; // [kTreeMaxU*64*512] even/odd VNNI2 FP16 expert hiddens for XMX MoE
    int32_t *ids = nullptr, *epoch = nullptr;
    int32_t *tree_parent = nullptr, *tree_base = nullptr, *path_dev = nullptr, *mtp_gather = nullptr;
    uint32_t *tree_mask = nullptr;
    float *gw = nullptr;
    const uint8_t** slots = nullptr;
    // Deduplicated multi-token half-expert scratch (supports up to M=16 tokens!)
    const uint8_t** uSlots = nullptr;
    float* uG = nullptr;
    uint32_t* uMask = nullptr;
    int32_t* uN = nullptr;
    sycl::half *zPk = nullptr, *hPk = nullptr;  // packed-expert activations (expert_packed_esimd.hpp)
    float* samp_delta = nullptr;
    int32_t* gdp_apply = nullptr;               // tokens of the previous step to replay into the GDP state
    int32_t* uN10 = nullptr;                    // constant: experts per token
    uint32_t* mask1 = nullptr;                  // constant: every expert used by row 0
    float* yPart = nullptr;
    k::ActQ8 aq{}, aq2{};  // aq2: the router's input, made together with the mixer's
    uint64_t* argmax_part = nullptr;  // [kMaxM * 256] (supports top-2 reduction!)
    std::unique_ptr<k::MqaScratch> mqs;
    KvPool kv;   // replicated KV: 8 trunk attention layers (+ 1 MTP attention layer when mtp > 0)
    KvSeq kvseq;
    int kv_layers = 0;
    // Fast P2P / host self-flagging mailbox: [kMailSlots][kMaxM][kMaxReduce] uint32_t
    uint32_t* mail_inbox = nullptr;
    bool mail_is_p2p = false;
    // Legacy host-pinned all-reduce (for --tp-wire legacy A/B)
    float* red_host = nullptr;
    int32_t* flag = nullptr;

    template <class T>
    T* dev(size_t n) {
        T* p = sycl::malloc_device<T>(n, *q);
        if (!p) throw std::runtime_error("device OOM on GPU" + std::to_string(g) + " (" + std::to_string((n * sizeof(T)) >> 20) + " MiB)");
        allocs.push_back(p);
        vram += n * sizeof(T);
        return p;
    }
    template <class T>
    T* host(size_t n) {
        T* p = sycl::malloc_host<T>(n, *q);
        if (!p) throw std::runtime_error("host OOM");
        allocs.push_back(p);
        return p;
    }
    template <class T>
    T* upload(const std::vector<T>& v) {
        T* d = dev<T>(v.size());
        q->memcpy(d, v.data(), v.size() * sizeof(T)).wait();
        return d;
    }
    Mat mat_s4(const std::vector<uint16_t>& v, int N, int K) {
        Mat m;
        m.N = N;
        m.K = K;
        auto qm = q8::quantize_bf16_w4(v.data(), N, K);
        for (auto& b : qm.q4) b ^= 0x88;  // offset 8 -> two's complement
        const int Np = k::scales_pad(N);
        uint8_t* dq = dev<uint8_t>(size_t(Np) * (K / 2));
        const auto dt = k::transpose_scales(qm.d.data(), N, K);
        uint16_t* ddt = dev<uint16_t>(dt.size());
        if (Np > N) q->memset(dq + size_t(N) * (K / 2), 0, size_t(Np - N) * (K / 2));
        q->memcpy(dq, qm.q4.data(), qm.q4.size());
        q->memcpy(ddt, dt.data(), dt.size() * 2).wait();
        m.s4 = dq;
        m.dT = ddt;
        return m;
    }
    Mat mat(const std::vector<uint16_t>& v, int N, int K, bool w8, bool w4 = false) {
        Mat m;
        m.N = N;
        m.K = K;
        if (w4) {
            const auto qm = q8::quantize_bf16_w4(v.data(), N, K);
            const int Np = k::scales_pad(N);
            uint8_t* dq = dev<uint8_t>(size_t(Np) * (K / 2));
            uint16_t* dd = dev<uint16_t>(qm.d.size());
            const auto dt_host = k::transpose_scales(qm.d.data(), N, K);
            uint16_t* ddt = dev<uint16_t>(dt_host.size());
            q->memcpy(dq, qm.q4.data(), qm.q4.size());
            if (Np > N) q->memset(dq + size_t(N) * (K / 2), 0x88, size_t(Np - N) * (K / 2));
            q->memcpy(dd, qm.d.data(), qm.d.size() * 2);
            q->memcpy(ddt, dt_host.data(), dt_host.size() * 2).wait();
            m.q4 = dq;
            m.d = dd;
            m.dT = ddt;
            return m;
        }
        if (!w8) {
            m.bf16 = upload(v);
            return m;
        }
        const auto qm = q8::quantize_bf16(v.data(), N, K);
        const int Np = k::scales_pad(N);
        int8_t* dq = dev<int8_t>(size_t(Np) * K);
        uint16_t* dd = dev<uint16_t>(qm.d.size());
        const auto dt_host = k::transpose_scales(qm.d.data(), N, K);
        uint16_t* ddt = dev<uint16_t>(dt_host.size());
        q->memcpy(dq, qm.qs.data(), qm.qs.size());
        if (Np > N) q->memset(dq + size_t(N) * K, 0, size_t(Np - N) * K);
        q->memcpy(dd, qm.d.data(), qm.d.size() * 2);
        q->memcpy(ddt, dt_host.data(), dt_host.size() * 2).wait();
        m.qs = dq;
        m.d = dd;
        m.dT = ddt;
        return m;
    }
    ~TDev() {
        if (!q) return;
        q->wait();
        if (mqs) mqs->free(*q);
        aq.free(*q);
        aq2.free(*q);
        for (void* p : allocs) sycl::free(p, *q);
    }
};

// Buffers of one card for reading a prompt in chunks of up to P rows (kernels/wide_prefill_esimd.hpp).
struct WBuf {
    static constexpr int WA = 64;  // rows per attention pass
    int P = 0;
    float *S = nullptr, *x = nullptr, *proj = nullptr, *mix = nullptr, *u = nullptr, *u2 = nullptr, *t = nullptr, *gz = nullptr, *xn = nullptr, *qi = nullptr, *wi = nullptr;
    int32_t* nrow = nullptr;
    k::ActQ8 aq{}, aq2{};
    k::WideMoe moe;
    k::WideGdp gdp;
    std::unique_ptr<k::MqaScratch> mqs;
    uint64_t bytes = 0;
    void init(TDev& d, int rows, int ctx, int E, int hmax) {
        P = rows;
        const uint64_t v0 = d.vram;
        const size_t n = size_t(rows), np = size_t((rows + k::kWidePad - 1) / k::kWidePad * k::kWidePad);
        S = d.dev<float>(n * 3 * D);
        x = d.dev<float>(n * D);
        proj = d.dev<float>(n * std::max(GL::kProjRows, kAttnRows));
        mix = d.dev<float>(n * NHA * k::mqa::kD);
        u = d.dev<float>(n * kRed);
        u2 = d.dev<float>(n * D);
        t = d.dev<float>(n * size_t(hmax));
        gz = d.dev<float>(n * 1280);
        xn = d.dev<float>(n * D);
        qi = d.dev<float>(n * 512);
        wi = d.dev<float>(n * 4);
        nrow = d.dev<int32_t>(n);
        auto act = [&](k::ActQ8& a, int K) {
            a.q = d.dev<int8_t>(np * size_t(K));
            a.s = d.dev<float>(np * size_t(K / 32));
        };
        act(aq, std::max(hmax, D));
        act(aq2, D);
        moe.J = k::WideMoe::jobs(rows, E);
        moe.slice = 208;
        moe.ids = d.dev<int32_t>(n * 16);
        moe.gw = d.dev<float>(n * 16);
        moe.n = d.dev<int32_t>(16);
        moe.tok = d.dev<int32_t>(size_t(moe.J) * 16);
        moe.pair = d.dev<int32_t>(size_t(moe.J) * 16);
        moe.slot = d.dev<const uint8_t*>(size_t(moe.J));
        moe.zp = d.dev<sycl::half>(size_t(moe.J) * 48 * 256);
        moe.hp = d.dev<sycl::half>(size_t(moe.slice) * 128 * 256);
        moe.yp = d.dev<float>(n * size_t(E) * k::kLatent);
        gdp.P = int(np);
        gdp.qkv = d.dev<float>(size_t(NHG) * np * k::WideGdp::kQkv);
        gdp.sc = d.dev<float>(size_t(NHG) * np * k::WideGdp::kSc);
        gdp.o = d.dev<float>(size_t(NHG) * np * 64);
        mqs = std::make_unique<k::MqaScratch>(k::MqaScratch::alloc(*d.q, ctx, WA, size_t(WA) * ctx));
        d.vram += mqs->bytes();
        bytes = d.vram - v0;
    }
};

struct TBlock {
    BlockSpec spec;
    int moe_ordinal = -1;
    k::ReadCoef attn_read{}, ffn_read{}, moe_read{};
    k::WriteCoef attn_write{}, ffn_write{};
    float *attn_norm = nullptr, *ffn_norm = nullptr, *moe_pre_norm = nullptr;
    Mat gdp_proj, gdp_wo;
    gdp::SmallParams gdp_small{};
    float *gdp_state = nullptr, *gdp_conv = nullptr;
    float *snap_state = nullptr, *snap_conv = nullptr;  // [(kMaxM - 1) * state/conv]
    float *gdp_xlog = nullptr, *gdp_ulog = nullptr;     // replay log of the last step (gdp_fast_esimd.hpp)
    Mat attn_qkvi, attn_wo, idx_wq_b;
    float *idx_qn_w = nullptr, *idx_qn_b = nullptr, *idx_kn_w = nullptr, *idx_kn_b = nullptr;
    int kv_layer = -1;
    Mat ffn_w1, ffn_w2;
    int ffn_hidden = 0;  // this GPU's half
    Mat gate_down, sh_w1, sh_w2, latent_up;
    float *router_bias = nullptr, *routed_norm = nullptr;
    uint8_t* cache_vram = nullptr;
    const uint8_t** slot_table = nullptr;  // [512]: VRAM ptr for e%2==g, nullptr for peer's experts
};

// Routed experts of one block for M rows (packed slots): ids / gates / slots -> y [M][ldy] (768 wide, this GPU's hidden half).
template <class PF>
void routed_packed(sycl::queue& q, TDev& d, int M, int E, const float* z, int ldz, float* y, int ldy, float clamp, PF&& P, bool ready = false) {
    if (M == 1) {
        if (!ready) P("rx pack", k::expert_pack_act<1>(q, z, ldz, 1, d.zPk));
        P("rx up", k::expert_up_pk<1, 1, 2, 2>(q, d.slots, d.uN10, E, d.zPk, d.hPk, clamp));
        P("rx down", k::expert_down_pk<1, 1, 2, 4, 2>(q, d.slots, d.uN10, d.mask1, E, d.hPk, 1, 1, d.yPart));
        P("rx combine", k::expert_combine_m1(q, d.yPart, d.gw, E, y));
        return;
    }
    const int maxU = std::min(k::kTreeMaxU, M * E);
    if (!ready) P("rx dedupe", k::expert_dedupe_tree(q, d.ids, d.gw, d.slots, M, E, d.uSlots, d.uG, d.uMask, d.uN));
    if (M <= 4) {
        if (!ready) P("rx pack", k::expert_pack_act<4>(q, z, ldz, M, d.zPk));
        P("rx up", k::expert_up_pk<4, 1, 2, 1>(q, d.uSlots, d.uN, maxU, d.zPk, d.hPk, clamp));
        P("rx down", k::expert_down_pk<4, 1, 1, 8, 2>(q, d.uSlots, d.uN, d.uMask, maxU, d.hPk, M, k::kTreeTok, d.yPart));
    } else if (M <= 8) {
        if (!ready) P("rx pack", k::expert_pack_act<8>(q, z, ldz, M, d.zPk));
        P("rx up", k::expert_up_pk<8, 1, 2, 2>(q, d.uSlots, d.uN, maxU, d.zPk, d.hPk, clamp));
        P("rx down", k::expert_down_pk<8, 1, 2, 4, 2>(q, d.uSlots, d.uN, d.uMask, maxU, d.hPk, M, k::kTreeTok, d.yPart));
    } else {
        if (!ready) P("rx pack", k::expert_pack_act<16>(q, z, ldz, M, d.zPk));
        P("rx up", k::expert_up_pk<8, 2, 1, 2>(q, d.uSlots, d.uN, maxU, d.zPk, d.hPk, clamp));
        P("rx down", k::expert_down_pk<8, 2, 1, 4, 2>(q, d.uSlots, d.uN, d.uMask, maxU, d.hPk, M, k::kTreeTok, d.yPart));
    }
    P("rx combine", k::expert_combine_fast<10>(q, d.yPart, d.uG, d.uMask, d.uN, M, y, ldy));
}

// Router outputs + distinct experts + packed inputs, for routed_packed(..., ready = true).
sycl::event router_ready(sycl::queue& q, TDev& d, const float* gz, const float* bias, float scale, const uint8_t* const* table, int E, int M) {
    if (E != 10) throw std::runtime_error("tp: the fused router expects 10 experts per token");
    auto go = [&](auto tok) { return k::router_fused<10, decltype(tok)::value>(q, gz, 1280, bias, scale, table, d.ids, d.gw, d.slots, d.uSlots, d.uG, d.uMask, d.uN, d.zPk, M); };
    if (M == 1) return go(std::integral_constant<int, 1>{});
    if (M <= 4) return go(std::integral_constant<int, 4>{});
    if (M <= 8) return go(std::integral_constant<int, 8>{});
    return go(std::integral_constant<int, 16>{});
}

struct TpEngine::Impl {
    ModelConfig cfg;
    Checkpoint ck;
    Catalog cat;
    EngineOptions opt;
    TDev dv[2];
    std::vector<std::unique_ptr<TBlock>> blk[2];
    float readout[3]{};
    float* final_norm[2]{};
    Mat lm[2];       // full target LM head [vocab/2, D]
    Mat lm_screen[2];  // W4 copy of the head: picks the rows the W8 head then decides (lm_fast_esimd.hpp)
    float screen_delta = 0.f;
    // Sampling: the two-pass head hands every row's candidates to the host (cand_*[g]), within *samp_delta of the maximum.
    uint64_t* cand_host[2]{};
    int32_t* cand_n[2]{};
    float* samp_delta = nullptr;
    long scr_n = 0, scr_diff = 0, scr_cand = 0, scr_hist[8] = {};
    double scr_margin = 0;
    void screen_check(int M);
    Mat lm_draft[2]; // lossless fast draft LM head [draft_vh, D] (W4-g32 or W8)
    int draft_vocab = 0;
    // Sharded MTP block (1 block: attention + shortcut MoE)
    std::unique_ptr<TBlock> mtp[2];
    Mat mtp_linear_half[2];  // GPU0: cols [0..D) (embed), GPU1: cols [D..2D) (hidden)
    float* mtp_norm_in[2]{}; // GPU0: mtp_norm_e, GPU1: mtp_norm_h
    float* mtp_norm[2]{};    // post-MTP norm (replicated)
    bool has_mtp = false;
    bool use_mail = true;
    bool use_bf16_wire = true;
    bool use_xmx_mt = true;
    bool use_dedup_mt = true;
    bool use_xmx_moe = true;

    uint16_t* embed_host = nullptr;
    int32_t *tok_host = nullptr, *n_host = nullptr, *epoch_host = nullptr, *err_host = nullptr;
    int32_t *mtp_tok_host = nullptr, *mtp_n_host = nullptr;
    int32_t *tree_parent_host = nullptr, *tree_base_host = nullptr, *path_host = nullptr, *mtp_gather_host = nullptr;
    uint32_t *tree_mask_host = nullptr, *mtp_tree_mask_host = nullptr;
    uint64_t* key_host = nullptr;      // [2][32] (up to kMaxM keys per GPU)
    uint64_t* mtp_key_host = nullptr;  // [2][16] (up to 4 rows x top-2 keys per GPU)
    int pos = 0, epoch = 0;
    int32_t* apply_host = nullptr;
    int gdp_pending = 0;  // tokens of the last trunk step that stay (all of them unless a draft was rejected)
    double coverage = 0;
    long timeouts = 0;

    // MTP speculative state
    int pend_p0 = 0, pend_m = 0;
    std::vector<int32_t> pend_tok;
    std::vector<int32_t> hist;  // token history for lossless N-gram suffix copy lookup
    SpecStats spec{};
    double spec_p[8] = {0.75, 0.65, 0.55, 0.45, 0.35, 0.3, 0.25, 0.2};
    double spec_cost[8] = {};
    std::vector<int32_t> last_round;
    const TpPick* pick = nullptr;  // set during a sampled round
    int32_t ban = -1;              // token the output head may not choose
    float* mtp_sum_host = nullptr;  // [2] sum of exp(logit - max) per card
    uint64_t* mtp_cand_host = nullptr;  // [2][kMaxDraftCand] close runners-up of the last draft
    int32_t* mtp_candn_host = nullptr;  // [2]
    std::vector<std::pair<int32_t, float>> draft_q;  // the last draft step: tokens and the drafter's probabilities, the best first
    size_t mail_cap = 0;            // words in each mailbox
    // Rows per prompt chunk. 2,048 is the most the kernels can group (a work-group of large-register threads holds 64) and the fastest measured.
    int wide_rows() const { const int P = std::getenv("M5_WIDE") ? std::atoi(std::getenv("M5_WIDE")) : 2048; return std::clamp(P, 0, std::min(opt.ctx, 2048)); }
    int copy_min = 3;               // sampled answers: draft by copying what followed the last time these many tokens appeared (0 = off)
    static constexpr int kCopyMax = 11;
    bool find_copy(int min_len, size_t& at, int& len) const;
    double t_record = 0;            // recording graphs, ms
    int n_record = 0;
    float couple_alpha = 0.f;       // sampled answers: drafts are drawn from q^alpha (0 = always the best one)
    std::FILE* couple_log = nullptr;
    float draft_p = 0.f;            // softmax probability of the last draft
    // Depth from the drafter's confidence: go on while the product of the probabilities so far is >= keep, verify only the drafts whose product is >= send.
    float conf_keep = 0.5f, conf_send = 0.35f;
    double t_verify[17] = {}, t_draft = 0;
    long n_verify[17] = {}, n_draft = 0;
    std::FILE* conf_log = nullptr;

    using ExecGraph = sycl::ext::oneapi::experimental::command_graph<sycl::ext::oneapi::experimental::graph_state::executable>;
    // Key: (M, ngrid, save_snap)
    std::map<std::tuple<int, int, int>, std::vector<ExecGraph>> graphs;
    // Key: (M, ngrid, logits) for MTP forward
    std::map<std::tuple<int, int, int>, std::vector<ExecGraph>> mtp_graphs;

    std::map<std::string, std::pair<double, size_t>> prof;
    int prof_steps = 0;
    // Prompt reading in large chunks
    WBuf wb[2];
    int32_t* wide_tok = nullptr;  // [ctx + 1] host: the prompt being read
    int wide_seq = 0;             // all-reduces so far (both cards walk the mailbox ring in step)
    int wide_min = 24;            // fewer rows than this go through the small steps
    std::function<bool()> between;  // called between chunks; false stops reading
    void flush_gdp();
    // Saved recurrent states along the current conversation, in pinned host memory (the attention cache itself is kept by position)
    struct Ckpt { int pos; int slot; };
    static constexpr int kCkpts = 16;     // per conversation
    static constexpr int kCkptSlots = 32; // in all: ~125 MB of main memory each
    static constexpr int kSaved = 24;
    std::vector<Ckpt> ckpts;            // ascending positions, all on the path hist[0 .. pos)
    std::vector<std::array<float*, 2>> ck_mem;
    std::vector<int> ck_free, ck_ref;   // free slots; conversations holding each slot
    std::vector<int> cuts;              // positions of the prompt where a state is wanted
    int ck_timeouts = 0;
    void save_ckpt();
    void drop_ckpts(int after);         // forget the states at positions > after
    // Other conversations, least recently used first. Their pages stay in the cache pool (shared, counted, never written while shared) until the
    // current conversation needs the room.
    struct Conv {
        std::array<std::vector<int32_t>, 2> pages;
        std::vector<int32_t> hist;
        std::vector<Ckpt> ckpts;
    };
    std::vector<Conv> saved;
    void ck_unref(int slot);
    void drop_saved(size_t i);
    void stash();                       // keeps the current conversation in saved
    void clear_current();
    void own_tail();                    // the page pos lies in becomes this conversation's own
    void kv_ensure(int g, int rows);    // makes room by dropping saved conversations
    int submit_wide(int g, const int32_t* toks, int M, int base, int seq, std::vector<std::pair<const char*, sycl::event>>* evs);
    void profile_add(std::vector<std::pair<const char*, sycl::event>>& evs);
    int32_t* un_host = nullptr;  // profile only: unique experts per block of the last step
    double un_sum = 0, un_n = 0;

    std::vector<float> f32(const std::string& name) const {
        const auto& t = ck.at(name);
        const auto raw = read_tensor(ck, name);
        std::vector<float> out(size_t(t.numel()));
        if (t.dtype == DType::BF16) {
            for (size_t i = 0; i < out.size(); ++i) out[i] = bf16f(uint16_t(raw[2 * i] | (raw[2 * i + 1] << 8)));
        } else if (t.dtype == DType::F32) {
            std::memcpy(out.data(), raw.data(), out.size() * 4);
        } else {
            throw std::runtime_error("tp: unsupported dtype for " + name);
        }
        return out;
    }
    std::vector<uint16_t> bf16(const std::string& name) const {
        const auto& t = ck.at(name);
        if (t.dtype != DType::BF16) throw std::runtime_error("expected BF16: " + name);
        std::vector<uint16_t> out(size_t(t.numel()));
        read_tensor(ck, t, out.data());
        return out;
    }
    void load();
    void load_experts_direct();
    void submit_mt(int g, int M, int ngrid, bool save_snap, bool use_tree, bool full_head, std::vector<std::pair<const char*, sycl::event>>* evs);
    void submit_mtp(int g, int M, int ngrid, bool do_logits, bool use_mtp_h, bool top2, bool use_tree,
                    std::vector<std::pair<const char*, sycl::event>>* evs);
    void run_trunk(int M, int base_pos, bool save_snap, bool use_tree, std::vector<float>* last_logits_out, int32_t* out_toks, bool full_head = false);
    void run_mtp_ex(int M, int p0, bool do_logits, bool use_mtp_h, bool top2, bool use_tree, int32_t* top1_out, int32_t* top2_out);
    int32_t run_mtp(int M, int p0, bool do_logits, bool use_mtp_h) {
        int32_t t1 = 0;
        run_mtp_ex(M, p0, do_logits, use_mtp_h, false, false, &t1, nullptr);
        return t1;
    }
    std::vector<int32_t> spec_round_tree(int32_t tn);
    int choose_depth() const;
    std::vector<int32_t> suffix_lookup(int max_d) const;
    int grid_bucket(int n) const {
        if (n <= k::mqa::kTopK) return std::min(k::mqa::kTopK, opt.ctx);
        int b = k::mqa::kTopK;
        while (b < n) b = std::max(b + 2048, (b * 5 / 4 + 2047) / 2048 * 2048);
        return std::min(b, opt.ctx);
    }
};

void TpEngine::Impl::load() {
    const auto L = [](int i, const std::string& rest) { return "layers." + std::to_string(i) + "." + rest; };
    auto read_coef = [&](const std::string& prefix) {
        const auto v = f32(prefix + ".read_logit");
        k::ReadCoef c{};
        for (int j = 0; j < 3; ++j) c.w[j] = sigm(v[j]);
        return c;
    };
    auto write_coef = [&](const std::string& prefix) {
        const auto w = f32(prefix + ".writer.write_logit");
        const auto r = f32(prefix + ".writer.discount.retention_logit");
        k::WriteCoef c{};
        for (int j = 0; j < 3; ++j) {
            c.w[j] = 2.f * sigm(w[j]);
            c.gamma[j] = 1.f - cfg.retention_max_forget * sigm(-r[j]);
        }
        return c;
    };
    const bool w8 = opt.w8;
    const bool w4_ffn = opt.tp_w4_ffn;
    const bool w4_lm = opt.tp_w4_lm;
    const bool w4_dense = opt.tp_w4_dense;
    int moe_ord = 0;
    for (const auto& spec : cfg.blocks) {
        const int mi = spec.mixer_sublayer;
        std::vector<uint16_t> gq, gk, gv, gb, gd, gg, gwo;
        std::vector<float> cq, ck_, cv, alog, dtb, onorm;
        std::vector<uint16_t> aq, ak, av, aik, aiw, awo, aqb;
        if (spec.mixer == MixerKind::GDP) {
            gq = bf16(L(mi, "attention.wq.weight"));
            gk = bf16(L(mi, "attention.wk.weight"));
            gv = bf16(L(mi, "attention.wv.weight"));
            gb = bf16(L(mi, "attention.w_beta.weight"));
            gd = bf16(L(mi, "attention.w_decay.weight"));
            gg = bf16(L(mi, "attention.wo_gate.weight"));
            gwo = bf16(L(mi, "attention.wo.weight"));
            cq = f32(L(mi, "attention.q_conv1d.weight"));
            ck_ = f32(L(mi, "attention.k_conv1d.weight"));
            cv = f32(L(mi, "attention.v_conv1d.weight"));
            alog = f32(L(mi, "attention.decay.A_log"));
            dtb = f32(L(mi, "attention.decay.dt_bias"));
            onorm = f32(L(mi, "attention.o_norm.weight"));
        } else {
            aq = bf16(L(mi, "attention.wq.weight"));
            ak = bf16(L(mi, "attention.wk.weight"));
            av = bf16(L(mi, "attention.wv.weight"));
            aik = bf16(L(mi, "attention.indexer.wk.weight"));
            aiw = bf16(L(mi, "attention.indexer.weights_proj.weight"));
            awo = bf16(L(mi, "attention.wo.weight"));
            aqb = bf16(L(mi, "attention.indexer.wq_b.weight"));
        }
        const bool moe = spec.ffn == FfnKind::ShortcutMoE;
        const int fi = spec.ffn == FfnKind::Dense ? spec.ffn_sublayer : mi;
        std::vector<uint16_t> f1, f2, gate_down, lat_up;
        int H = 0;
        if (spec.ffn == FfnKind::Dense) {
            f1 = bf16(L(fi, "ffn.ffn.w1.weight"));
            f2 = bf16(L(fi, "ffn.ffn.w2.weight"));
            H = int(ck.at(L(fi, "ffn.ffn.w1.weight")).shape[0]);
        } else if (moe) {
            f1 = bf16(L(mi, "shared_experts.w1.weight"));
            f2 = bf16(L(mi, "shared_experts.w2.weight"));
            H = 4096;
            gate_down = bf16(L(mi, "gate.weight"));
            append(gate_down, bf16(L(mi, "routed_expert_down_proj.weight")));
            lat_up = bf16(L(mi, "routed_expert_up_proj.weight"));
        }
        const int ord = moe ? moe_ord++ : -1;
        for (int g = 0; g < 2; ++g) {
            TDev& d = dv[g];
            auto b = std::make_unique<TBlock>();
            b->spec = spec;
            b->moe_ordinal = ord;
            b->attn_read = read_coef(L(mi, "attention_connection.reader"));
            b->attn_write = write_coef(L(mi, "attention_connection"));
            b->attn_norm = d.upload(f32(L(mi, "attention_norm.weight")));
            if (spec.mixer == MixerKind::GDP) {
                const int h0 = g * NHG;
                std::vector<uint16_t> pr = rows_of(gq, D, h0 * gdp::kDk, GL::kQ);
                append(pr, rows_of(gk, D, h0 * gdp::kSteps * gdp::kDk, GL::kK));
                append(pr, rows_of(gv, D, h0 * gdp::kSteps * gdp::kDv, GL::kV));
                append(pr, rows_of(gb, D, h0 * gdp::kSteps, GL::kBeta));
                append(pr, rows_of(gd, D, h0, GL::kDecay));
                append(pr, rows_of(gg, D, h0 * gdp::kDv, GL::kGate));
                b->gdp_proj = d.mat(pr, GL::kProjRows, D, w8, w4_dense);
                b->gdp_wo = d.mat(cols_of(gwo, D, gdp::kGate, h0 * gdp::kDv, GL::kGate), D, GL::kGate, w8, w4_dense);
                std::vector<float> conv = slice(cq, size_t(h0) * gdp::kDk * gdp::kConv, size_t(GL::kQ) * gdp::kConv);
                append(conv, slice(ck_, size_t(h0) * gdp::kSteps * gdp::kDk * gdp::kConv, size_t(GL::kK) * gdp::kConv));
                append(conv, slice(cv, size_t(h0) * gdp::kSteps * gdp::kDv * gdp::kConv, size_t(GL::kV) * gdp::kConv));
                b->gdp_small.conv_w = d.upload(conv);
                b->gdp_small.a_log = d.upload(slice(alog, h0, NHG));
                b->gdp_small.dt_bias = d.upload(slice(dtb, h0, NHG));
                b->gdp_small.o_norm = d.upload(slice(onorm, size_t(h0) * gdp::kDv, GL::kGate));
                b->gdp_state = d.dev<float>(GL::kStateFloats);
                b->gdp_conv = m5_fast() ? nullptr : d.dev<float>(GL::kConvStateFloats);
                if (m5_fast()) {
                    b->gdp_xlog = d.dev<float>(k::gdp_xlog_floats<NHG>());
                    b->gdp_ulog = d.dev<float>(k::gdp_ulog_floats<NHG>());
                } else if (has_mtp) {
                    b->snap_state = d.dev<float>(size_t(kMaxM) * GL::kStateFloats);
                    b->snap_conv = d.dev<float>(size_t(kMaxM) * GL::kConvStateFloats);
                }
            } else {
                std::vector<uint16_t> pr = rows_of(aq, D, g * NHA * k::mqa::kD, NHA * k::mqa::kD);
                append(pr, ak);
                append(pr, av);
                append(pr, aik);
                append(pr, aiw);
                b->attn_qkvi = d.mat(pr, kAttnRows, D, w8, false);
                b->attn_wo = d.mat(cols_of(awo, D, 4096, g * NHA * k::mqa::kD, NHA * k::mqa::kD), D, NHA * k::mqa::kD, w8, false);
                b->idx_wq_b = d.mat(aqb, 512, D, w8, false);
                b->idx_qn_w = d.upload(f32(L(mi, "attention.indexer.q_input_norm.weight")));
                b->idx_qn_b = d.upload(f32(L(mi, "attention.indexer.q_input_norm.bias")));
                b->idx_kn_w = d.upload(f32(L(mi, "attention.indexer.k_norm.weight")));
                b->idx_kn_b = d.upload(f32(L(mi, "attention.indexer.k_norm.bias")));
                b->kv_layer = d.kv_layers++;
            }
            if (spec.ffn != FfnKind::None) {
                b->ffn_read = read_coef(L(fi, "ffn_connection.reader"));
                b->ffn_write = write_coef(L(fi, "ffn_connection"));
                b->ffn_norm = d.upload(f32(L(fi, "ffn_norm.weight")));
                const int hh = H / 2;
                const bool use_w4 = w4_ffn || w4_dense;
                Mat w1 = d.mat(rows_of(f1, D, g * hh, hh), hh, D, w8, use_w4);
                Mat w2 = d.mat(cols_of(f2, D, H, g * hh, hh), D, hh, w8, use_w4);
                if (moe) {
                    b->sh_w1 = w1;
                    b->sh_w2 = w2;
                    b->moe_read = read_coef(L(mi, "shortcut_moe_reader"));
                    b->moe_pre_norm = d.upload(f32(L(mi, "shortcut_moe_pre_norm.weight")));
                    b->gate_down = d.mat(gate_down, 512 + 768, D, opt.tp_w8_router, false);
                    b->router_bias = d.upload(f32(L(mi, "router_biases")));
                    b->routed_norm = d.upload(f32(L(mi, "routed_expert_norm.weight")));
                    b->latent_up = d.mat(lat_up, D, 768, opt.tp_w8_router, false);
                } else {
                    b->ffn_w1 = w1;
                    b->ffn_w2 = w2;
                }
                b->ffn_hidden = hh;
            }
            blk[g].push_back(std::move(b));
        }
    }

    // Optional sharded MTP block (1 attention + shortcut MoE layer, 100% resident across 2 GPUs)
    if (has_mtp) {
        const std::string pre = "mtp_layers.0.";
        const auto aq = bf16(pre + "attention.wq.weight");
        const auto ak = bf16(pre + "attention.wk.weight");
        const auto av = bf16(pre + "attention.wv.weight");
        const auto aik = bf16(pre + "attention.indexer.wk.weight");
        const auto aiw = bf16(pre + "attention.indexer.weights_proj.weight");
        const auto awo = bf16(pre + "attention.wo.weight");
        const auto aqb = bf16(pre + "attention.indexer.wq_b.weight");
        const auto f1 = bf16(pre + "shared_experts.w1.weight");
        const auto f2 = bf16(pre + "shared_experts.w2.weight");
        auto gate_down = bf16(pre + "gate.weight");
        append(gate_down, bf16(pre + "routed_expert_down_proj.weight"));
        const auto lat_up = bf16(pre + "routed_expert_up_proj.weight");
        const auto ml = bf16("mtp_linear.weight");  // [D, 2*D]
        const auto ne = f32("mtp_norm_e.weight");
        const auto nh = f32("mtp_norm_h.weight");
        const auto mn = f32("mtp_norm.weight");
        for (int g = 0; g < 2; ++g) {
            TDev& d = dv[g];
            auto b = std::make_unique<TBlock>();
            b->spec.mixer = MixerKind::Attention;
            b->spec.ffn = FfnKind::ShortcutMoE;
            b->moe_ordinal = int(cat.experts.size());  // ordinal 28 = MTP experts
            b->attn_norm = d.upload(f32(pre + "attention_norm.weight"));
            b->ffn_norm = d.upload(f32(pre + "ffn_norm.weight"));
            b->moe_pre_norm = d.upload(f32(pre + "shortcut_moe_pre_norm.weight"));
            std::vector<uint16_t> pr = rows_of(aq, D, g * NHA * k::mqa::kD, NHA * k::mqa::kD);
            append(pr, ak);
            append(pr, av);
            append(pr, aik);
            append(pr, aiw);
            b->attn_qkvi = d.mat(pr, kAttnRows, D, true, false);
            b->attn_wo = d.mat(cols_of(awo, D, 4096, g * NHA * k::mqa::kD, NHA * k::mqa::kD), D, NHA * k::mqa::kD, true, false);
            b->idx_wq_b = d.mat(aqb, 512, D, true, false);
            b->idx_qn_w = d.upload(f32(pre + "attention.indexer.q_input_norm.weight"));
            b->idx_qn_b = d.upload(f32(pre + "attention.indexer.q_input_norm.bias"));
            b->idx_kn_w = d.upload(f32(pre + "attention.indexer.k_norm.weight"));
            b->idx_kn_b = d.upload(f32(pre + "attention.indexer.k_norm.bias"));
            b->kv_layer = d.kv_layers++;
            const int hh = 2048;
            b->sh_w1 = d.mat(rows_of(f1, D, g * hh, hh), hh, D, true, false);
            b->sh_w2 = d.mat(cols_of(f2, D, 4096, g * hh, hh), D, hh, true, false);
            b->ffn_hidden = hh;
            b->gate_down = d.mat(gate_down, 512 + 768, D, true, false);
            b->router_bias = d.upload(f32(pre + "router_biases"));
            b->routed_norm = d.upload(f32(pre + "routed_expert_norm.weight"));
            b->latent_up = d.mat(lat_up, D, 768, true, false);
            mtp[g] = std::move(b);
            // GPU0 handles embed half [0..D), GPU1 handles hidden half [D..2D)
            mtp_linear_half[g] = d.mat(cols_of(ml, D, 2 * D, g * D, D), D, D, true, false);
            mtp_norm_in[g] = d.upload(g == 0 ? ne : nh);
            mtp_norm[g] = d.upload(mn);
        }
    }

    {
        const auto v = f32("wide_residual_readout.read_logit");
        for (int j = 0; j < 3; ++j) readout[j] = sigm(v[j]);
    }
    const auto lmw = bf16("output.weight");
    const int vh = cfg.vocab / 2;
    draft_vocab = (has_mtp && opt.draft_vocab > 0) ? std::min(cfg.vocab, (opt.draft_vocab / 256) * 256) : 0;
    const int dvh = draft_vocab / 2;
    for (int g = 0; g < 2; ++g) {
        TDev& d = dv[g];
        final_norm[g] = d.upload(f32("norm.weight"));
        lm[g] = d.mat(rows_of(lmw, D, g * vh, vh), vh, D, w8, w4_lm);
        if (draft_vocab > 0) {
            // Lossless fast W4-g32 draft head over the top draft_vocab Tekken tokens (split 50/50 across GPUs)
            const auto rows = rows_of(lmw, D, g * dvh, dvh);
            lm_draft[g] = m5_fast() ? d.mat_s4(rows, dvh, D) : d.mat(rows, dvh, D, false, true);
        }
        if (m5_fast() && lm[g].qs && std::getenv("M5_FULL_HEAD") == nullptr) {
            lm_screen[g] = d.mat_s4(rows_of(lmw, D, g * vh, vh), vh, D);
            screen_delta = std::getenv("M5_DELTA") ? float(std::atof(std::getenv("M5_DELTA"))) : 2.f;
        }
        int hmax = 4096;
        for (auto& b : blk[g]) hmax = std::max(hmax, b->ffn_hidden);
        d.S = d.dev<float>(size_t(kMaxM) * 3 * D);
        d.x = d.dev<float>(size_t(kMaxM) * D);
        d.r = d.dev<float>(size_t(kMaxM) * D);
        d.h = d.dev<float>(size_t(kMaxM) * D);
        d.proj = d.dev<float>(size_t(kMaxM) * std::max(GL::kProjRows, kAttnRows));
        d.mix = d.dev<float>(size_t(kMaxM) * 4096);
        d.u = d.dev<float>(size_t(kMaxM) * kRed);
        d.u2 = d.dev<float>(size_t(kMaxM) * D);
        d.t = d.dev<float>(size_t(kMaxM) * size_t(hmax));
        d.gz = d.dev<float>(size_t(kMaxM) * (512 + 768));
        d.yn768 = d.dev<float>(size_t(kMaxM) * 768);
        d.xn = d.dev<float>(size_t(kMaxM) * D);
        d.qi = d.dev<float>(size_t(kMaxM) * 512);
        d.wi = d.dev<float>(size_t(kMaxM) * 4);
        d.pHm = d.dev<float>(size_t(kMaxM) * D);
        if (has_mtp) {
            d.mtpH = d.dev<float>(size_t(kMaxM) * D);
            d.mtpH_tree = d.dev<float>(size_t(kMaxM) * D);
            d.mtpX = d.dev<float>(size_t(kMaxM) * D);
            d.mtp_h = d.dev<float>(size_t(4) * D);
            d.mtp_in = d.dev<float>(size_t(kMaxM) * D);
            if (dvh > 0) d.mtp_logits = d.dev<float>(size_t(4) * size_t(dvh));
        }
        d.eh = d.dev<sycl::half>(size_t(k::kMtMaxU) * k::kMtTok * k::kHalfHidden);
        d.zVnni = d.dev<sycl::half>(24 * 512);
        d.hVnni = d.dev<sycl::half>(size_t(k::kTreeMaxU) * 64 * 512);
        d.ids = d.dev<int32_t>(size_t(kMaxM) * 16);
        d.zPk = d.dev<sycl::half>(48 * 16 * 16);
        d.hPk = d.dev<sycl::half>(size_t(k::kTreeMaxU) * 128 * 16 * 16);
        d.uN10 = d.dev<int32_t>(16);
        d.gdp_apply = d.dev<int32_t>(16);
        d.samp_delta = d.dev<float>(16);
        d.mask1 = d.dev<uint32_t>(k::kTreeMaxU);
        d.q->fill(d.uN10, int32_t(cfg.experts_per_tok), 16);
        d.q->fill(d.mask1, 1u, k::kTreeMaxU).wait();
        d.tree_parent = d.dev<int32_t>(16);
        d.tree_mask = d.dev<uint32_t>(16);
        d.tree_base = d.dev<int32_t>(4);
        d.path_dev = d.dev<int32_t>(16);
        d.mtp_gather = d.dev<int32_t>(16);
        d.gw = d.dev<float>(size_t(kMaxM) * 16);
        d.slots = d.dev<const uint8_t*>(size_t(kMaxM) * 16);
        d.uSlots = d.dev<const uint8_t*>(k::kTreeMaxU);
        d.uG = d.dev<float>(size_t(k::kTreeMaxU) * k::kTreeTok);
        d.uMask = d.dev<uint32_t>(k::kTreeMaxU);
        d.uN = d.dev<int32_t>(16);
        d.yPart = d.dev<float>(size_t(k::kTreeMaxU) * k::kTreeTok * k::kLatent);
        d.aq = k::ActQ8::alloc(*d.q, 16, hmax);
        d.aq2 = k::ActQ8::alloc(*d.q, 16, D);
        d.epoch = d.dev<int32_t>(16);
        d.q->memset(d.epoch, 0, 64);
        d.argmax_part = d.dev<uint64_t>(size_t(kMaxM) * 256);
        d.logits = d.dev<float>(size_t(kMaxM) * size_t(vh));
        d.mqs = std::make_unique<k::MqaScratch>(k::MqaScratch::alloc(*d.q, opt.ctx, kMaxM, size_t(kMaxM) * opt.ctx));

        // P2P / host self-flagging mailbox
        // room for four prompt-chunk exchanges, whatever the chunk size
        const size_t mail_words = mail_cap = std::max(size_t(kMailSlots) * kMaxM * k::tp::kMaxReduce, size_t(4) * size_t(wide_rows()) * kRed / 2);
        if (d.mail_is_p2p) {
            d.mail_inbox = d.dev<uint32_t>(mail_words);
            share_with_peer(d.mail_inbox, mail_words * sizeof(uint32_t), *d.q, *dv[&d == &dv[0] ? 1 : 0].q);
        } else {
            d.mail_inbox = d.host<uint32_t>(mail_words);
        }
        d.q->fill(d.mail_inbox, k::tp::kMailEmpty, mail_words).wait();

        if (!use_mail) {
            d.red_host = d.host<float>(size_t(k::tp::kMaxCalls) * k::tp::kMaxReduce);
            d.flag = d.host<int32_t>(16);
            std::memset(d.flag, 0, 64);
        }

        d.kv.init(*d.q, d.kv_layers, (opt.ctx + k::KvView::kPage - 1) / k::KvView::kPage);
        d.vram += d.kv.bytes();
        d.kvseq.init(*d.q, opt.ctx);
    }
    {
        const auto& t = ck.at("tok_embeddings.weight");
        embed_host = dv[0].host<uint16_t>(size_t(t.numel()));
        read_tensor(ck, t, embed_host);
    }
    {
        const int P = wide_rows();
        const bool ok = m5_fast() && w8 && opt.tp_w8_router && !w4_ffn && !w4_dense && use_mail && dv[0].mail_is_p2p && cfg.experts_per_tok == 10;
        if (P >= 32 && ok) {
            for (int g = 0; g < 2; ++g) {
                int hmax = 4096;
                for (auto& bp : blk[g]) hmax = std::max(hmax, bp->ffn_hidden);
                wb[g].init(dv[g], std::min(P, opt.ctx), opt.ctx, cfg.experts_per_tok, hmax);
            }
            wide_tok = dv[0].host<int32_t>(size_t(opt.ctx) + 1);
            if (std::getenv("M5_WIDE_MIN")) wide_min = std::max(3, std::atoi(std::getenv("M5_WIDE_MIN")));
            if (opt.verbose) std::fprintf(stderr, "[tp] prompt chunks of %d rows, %.0f MB of buffers per card\n", wb[0].P, wb[0].bytes / 1e6);
        }
    }
    tok_host = dv[0].host<int32_t>(16);
    n_host = dv[0].host<int32_t>(16);
    apply_host = dv[0].host<int32_t>(16);
    epoch_host = dv[0].host<int32_t>(16);
    err_host = dv[0].host<int32_t>(16);
    mtp_tok_host = dv[0].host<int32_t>(16);
    mtp_n_host = dv[0].host<int32_t>(16);
    tree_parent_host = dv[0].host<int32_t>(16);
    tree_base_host = dv[0].host<int32_t>(16);
    path_host = dv[0].host<int32_t>(16);
    mtp_gather_host = dv[0].host<int32_t>(16);
    tree_mask_host = dv[0].host<uint32_t>(16);
    mtp_tree_mask_host = dv[0].host<uint32_t>(16);
    key_host = dv[0].host<uint64_t>(64);
    mtp_key_host = dv[0].host<uint64_t>(32);
    mtp_sum_host = dv[0].host<float>(16);
    mtp_cand_host = dv[0].host<uint64_t>(2 * k::kMaxDraftCand);
    mtp_candn_host = dv[0].host<int32_t>(16);
    mtp_candn_host[0] = mtp_candn_host[1] = 0;
    if (const char* e = std::getenv("M5_COPY")) copy_min = std::atoi(e);
    if (const char* e = std::getenv("M5_ALPHA")) couple_alpha = float(std::atof(e));
    if (const char* e = std::getenv("M5_COUPLE_LOG")) couple_log = std::fopen(e, "w");
    samp_delta = dv[0].host<float>(16);
    for (int g = 0; g < 2; ++g) {
        cand_host[g] = dv[0].host<uint64_t>(size_t(kMaxM) * k::kMaxCand);
        cand_n[g] = dv[0].host<int32_t>(kMaxM);
    }
    if (const char* e = std::getenv("M5_KEEP")) conf_keep = float(std::atof(e));
    if (const char* e = std::getenv("M5_SEND")) conf_send = float(std::atof(e));
    if (const char* e = std::getenv("M5_CONF_LOG")) conf_log = std::fopen(e, "w");
    std::memset(err_host, 0, 64);
    if (opt.profile) {
        un_host = dv[0].host<int32_t>(128);
        std::memset(un_host, 0, 512);
    }
}

// Direct-to-VRAM streaming TP2 half-expert loader: reads MXFP4 routed experts from NVMe shards
// and shards each expert 50/50 by hidden dimension (4096 -> 2048 per GPU) into GPU0 and GPU1 VRAM.
// Zero 48 GB pinned host-RAM mirror, AND 0% EP2 binomial load imbalance!
void TpEngine::Impl::load_experts_direct() {
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t full_slot = cat.expert_bytes;
    constexpr uint64_t half_slot = k::kHalfExpertBytes;  // 1,671,168 bytes
    const int n_trunk = int(cat.experts.size());
    const int n_total = n_trunk + (has_mtp && !cat.mtp_experts.empty() ? 1 : 0);

    std::vector<int> fds;
    for (const auto& path : ck.shards) {
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("tp direct loader: cannot open " + path);
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        fds.push_back(fd);
    }

    uint64_t total_bytes = 0;
    uint64_t cached = 0;
    constexpr int kBatch = 16;
    // Raw read buffer (normal host memory) + double-buffered pinned half-expert staging per GPU
    std::vector<uint8_t> raw_buf(size_t(kBatch) * full_slot);
    uint8_t* stage[2][2];
    for (int b = 0; b < 2; ++b)
        for (int g = 0; g < 2; ++g) {
            stage[b][g] = sycl::malloc_host<uint8_t>(size_t(kBatch) * half_slot, *dv[0].q);
            if (!stage[b][g]) throw std::runtime_error("tp direct loader: staging malloc_host failed");
        }

    uint8_t* pack_tmp[2] = {nullptr, nullptr};
    auto load_layer = [&](int l, const std::vector<ExpertRef>& refs, TBlock* b0, TBlock* b1) {
        TBlock* bs[2] = {b0, b1};
        std::vector<const uint8_t*> table[2] = {std::vector<const uint8_t*>(512, nullptr),
                                                std::vector<const uint8_t*>(512, nullptr)};
        for (int g = 0; g < 2; ++g) {
            bs[g]->cache_vram = dv[g].dev<uint8_t>(512ull * half_slot);
            for (int e = 0; e < 512; ++e) {
                table[g][size_t(e)] = bs[g]->cache_vram + size_t(e) * half_slot;
            }
            bs[g]->slot_table = dv[g].dev<const uint8_t*>(512);
            dv[g].q->memcpy(bs[g]->slot_table, table[g].data(), 512 * sizeof(void*));
        }

        sycl::event prev_copy[2][2];
        bool has_prev[2] = {false, false};
        int cur_buf = 0;
        for (int e0 = 0; e0 < 512; e0 += kBatch) {
            const int cnt = std::min(kBatch, 512 - e0);
            if (has_prev[cur_buf]) {
                prev_copy[cur_buf][0].wait();
                prev_copy[cur_buf][1].wait();
            }
            uint8_t* sb0 = stage[cur_buf][0];
            uint8_t* sb1 = stage[cur_buf][1];
            const int nthr = std::min(std::max(1, opt.load_threads), cnt);
            std::atomic<int> next{0};
            std::atomic<bool> failed{false};
            std::vector<std::thread> pool;
            for (int t = 0; t < nthr; ++t) {
                pool.emplace_back([&] {
                    for (int k = next++; k < cnt && !failed; k = next++) {
                        const ExpertRef& er = refs[size_t(e0 + k)];
                        if (!er.contiguous) { failed = true; break; }
                        uint8_t* raw = raw_buf.data() + size_t(k) * full_slot;
                        uint64_t done = 0;
                        while (done < full_slot) {
                            ssize_t r = ::pread(fds[size_t(er.shard)], raw + done, full_slot - done, off_t(er.file_offset + done));
                            if (r <= 0) { failed = true; break; }
                            done += uint64_t(r);
                        }
                        ::posix_fadvise(fds[size_t(er.shard)], off_t(er.file_offset), off_t(full_slot), POSIX_FADV_DONTNEED);
                        if (failed) break;
                        // Shard expert 50/50 into GPU0 (hidden 0..2047) and GPU1 (hidden 2048..4095)
                        uint8_t* d0 = sb0 + size_t(k) * half_slot;
                        uint8_t* d1 = sb1 + size_t(k) * half_slot;
                        // w1: [4096][384] -> two halves of [2048][384] = 786432 bytes
                        std::memcpy(d0 + 0, raw + 0, 786432);
                        std::memcpy(d1 + 0, raw + 786432, 786432);
                        // w1_scale: [4096][24] -> two halves of [2048][24] = 49152 bytes
                        std::memcpy(d0 + 786432, raw + 1572864, 49152);
                        std::memcpy(d1 + 786432, raw + 1572864 + 49152, 49152);
                        // w2: [768][2048] -> per row split [1024] + [1024]
                        for (int r = 0; r < 768; ++r) {
                            const uint8_t* src_row = raw + 1671168 + size_t(r) * 2048;
                            std::memcpy(d0 + 835584 + size_t(r) * 1024, src_row, 1024);
                            std::memcpy(d1 + 835584 + size_t(r) * 1024, src_row + 1024, 1024);
                        }
                        // w2_scale: [768][128] -> per row split [64] + [64]
                        for (int r = 0; r < 768; ++r) {
                            const uint8_t* src_row = raw + 3244032 + size_t(r) * 128;
                            std::memcpy(d0 + 1622016 + size_t(r) * 64, src_row, 64);
                            std::memcpy(d1 + 1622016 + size_t(r) * 64, src_row + 64, 64);
                        }
                    }
                });
            }
            for (auto& th : pool) th.join();
            if (failed) throw std::runtime_error("tp direct loader: pread failed at layer " + std::to_string(l));

            dv[0].q->memcpy(bs[0]->cache_vram + size_t(e0) * half_slot, sb0, size_t(cnt) * half_slot);
            dv[1].q->memcpy(bs[1]->cache_vram + size_t(e0) * half_slot, sb1, size_t(cnt) * half_slot);
            if (l < n_trunk) cached += uint64_t(cnt);
            total_bytes += uint64_t(cnt) * full_slot;

            prev_copy[cur_buf][0] = dv[0].q->ext_oneapi_submit_barrier();
            prev_copy[cur_buf][1] = dv[1].q->ext_oneapi_submit_barrier();
            has_prev[cur_buf] = true;
            cur_buf ^= 1;
        }
        if (m5_fast()) {  // re-order each slot for the packed kernels (same bits, same size)
            constexpr int B = 32;
            for (int g = 0; g < 2; ++g) {
                sycl::queue& q = *dv[g].q;
                if (!pack_tmp[g]) pack_tmp[g] = sycl::malloc_device<uint8_t>(size_t(B) * half_slot, q);
                if (!pack_tmp[g]) throw std::runtime_error("tp: no VRAM for the expert re-order buffer");
                for (int e0 = 0; e0 < 512; e0 += B) {
                    q.memcpy(pack_tmp[g], bs[g]->cache_vram + size_t(e0) * half_slot, size_t(B) * half_slot);
                    for (int e = 0; e < B; ++e) k::expert_pack_slot(q, pack_tmp[g] + size_t(e) * half_slot, bs[g]->cache_vram + size_t(e0 + e) * half_slot);
                }
            }
        }
        dv[0].q->wait();
        dv[1].q->wait();
    };

    for (size_t bi = 0; bi < blk[0].size(); ++bi) {
        if (blk[0][bi]->moe_ordinal < 0) continue;
        const int l = blk[0][bi]->moe_ordinal;
        load_layer(l, cat.experts[size_t(l)], blk[0][bi].get(), blk[1][bi].get());
    }
    if (has_mtp && !cat.mtp_experts.empty()) {
        load_layer(n_trunk, cat.mtp_experts, mtp[0].get(), mtp[1].get());
    }

    for (int b = 0; b < 2; ++b)
        for (int g = 0; g < 2; ++g) sycl::free(stage[b][g], *dv[0].q);
    for (int g = 0; g < 2; ++g)
        if (pack_tmp[g]) sycl::free(pack_tmp[g], *dv[g].q);
    for (int fd : fds) ::close(fd);

    coverage = double(cached) / (double(n_trunk) * 512.0);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (opt.verbose)
        std::fprintf(stderr,
                     "[tp] direct-to-VRAM TP2-sharded %.2f GB (%d layers, %.1f%% trunk + %s MTP, 0%% EP imbalance) in %.1f s (%.2f GB/s) — "
                     "GPU0 %.2f GB, GPU1 %.2f GB VRAM used\n",
                     total_bytes / 1e9, n_total, 100.0 * coverage, has_mtp ? "100%" : "off", secs,
                     total_bytes / (secs * 1e9), dv[0].vram / 1e9, dv[1].vram / 1e9);
}

TpEngine::TpEngine(const std::vector<sycl::queue*>& queues, const std::string& model_dir, const EngineOptions& opt)
    : p_(std::make_unique<Impl>()) {
    Impl& m = *p_;
    if (queues.size() != 2) throw std::runtime_error("--tp needs exactly 2 GPUs");
    for (int g = 0; g < 2; ++g) {
        if (!queues[size_t(g)]->is_in_order()) throw std::runtime_error("TpEngine requires in-order queues");
        m.dv[g].q = queues[size_t(g)];
        m.dv[g].g = g;
    }
    m.opt = opt;
    if (opt.fp8_ref) throw std::runtime_error("--tp does not support --fp8-ref");
    m.cfg = load_model_config(model_dir + "/params.json");
    m.ck = open_checkpoint(model_dir);
    m.cat = build_catalog(m.cfg, m.ck);
    if (m.cfg.vocab % 2) throw std::runtime_error("tp: odd vocab");
    m.has_mtp = opt.mtp > 0 && !m.cat.mtp_experts.empty();
    if (opt.mtp > 7) throw std::runtime_error("--tp --mtp depth is 1..7");
    m.use_mail = (opt.tp_wire != "legacy");
    m.use_bf16_wire = (opt.tp_wire != "fp32");
    m.use_xmx_mt = (std::getenv("NEMO_TP_NO_XMX") == nullptr);
    m.use_dedup_mt = (std::getenv("NEMO_TP_NO_DEDUP") == nullptr);
    m.use_xmx_moe = (std::getenv("NEMO_TP_NO_XMX_MOE") == nullptr);

    // Enable Level Zero P2P peer access when supported (verified on 2x Arc Pro B65!)
    bool p2p = false;
    if (m.use_mail && opt.tp_p2p) {
        auto d0 = queues[0]->get_device();
        auto d1 = queues[1]->get_device();
        if (d0.ext_oneapi_can_access_peer(d1, sycl::ext::oneapi::peer_access::access_supported)) {
            // Only the mailboxes are shared (share_with_peer). enable_peer_access would map every allocation, 57 GB of weights, on the other card
            // too, and beyond ~16 GB per card Linux backs those mappings with main memory (26 GB: the machine ran out on 2026-12-21).
            p2p = true;
        }
    }
    m.dv[0].mail_is_p2p = p2p;
    m.dv[1].mail_is_p2p = p2p;
    if (opt.verbose)
        std::fprintf(stderr, "[tp] comm=%s wire=%s mtp=%d tree=%d draft_vocab=%d lookup=%d xmx_mt=%d xmx_moe=%d dedup=%d\n",
                     m.use_mail ? (p2p ? "P2P-mailbox" : "host-mailbox") : "legacy-host",
                     m.use_mail ? (m.use_bf16_wire ? "bf16" : "fp32") : "fp32",
                     m.has_mtp ? opt.mtp : 0, opt.tp_tree, opt.draft_vocab, opt.lookup,
                     int(m.use_xmx_mt), int(m.use_xmx_moe), int(m.use_dedup_mt));

    const auto t0 = std::chrono::steady_clock::now();
    m.load();
    if (opt.verbose)
        std::fprintf(stderr, "[tp] dense weights loaded in %.1f s: GPU0 %.2f GB, GPU1 %.2f GB\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                     m.dv[0].vram / 1e9, m.dv[1].vram / 1e9);
    m.load_experts_direct();
    reset();
}

TpEngine::~TpEngine() {
    if (!p_) return;
    p_->dv[0].q->wait();
    p_->dv[1].q->wait();
    p_->graphs.clear();
    p_->mtp_graphs.clear();
}

int TpEngine::pos() const { return p_->pos; }
double TpEngine::coverage() const { return p_->coverage; }
const SpecStats& TpEngine::spec_stats() const { return p_->spec; }

void TpEngine::reset() {
    p_->clear_current();
    while (!p_->saved.empty()) p_->drop_saved(0);
}

void TpEngine::Impl::clear_current() {
    Impl& m = *this;
    m.drop_ckpts(-1);
    m.cuts.clear();
    m.pos = 0;
    m.pend_p0 = 0;
    m.pend_m = 0;
    m.pend_tok.clear();
    m.hist.clear();
    m.spec = {};
    m.gdp_pending = 0;
    for (int g = 0; g < 2; ++g) {
        m.dv[g].q->wait();
        m.dv[g].kvseq.release(m.dv[g].kv);
        for (auto& b : m.blk[g])
            if (b->gdp_state) {
                m.dv[g].q->memset(b->gdp_state, 0, GL::kStateFloats * 4);
                if (b->gdp_xlog) m.dv[g].q->memset(b->gdp_xlog, 0, k::gdp_xlog_floats<NHG>() * 4);
                else m.dv[g].q->memset(b->gdp_conv, 0, GL::kConvStateFloats * 4);
            }
        m.dv[g].q->wait();
    }
}

void TpEngine::Impl::submit_mt(int g, int M, int ngrid, bool save_snap, bool use_tree, bool full_head,
                               std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    TDev& d = dv[g];
    TDev& peer = dv[1 - g];
    sycl::queue& q = *d.q;
    auto& bl = blk[g];
    const float eps = cfg.norm_eps;
    const bool sparse = ngrid > k::mqa::kTopK;
    const int ldu = (M == 1 && !m5_fast() ? D : kRed);

    q.memcpy(d.mqs->n, n_host, sizeof(int32_t));
    if (m5_fast()) q.memcpy(d.gdp_apply, apply_host, sizeof(int32_t));
    if (pick) q.memcpy(d.samp_delta, samp_delta, sizeof(float));
    if (use_tree) {
        q.memcpy(d.tree_parent, tree_parent_host, size_t(M) * sizeof(int32_t));
        q.memcpy(d.tree_mask, tree_mask_host, size_t(M) * sizeof(uint32_t));
        q.memcpy(d.tree_base, tree_base_host, sizeof(int32_t));
    }
    if (!use_mail) q.memcpy(d.epoch, epoch_host, sizeof(int32_t));
    P("misc", k::embed_wide(q, embed_host, tok_host, d.S, D, M));

    int red = 0;
    auto AR = [&](float* x, int n, int ld) {
        if (use_mail) {
            const size_t off = size_t(red) * kMaxM * k::tp::kMaxReduce;
            P("allreduce", k::allreduce2_fast(q, x, n, ld, M, d.mail_inbox + off, peer.mail_inbox + off, err_host, use_bf16_wire));
        } else {
            if (M != 1) throw std::runtime_error("legacy allreduce only supports M=1");
            const size_t o = size_t(red) * k::tp::kMaxReduce;
            P("allreduce", k::allreduce2(q, x, n, d.red_host + o, peer.red_host + o, d.flag, peer.flag, d.epoch, red, err_host));
        }
        ++red;
    };

    const k::ReadCoef ro{{readout[0], readout[1], readout[2]}};
    const int nb = int(bl.size());
    auto MM = [&](const char* cat, const Mat& mat, const float* x, float* y, int ldy) {
        if (M == 1) {
            P(cat, mat.gemv(q, x, y));
        } else if (use_xmx_mt && (mat.qs || mat.q4) && mat.dT) {
            P("act q8", k::quantize_act_q8(q, x, mat.K, M, mat.K, d.aq));
            P(cat, mat.mm_xmx(q, d.aq, y, ldy));
        } else {
            P(cat, mat.mm(q, x, M, y, ldy));
        }
    };
    // Fused path (fast): normalized vectors arrive already quantized in d.aq (next matrix) and d.aq2 (router); W8 weights only.
    const bool fz = m5_fast() && opt.w8 && opt.tp_w8_router && !opt.tp_w4_ffn && !opt.tp_w4_dense && !use_tree;
    auto MQ = [&](const char* cat, const Mat& mat, const k::ActQ8& a, float* y, int ldy) { P(cat, mat.mm_xmx(q, a, y, ldy)); };
    auto step = [&](const k::WriteCoef* wc, const float* u2, const k::ReadCoef& r1, const float* nw1, float* x1, const TBlock* rt) {
        P("residual", k::wide_step(q, d.S, wc ? *wc : k::WriteCoef{}, wc ? d.u : nullptr, ldu, u2, r1, nw1, x1, d.aq, rt != nullptr, rt ? rt->moe_read : k::ReadCoef{},
                                   rt ? rt->moe_pre_norm : nullptr, d.aq2, D, eps, M));
    };
    auto write_then_next = [&](const k::WriteCoef& wc, const float* u2, int bi) {
        if (fz) {
            if (bi + 1 < nb) {
                TBlock& n = *bl[size_t(bi + 1)];  // attention blocks also read the FP32 vector (indexer)
                step(&wc, u2, n.attn_read, n.attn_norm, n.spec.mixer == MixerKind::GDP ? nullptr : d.x, n.moe_ordinal >= 0 ? &n : nullptr);
            } else {
                step(&wc, u2, ro, final_norm[g], d.x, nullptr);
            }
            return;
        }
        if (bi + 1 < nb) {
            TBlock& n = *bl[size_t(bi + 1)];
            if (n.moe_ordinal >= 0)
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, n.attn_read, n.attn_norm, d.x, true, n.moe_read, n.moe_pre_norm, d.r,
                                                 D, eps, M, ldu));
            else
                P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, n.attn_read, n.attn_norm, d.x, false, {}, nullptr, nullptr, D, eps, M, ldu));
        } else {
            P("residual", k::wide_write_read(q, d.S, wc, d.u, u2, ro, final_norm[g], d.x, false, {}, nullptr, nullptr, D, eps, M, ldu));
        }
    };

    for (int bi = 0; bi < nb; ++bi) {
        TBlock& b = *bl[size_t(bi)];
        const bool moe = b.moe_ordinal >= 0;
        if (bi == 0 && fz) {
            step(nullptr, nullptr, b.attn_read, b.attn_norm, b.spec.mixer == MixerKind::GDP ? nullptr : d.x, moe ? &b : nullptr);
        } else if (bi == 0) {
            if (moe) P("residual", k::wide_read_norm(q, d.S, b.moe_read, b.moe_pre_norm, d.r, D, eps, {}, M));
            P("residual", k::wide_read_norm(q, d.S, b.attn_read, b.attn_norm, d.x, D, eps, {}, M));
        }

        if (moe && fz) {
            MQ("router", b.gate_down, d.aq2, d.gz, 1280);
            P("router", router_ready(q, d, d.gz, b.router_bias, cfg.routed_scale, b.slot_table, cfg.experts_per_tok, M));
        } else if (moe) {
            MM("router", b.gate_down, d.r, d.gz, 1280);
            P("router", k::router_topk(q, d.gz, b.router_bias, cfg.routed_scale, d.ids, d.gw, nullptr, nullptr, {}, b.slot_table, d.slots, M, 1280));
        }

        if (b.spec.mixer == MixerKind::GDP && fz) {
            MQ("gdp gemv", b.gdp_proj, d.aq, d.proj, GL::kProjRows);
            P("gdp core", k::gdp_step<NHG>(q, d.proj, b.gdp_state, b.gdp_xlog, b.gdp_ulog, d.gdp_apply, b.gdp_small, d.mix, M, GL::kProjRows, GL::kGate, &d.aq));
            MQ("gdp gemv", b.gdp_wo, d.aq, d.u, ldu);
        } else if (b.spec.mixer == MixerKind::GDP) {
            MM("gdp gemv", b.gdp_proj, d.x, d.proj, GL::kProjRows);
            if (b.gdp_xlog) P("gdp core", k::gdp_step<NHG>(q, d.proj, b.gdp_state, b.gdp_xlog, b.gdp_ulog, d.gdp_apply, b.gdp_small, d.mix, M));
            else P("gdp core", k::gdp_decode<NHG>(q, d.proj, b.gdp_state, b.gdp_conv, b.gdp_small, d.mix, {}, M,
                                             GL::kProjRows, GL::kGate,
                                             save_snap ? b.snap_state : nullptr,
                                             save_snap ? b.snap_conv : nullptr,
                                             use_tree ? d.tree_parent : nullptr));
            MM("gdp gemv", b.gdp_wo, d.mix, d.u, ldu);
        } else {
            if (fz) MQ("attn gemv", b.attn_qkvi, d.aq, d.proj, kAttnRows);
            else MM("attn gemv", b.attn_qkvi, d.x, d.proj, kAttnRows);
            const k::KvView kvv = d.kv.view(d.kvseq.table(), b.kv_layer);
            P("attn core", k::attn_store_kv<NHA>(q, d.proj, b.idx_kn_w, b.idx_kn_b, cfg.dsa_norm_eps, kvv, d.mqs->n, d.wi, M, kAttnRows));
            if (sparse) {
                P("attn core", k::layernorm(q, d.x, b.idx_qn_w, b.idx_qn_b, d.xn, D, cfg.dsa_norm_eps, M));
                MM("attn gemv", b.idx_wq_b, d.xn, d.qi, 512);
            }
            P("attn core", k::sparse_mqa_decode<NHA>(q, d.proj, d.qi, d.wi, kvv, ngrid, *d.mqs, d.mix, {}, M, kAttnRows, 512, NHA * k::mqa::kD,
                                                     use_tree ? d.tree_mask : nullptr, use_tree ? d.tree_base : nullptr));
            MM("attn gemv", b.attn_wo, d.mix, d.u, ldu);
        }
        AR(d.u, D, ldu);

        if (b.spec.ffn == FfnKind::None) {
            write_then_next(b.attn_write, nullptr, bi);
            continue;
        }

        if (fz) step(&b.attn_write, nullptr, b.ffn_read, b.ffn_norm, nullptr, nullptr);
        else P("residual", k::wide_write_read(q, d.S, b.attn_write, d.u, nullptr, b.ffn_read, b.ffn_norm, d.h, false, {}, nullptr, nullptr, D, eps, M, ldu));

        if (b.spec.ffn == FfnKind::Dense) {
            if (fz) {
                MQ("dense ffn", b.ffn_w1, d.aq, d.t, b.ffn_hidden);
                P("act", k::act_q8(q, d.t, b.ffn_hidden, cfg.act_clamp, d.aq, M));
                MQ("dense ffn", b.ffn_w2, d.aq, d.u, ldu);
            } else {
                MM("dense ffn", b.ffn_w1, d.h, d.t, b.ffn_hidden);
                P("act", k::clamped_relu2_inplace(q, d.t, M * b.ffn_hidden, cfg.act_clamp));
                MM("dense ffn", b.ffn_w2, d.t, d.u, ldu);
            }
            AR(d.u, D, ldu);
            write_then_next(b.ffn_write, nullptr, bi);
        } else {
            if (fz) {
                MQ("shared expert", b.sh_w1, d.aq, d.t, b.ffn_hidden);
                P("act", k::act_q8(q, d.t, b.ffn_hidden, cfg.act_clamp, d.aq, M));
                MQ("shared expert", b.sh_w2, d.aq, d.u, ldu);
            } else {
                MM("shared expert", b.sh_w1, d.h, d.t, b.ffn_hidden);
                P("act", k::clamped_relu2_inplace(q, d.t, M * b.ffn_hidden, cfg.act_clamp));
                MM("shared expert", b.sh_w2, d.t, d.u, ldu);
            }
            if (m5_fast()) {
                routed_packed(q, d, M, cfg.experts_per_tok, d.gz + 512, 1280, d.u + D, kRed, cfg.act_clamp, P, fz);
                if (evs && un_host) q.memcpy(un_host + g * 64 + b.moe_ordinal, d.uN, 4);
            } else if (M == 1) {
                P("routed experts", k::expert_up_half_v3<16, 3>(q, d.slots, cfg.experts_per_tok, d.gz + 512, d.eh));
                P("routed experts", k::expert_down_half_v3<4, 4>(q, d.slots, cfg.experts_per_tok, d.eh, d.gw, d.u + D));
            } else if (use_xmx_moe && use_dedup_mt) {
                const int maxU = std::min(k::kTreeMaxU, M * cfg.experts_per_tok);
                P("routed experts", k::expert_dedupe_tree(q, d.ids, d.gw, d.slots, M, cfg.experts_per_tok, d.uSlots, d.uG, d.uMask, d.uN));
                P("routed experts", k::pack_act_f16_eo(q, d.gz + 512, 1280, M, 768, d.zVnni));
                P("routed experts", k::expert_up_half_xmx32(q, d.uSlots, d.uN, maxU, d.zVnni, d.hVnni, cfg.act_clamp, M));
                P("routed experts", k::expert_down_half_xmx32<2, 4>(q, d.uSlots, d.uN, d.uMask, maxU, d.hVnni, M, k::kTreeTok, d.yPart));
                P("routed experts", k::expert_down_combine_tree(q, d.yPart, d.uG, d.uN, M, d.u + D, kRed));
            } else if (use_dedup_mt && M <= k::kMtTok) {
                const int maxU = M * cfg.experts_per_tok;
                P("routed experts", k::expert_dedupe_mask(q, d.ids, d.gw, d.slots, M, cfg.experts_per_tok, d.uSlots, d.uG, d.uMask, d.uN));
                P("routed experts", k::expert_up_half_mt<8, 3>(q, d.uSlots, d.uN, d.uMask, maxU, d.gz + 512, 1280, M, d.eh));
                P("routed experts", k::expert_down_half_part<4, 4>(q, d.uSlots, d.uN, d.uMask, maxU, d.eh, M, d.yPart));
                P("routed experts", k::expert_down_combine(q, d.yPart, d.uG, d.uN, M, d.u + D, kRed));
            } else {
                for (int m = 0; m < M; ++m) {
                    P("routed experts", k::expert_up_half_v3<16, 3>(q, d.slots + size_t(m) * 16, cfg.experts_per_tok,
                                                                    d.gz + size_t(m) * 1280 + 512, d.eh));
                    P("routed experts", k::expert_down_half_v3<4, 4>(q, d.slots + size_t(m) * 16, cfg.experts_per_tok,
                                                                     d.eh, d.gw + size_t(m) * 16, d.u + size_t(m) * kRed + D));
                }
            }
            AR(d.u, kRed, kRed);
            if (fz) {
                P("routed norm", k::norm_q8(q, d.u + D, kRed, b.routed_norm, nullptr, d.aq, 768, eps, M));
                MQ("latent up", b.latent_up, d.aq, d.u2, D);
            } else {
                P("routed experts", k::rmsnorm(q, d.u + D, b.routed_norm, d.yn768, 768, eps, M, kRed));
                MM("latent up", b.latent_up, d.yn768, d.u2, D);
            }
            write_then_next(b.ffn_write, d.u2, bi);
        }
    }
    if (red > kMailSlots) throw std::runtime_error("tp: exceeded mailbox slots");

    // Final readout norm was already fused into the last block's write_then_next -> d.x!
    if (has_mtp && g == 1) {
        P("misc", k::copy_f32(q, d.x, d.pHm, size_t(M) * D));
    }
    const int vh = cfg.vocab / 2;
    // The banned token leaves the race before the choice, so the choice among the others is what it would be without it.
    const auto drop_banned = [&] {
        if (ban < g * vh || ban >= (g + 1) * vh) return;
        float* y = d.logits + (ban - g * vh);
        P("lm head", q.parallel_for(sycl::range<1>(size_t(M)), [=](sycl::id<1> m) { y[m[0] * size_t(vh)] = -1e30f; }));
    };
    if (!full_head) {
        if (!fz) P("act q8", k::quantize_act_q8(q, d.x, D, M, D, d.aq));
        P("lm head", lm_screen[g].head4(q, d.aq, d.logits, vh));
        drop_banned();
        P("lm head", k::argmax_rescore(q, d.logits, vh, vh, lm[g].qs, lm[g].d, d.aq, screen_delta, g * vh, key_host + g * 32, pick ? cand_n[g] : nullptr,
                                       pick ? d.samp_delta : nullptr, pick ? cand_host[g] : nullptr));
    } else if (M == 1) {
        P("lm head", lm[g].gemv(q, d.x, d.logits));
        drop_banned();
        P("lm head", k::argmax_key(q, d.logits, vh, g * vh, d.argmax_part, key_host + g * 32));
    } else {
        MM("lm head", lm[g], d.x, d.logits, vh);
        drop_banned();
        P("lm head", k::argmax_key_rows(q, d.logits, vh, vh, g * vh, M, d.argmax_part, key_host + g * 32));
    }
}

void TpEngine::Impl::submit_mtp(int g, int M, int ngrid, bool do_logits, bool use_mtp_h, bool top2, bool use_tree,
                                std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    TDev& d = dv[g];
    TDev& peer = dv[1 - g];
    sycl::queue& q = *d.q;
    TBlock& b = *mtp[g];
    const float eps = cfg.norm_eps;
    const bool sparse = ngrid > k::mqa::kTopK;

    q.memcpy(d.mqs->n, mtp_n_host, sizeof(int32_t));
    if (use_tree) {
        q.memcpy(d.tree_mask, mtp_tree_mask_host, size_t(M) * sizeof(uint32_t));
        q.memcpy(d.tree_base, tree_base_host + 1, sizeof(int32_t));
    }
    // Start MTP mailbox slots at 80 (disjoint from trunk 0..71)
    int red = 80;
    auto AR = [&](float* x, int n, int ld) {
        const size_t off = size_t(red) * kMaxM * k::tp::kMaxReduce;
        P("mtp ar", k::allreduce2_fast(q, x, n, ld, M, d.mail_inbox + off, peer.mail_inbox + off, err_host, use_bf16_wire));
        ++red;
    };
    auto MM = [&](const char* cat, const Mat& mat, const float* x, float* y, int ldy) {
        if (M == 1) {
            P(cat, mat.gemv(q, x, y));
        } else if (use_xmx_mt && (mat.qs || mat.q4) && mat.dT) {
            P("mtp act q8", k::quantize_act_q8(q, x, mat.K, M, mat.K, d.aq));
            P(cat, mat.mm_xmx(q, d.aq, y, ldy));
        } else {
            P(cat, mat.mm(q, x, M, y, ldy));
        }
    };

    const bool fz = m5_fast() && b.sh_w1.qs && b.gate_down.qs && b.attn_qkvi.qs && mtp_linear_half[g].qs && !use_tree;
    auto MQ = [&](const char* cat, const Mat& mat, const k::ActQ8& a, float* y, int ldy) { P(cat, mat.mm_xmx(q, a, y, ldy)); };
    // 1) Sharded mtp_linear: GPU0 does embed half, GPU1 does hidden half -> 1 P2P allreduce!
    if (g == 0) {
        P("mtp", k::embed_rows(q, embed_host, mtp_tok_host, d.u2, D, M));
        P("mtp", fz ? k::norm_q8(q, d.u2, D, mtp_norm_in[0], nullptr, d.aq, D, eps, M) : k::rmsnorm(q, d.u2, mtp_norm_in[0], d.mtp_in, D, eps, M));
    } else {
        const float* Hsrc = use_mtp_h ? d.mtp_h : (m5_fast() ? d.pHm : d.mtpH);  // fast: the verified rows are read where the trunk left them
        P("mtp", fz ? k::norm_q8(q, Hsrc, D, mtp_norm_in[1], nullptr, d.aq, D, eps, M) : k::rmsnorm(q, Hsrc, mtp_norm_in[1], d.mtp_in, D, eps, M));
    }
    if (fz) MQ("mtp", mtp_linear_half[g], d.aq, d.mtpX, D);
    else MM("mtp", mtp_linear_half[g], d.mtp_in, d.mtpX, D);
    AR(d.mtpX, D, D);

    // 2) Pre-attention shortcut MoE routing
    if (fz) {
        P("mtp", k::norm_q8(q, d.mtpX, D, b.moe_pre_norm, nullptr, d.aq, D, eps, M));
        MQ("mtp", b.gate_down, d.aq, d.gz, 1280);
        P("mtp", router_ready(q, d, d.gz, b.router_bias, cfg.routed_scale, b.slot_table, cfg.experts_per_tok, M));
    } else {
        P("mtp", k::rmsnorm(q, d.mtpX, b.moe_pre_norm, d.r, D, eps, M));
        MM("mtp", b.gate_down, d.r, d.gz, 1280);
        P("mtp", k::router_topk(q, d.gz, b.router_bias, cfg.routed_scale, d.ids, d.gw, nullptr, nullptr, {}, b.slot_table, d.slots, M, 1280));
    }

    // 3) Attention mixer (8 Q heads/GPU, 1 replicated KV head)
    if (fz) {
        P("mtp", k::norm_q8(q, d.mtpX, D, b.attn_norm, d.x, d.aq, D, eps, M));
        MQ("mtp", b.attn_qkvi, d.aq, d.proj, kAttnRows);
    } else {
        P("mtp", k::rmsnorm(q, d.mtpX, b.attn_norm, d.x, D, eps, M));
        MM("mtp", b.attn_qkvi, d.x, d.proj, kAttnRows);
    }
    const k::KvView kvv = d.kv.view(d.kvseq.table(), b.kv_layer);
    P("mtp", k::attn_store_kv<NHA>(q, d.proj, b.idx_kn_w, b.idx_kn_b, cfg.dsa_norm_eps, kvv, d.mqs->n, d.wi, M, kAttnRows));
    if (sparse) {
        P("mtp", k::layernorm(q, d.x, b.idx_qn_w, b.idx_qn_b, d.xn, D, cfg.dsa_norm_eps, M));
        MM("mtp", b.idx_wq_b, d.xn, d.qi, 512);
    }
    P("mtp", k::sparse_mqa_decode<NHA>(q, d.proj, d.qi, d.wi, kvv, ngrid, *d.mqs, d.mix, {}, M, kAttnRows, 512, NHA * k::mqa::kD,
                                       use_tree ? d.tree_mask : nullptr, use_tree ? d.tree_base : nullptr));
    MM("mtp", b.attn_wo, d.mix, d.u, D);
    AR(d.u, D, D);
    P("mtp", k::add_rows(q, d.mtpX, d.u, nullptr, d.mtpX, size_t(M) * D));

    // 4) Shared expert + TP2 half-expert MXFP4 routed experts (100% resident in VRAM, 0% imbalance!)
    if (fz) {
        P("mtp", k::norm_q8(q, d.mtpX, D, b.ffn_norm, nullptr, d.aq, D, eps, M));
        MQ("mtp", b.sh_w1, d.aq, d.t, b.ffn_hidden);
        P("mtp", k::act_q8(q, d.t, b.ffn_hidden, cfg.act_clamp, d.aq, M));
        MQ("mtp", b.sh_w2, d.aq, d.u, kRed);
    } else {
        P("mtp", k::rmsnorm(q, d.mtpX, b.ffn_norm, d.h, D, eps, M));
        MM("mtp", b.sh_w1, d.h, d.t, b.ffn_hidden);
        P("mtp", k::clamped_relu2_inplace(q, d.t, M * b.ffn_hidden, cfg.act_clamp));
        MM("mtp", b.sh_w2, d.t, d.u, M == 1 ? D : kRed);
    }
    if (m5_fast()) {
        routed_packed(q, d, M, cfg.experts_per_tok, d.gz + 512, 1280, d.u + D, kRed, cfg.act_clamp, [&](const char*, sycl::event e) { P("mtp experts", std::move(e)); }, fz);
    } else if (M == 1) {
        P("mtp", k::expert_up_half_v3<16, 3>(q, d.slots, cfg.experts_per_tok, d.gz + 512, d.eh));
        P("mtp", k::expert_down_half_v3<4, 4>(q, d.slots, cfg.experts_per_tok, d.eh, d.gw, d.u + D));
    } else if (use_xmx_moe && use_dedup_mt) {
        const int maxU = std::min(k::kTreeMaxU, M * cfg.experts_per_tok);
        P("mtp", k::expert_dedupe_tree(q, d.ids, d.gw, d.slots, M, cfg.experts_per_tok, d.uSlots, d.uG, d.uMask, d.uN));
        P("mtp", k::pack_act_f16_eo(q, d.gz + 512, 1280, M, 768, d.zVnni));
        P("mtp", k::expert_up_half_xmx32(q, d.uSlots, d.uN, maxU, d.zVnni, d.hVnni, cfg.act_clamp, M));
        P("mtp", k::expert_down_half_xmx32<2, 4>(q, d.uSlots, d.uN, d.uMask, maxU, d.hVnni, M, k::kTreeTok, d.yPart));
        P("mtp", k::expert_down_combine_tree(q, d.yPart, d.uG, d.uN, M, d.u + D, kRed));
    } else if (use_dedup_mt && M <= k::kMtTok) {
        const int maxU = M * cfg.experts_per_tok;
        P("mtp", k::expert_dedupe_mask(q, d.ids, d.gw, d.slots, M, cfg.experts_per_tok, d.uSlots, d.uG, d.uMask, d.uN));
        P("mtp", k::expert_up_half_mt<8, 3>(q, d.uSlots, d.uN, d.uMask, maxU, d.gz + 512, 1280, M, d.eh));
        P("mtp", k::expert_down_half_part<4, 4>(q, d.uSlots, d.uN, d.uMask, maxU, d.eh, M, d.yPart));
        P("mtp", k::expert_down_combine(q, d.yPart, d.uG, d.uN, M, d.u + D, kRed));
    } else {
        for (int m = 0; m < M; ++m) {
            P("mtp", k::expert_up_half_v3<16, 3>(q, d.slots + size_t(m) * 16, cfg.experts_per_tok,
                                                 d.gz + size_t(m) * 1280 + 512, d.eh));
            P("mtp", k::expert_down_half_v3<4, 4>(q, d.slots + size_t(m) * 16, cfg.experts_per_tok,
                                                  d.eh, d.gw + size_t(m) * 16, d.u + size_t(m) * kRed + D));
        }
    }
    AR(d.u, kRed, kRed);
    if (M == 1) {
        if (fz) {
            P("mtp", k::norm_q8(q, d.u + D, kRed, b.routed_norm, nullptr, d.aq, 768, eps, 1));
            MQ("mtp", b.latent_up, d.aq, d.u2, D);
        } else {
            P("mtp", k::rmsnorm(q, d.u + D, b.routed_norm, d.yn768, 768, eps));
            P("mtp", b.latent_up.gemv(q, d.yn768, d.u2));
        }
        P("mtp", k::add_rows(q, d.mtpX, d.u, d.u2, d.mtpX, D));
    } else {
        P("mtp", k::rmsnorm(q, d.u + D, b.routed_norm, d.yn768, 768, eps, M, kRed));
        MM("mtp", b.latent_up, d.yn768, d.u2, D);
        for (int m = 0; m < M; ++m)
            P("mtp", k::add_rows(q, d.mtpX + size_t(m) * D, d.u + size_t(m) * kRed, d.u2 + size_t(m) * D, d.mtpX + size_t(m) * D, D));
    }

    if (!do_logits) return;
    const int n_out = use_tree ? M : 1;
    if (use_tree) {
        P("mtp", k::rmsnorm(q, d.mtpX, mtp_norm[g], d.mtp_h, D, eps, M));
    } else {
        if (m5_fast()) P("mtp", k::norm_q8(q, d.mtpX + size_t(M - 1) * D, D, mtp_norm[g], d.mtp_h, d.aq, D, eps, 1));
        else P("mtp", k::rmsnorm(q, d.mtpX + size_t(M - 1) * D, mtp_norm[g], d.mtp_h, D, eps));
    }
    const int vhalf = (draft_vocab > 0) ? (draft_vocab / 2) : (cfg.vocab / 2);
    float* log_ptr = (draft_vocab > 0) ? d.mtp_logits : d.logits;
    const Mat& head = (draft_vocab > 0) ? lm_draft[g] : lm[g];
    if (head.s4) {
        if (use_tree) P("mtp act q8", k::quantize_act_q8(q, d.mtp_h, D, n_out, D, d.aq));
        P("mtp lm head", head.head4(q, d.aq, log_ptr, vhalf));
    } else if (n_out == 1) {
        P("mtp lm head", head.gemv(q, d.mtp_h, log_ptr));
    } else if (use_xmx_mt && (head.qs || head.q4) && head.dT) {
        P("mtp act q8", k::quantize_act_q8(q, d.mtp_h, D, n_out, D, d.aq));
        P("mtp lm head", head.mm_xmx(q, d.aq, log_ptr, vhalf));
    } else {
        P("mtp lm head", head.mm(q, d.mtp_h, n_out, log_ptr, vhalf));
    }
    if (top2) {
        P("mtp lm head", k::top2_key_rows(q, log_ptr, vhalf, vhalf, g * vhalf, n_out, d.argmax_part, mtp_key_host + g * 16));
    } else if (n_out == 1 && m5_fast() && vhalf % 8192 == 0) {
        P("mtp lm head", k::argmax_sum(q, log_ptr, vhalf, g * vhalf, mtp_key_host + g * 16, mtp_sum_host + g, mtp_cand_host + g * k::kMaxDraftCand, mtp_candn_host + g));
    } else if (n_out == 1) {
        P("mtp lm head", k::argmax_key(q, log_ptr, vhalf, g * vhalf, d.argmax_part, mtp_key_host + g * 16));
    } else {
        P("mtp lm head", k::argmax_key_rows(q, log_ptr, vhalf, vhalf, g * vhalf, n_out, d.argmax_part, mtp_key_host + g * 16));
    }
}

void TpEngine::Impl::run_trunk(int M, int base_pos, bool save_snap, bool use_tree, std::vector<float>* last_logits_out, int32_t* out_toks, bool full_head) {
    namespace sexp = sycl::ext::oneapi::experimental;
    full_head = full_head || last_logits_out || !lm_screen[0].s4;
    const int n0 = base_pos + 1;
    const int nmax = base_pos + M;
    for (int g = 0; g < 2; ++g) kv_ensure(g, nmax);
    *n_host = n0;
    *epoch_host = ++epoch;
    if (m5_fast() && use_tree) throw std::runtime_error("tp: the draft tree needs M5_OLD=1");
    *apply_host = gdp_pending;
    gdp_pending = M;
    const bool use_graph = opt.graphs && !opt.profile;
    const int ngrid = use_graph ? grid_bucket(nmax) : nmax;
    std::vector<std::pair<const char*, sycl::event>> evs;
    sycl::event done[2];
    if (use_graph) {
        const auto gkey = std::make_tuple(M, ngrid, ((ban + 1) << 4) | (int(pick != nullptr) << 3) | (int(full_head) << 2) | (int(save_snap) << 1) | int(use_tree));
        auto it = graphs.find(gkey);
        if (it == graphs.end()) {
            const double t_rec = now_ms_tp();
            std::vector<ExecGraph> arr;
            for (int g = 0; g < 2; ++g) {
                sycl::queue& q = *dv[g].q;
                sexp::command_graph<sexp::graph_state::modifiable> gr(q.get_context(), q.get_device());
                gr.begin_recording(q);
                submit_mt(g, M, ngrid, save_snap, use_tree, full_head, nullptr);
                gr.end_recording(q);
                arr.push_back(gr.finalize());
            }
            it = graphs.emplace(gkey, std::move(arr)).first;
            t_record += now_ms_tp() - t_rec;
            if (++n_record % 20 == 0) std::fprintf(stderr, "[tp] %d command lists recorded in %.0f ms\n", n_record, t_record);
        }
        for (int g = 0; g < 2; ++g) done[g] = dv[g].q->ext_oneapi_graph(it->second[size_t(g)]);
    } else {
        for (int g = 0; g < 2; ++g) {
            submit_mt(g, M, ngrid, save_snap, use_tree, full_head, opt.profile ? &evs : nullptr);
            done[g] = dv[g].q->ext_oneapi_submit_barrier();
        }
    }
    done[0].wait();
    done[1].wait();
    if (*err_host) {
        *err_host = 0;
        if (++timeouts <= 3) std::fprintf(stderr, "[tp] WARNING: all-reduce timed out (pos %d, M=%d)\n", pos, M);
    }
    for (int m = 0; m < M; ++m) {
        const uint64_t key = std::max(key_host[m], key_host[32 + m]);
        out_toks[m] = k::argmax_key_index(key);
    }
    if (last_logits_out) {
        const size_t vh = size_t(cfg.vocab / 2);
        last_logits_out->resize(2 * vh);
        dv[0].q->memcpy(last_logits_out->data(), dv[0].logits + size_t(M - 1) * vh, vh * 4);
        dv[1].q->memcpy(last_logits_out->data() + vh, dv[1].logits + size_t(M - 1) * vh, vh * 4);
        dv[0].q->wait();
        dv[1].q->wait();
    }
    if (opt.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& s = prof[cat];
            s.first += us;
            s.second += 1;
        }
        ++prof_steps;
        if (un_host && M > 1)
            for (int l = 0; l < 28; ++l) un_sum += un_host[l], un_n += 1;
    }
}

void TpEngine::Impl::run_mtp_ex(int M, int p0, bool do_logits, bool use_mtp_h, bool top2, bool use_tree,
                                int32_t* top1_out, int32_t* top2_out) {
    namespace sexp = sycl::ext::oneapi::experimental;
    const int n0 = p0 + 1;
    const int nmax = p0 + M;
    for (int g = 0; g < 2; ++g) kv_ensure(g, nmax);
    *mtp_n_host = n0;
    const bool use_graph = opt.graphs && !opt.profile;
    const int ngrid = use_graph ? grid_bucket(nmax) : nmax;
    std::vector<std::pair<const char*, sycl::event>> evs;
    sycl::event done[2];
    if (use_graph) {
        const int flags = (int(do_logits) << 3) | (int(use_mtp_h) << 2) | (int(top2) << 1) | int(use_tree);
        const auto gkey = std::make_tuple(M, ngrid, flags);
        auto it = mtp_graphs.find(gkey);
        if (it == mtp_graphs.end()) {
            const double t_rec = now_ms_tp();
            std::vector<ExecGraph> arr;
            for (int g = 0; g < 2; ++g) {
                sycl::queue& q = *dv[g].q;
                sexp::command_graph<sexp::graph_state::modifiable> gr(q.get_context(), q.get_device());
                gr.begin_recording(q);
                submit_mtp(g, M, ngrid, do_logits, use_mtp_h, top2, use_tree, nullptr);
                gr.end_recording(q);
                arr.push_back(gr.finalize());
            }
            it = mtp_graphs.emplace(gkey, std::move(arr)).first;
            t_record += now_ms_tp() - t_rec;
            if (++n_record % 20 == 0) std::fprintf(stderr, "[tp] %d command lists recorded in %.0f ms\n", n_record, t_record);
        }
        for (int g = 0; g < 2; ++g) done[g] = dv[g].q->ext_oneapi_graph(it->second[size_t(g)]);
    } else {
        for (int g = 0; g < 2; ++g) {
            submit_mtp(g, M, ngrid, do_logits, use_mtp_h, top2, use_tree, opt.profile ? &evs : nullptr);
            done[g] = dv[g].q->ext_oneapi_submit_barrier();
        }
    }
    done[0].wait();
    done[1].wait();
    if (opt.profile) {
        for (auto& [cat, e] : evs) {
            const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                                     e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
            auto& s = prof[cat];
            s.first += us;
            s.second += 1;
        }
    }
    if (!do_logits) return;
    const int n_out = use_tree ? M : 1;
    if (top2) {
        for (int r = 0; r < n_out; ++r) {
            uint64_t ks[4] = {mtp_key_host[r * 2 + 0], mtp_key_host[r * 2 + 1],
                              mtp_key_host[16 + r * 2 + 0], mtp_key_host[16 + r * 2 + 1]};
            std::sort(ks, ks + 4, [](uint64_t a, uint64_t b) { return a > b; });
            top1_out[r] = k::argmax_key_index(ks[0]);
            if (top2_out) top2_out[r] = k::argmax_key_index(ks[1]);
        }
    } else {
        for (int r = 0; r < n_out; ++r) {
            const uint64_t key = std::max(mtp_key_host[r], mtp_key_host[16 + r]);
            top1_out[r] = k::argmax_key_index(key);
            if (m5_fast()) {
                auto val = [](uint64_t ky) { const uint32_t u = uint32_t(ky >> 32); return sycl::bit_cast<float>((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u); };
                const float m0 = val(mtp_key_host[0]), m1 = val(mtp_key_host[16]), mx = std::max(m0, m1);
                draft_p = 1.f / (mtp_sum_host[0] * std::exp(m0 - mx) + mtp_sum_host[1] * std::exp(m1 - mx));
                draft_q.assign(1, {top1_out[r], draft_p});
                for (int g = 0; g < 2; ++g)
                    for (int i = 0; i < std::min(mtp_candn_host[g], k::kMaxDraftCand); ++i) {
                        const uint64_t c = mtp_cand_host[g * k::kMaxDraftCand + i];
                        const float l = sycl::bit_cast<float>(uint32_t(c >> 32));
                        if (int32_t(uint32_t(c)) != top1_out[r] && l >= mx - k::kDraftDelta) draft_q.push_back({int32_t(uint32_t(c)), draft_p * std::exp(l - mx)});
                    }
                std::sort(draft_q.begin() + 1, draft_q.end(), [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
            }
        }
    }
}

int TpEngine::Impl::choose_depth() const {
    const int maxD = std::clamp(opt.mtp, 1, 5);
    if (maxD == 1 || spec.rounds < 10) return maxD;
    int best = maxD;
    double best_rate = 0.0;
    for (int d = 1; d <= maxD; ++d) {
        double expected = 1.0, prod = 1.0;
        for (int j = 0; j < d; ++j) {
            prod *= spec_p[j];
            expected += prod;
        }
        const double c = spec_cost[d - 1] > 0.0 ? spec_cost[d - 1] : (spec_cost[maxD - 1] > 0.0 ? spec_cost[maxD - 1] * (0.65 + 0.35 * d / maxD) : double(d));
        const double rate = expected / c;
        if (rate > best_rate) {
            best_rate = rate;
            best = d;
        }
    }
    return best;
}

// The longest earlier match of the last tokens (at least min_len, at most 32; the latest of equals): hist[at] is what followed it.
bool TpEngine::Impl::find_copy(int min_len, size_t& at, int& len) const {
    const int32_t* h = hist.data();
    const size_t n = hist.size();
    if (n < size_t(min_len) + 1) return false;
    const int32_t last = h[n - 1], prev = h[n - 2];
    len = 0;
    for (size_t e = n - 1; e > size_t(min_len); --e) {  // the match ends at e - 1
        if (h[e - 1] != last || h[e - 2] != prev) continue;
        int L = 2;
        while (L < 32 && size_t(L) < e && h[e - 1 - size_t(L)] == h[n - 1 - size_t(L)]) ++L;
        if (L > len) len = L, at = e;
        if (L == 32) break;
    }
    return len >= min_len;
}

std::vector<int32_t> TpEngine::Impl::suffix_lookup(int max_d) const {
    const int L = opt.lookup;
    if (L <= 0 || int(hist.size()) < L + 2) return {};
    const size_t n = hist.size();
    // Search most recent matching N-gram of length L in hist[0..n-L-1]
    for (size_t i = n - L - 1; ; --i) {
        bool match = true;
        for (int k = 0; k < L; ++k) {
            if (hist[i + size_t(k)] != hist[n - size_t(L) + size_t(k)]) {
                match = false;
                break;
            }
        }
        if (match) {
            std::vector<int32_t> out;
            const size_t avail = std::min<size_t>(size_t(max_d), n - (i + size_t(L)));
            for (size_t k = 0; k < avail; ++k) out.push_back(hist[i + size_t(L) + k]);
            if (int(out.size()) >= 2) return out;
        }
        if (i == 0) break;
    }
    return {};
}

int32_t TpEngine::step(int32_t token, std::vector<float>* logits_out) {
    Impl& m = *p_;
    if (m.pos >= m.opt.ctx) throw std::runtime_error("context full");
    m.tok_host[0] = token;
    int32_t out_tok = 0;
    m.run_trunk(1, m.pos, false, false, logits_out, &out_tok);
    m.hist.push_back(token);
    ++m.pos;
    return out_tok;
}

// After a full-head step: run the two-pass head on the same activations and count how often its token differs from the full W8 argmax.
void TpEngine::Impl::screen_check(int M) {
    const size_t vh = size_t(cfg.vocab / 2);
    uint64_t full[2][kMaxM];
    for (int g = 0; g < 2; ++g)
        for (int i = 0; i < M; ++i) full[g][i] = key_host[g * 32 + i];
    int32_t* nc = sycl::malloc_host<int32_t>(2 * kMaxM, *dv[0].q);
    std::vector<float> l4(size_t(M) * vh);
    for (int g = 0; g < 2; ++g) {
        TDev& d = dv[g];
        d.aq.M = M;  // the struct describes the last recorded graph, which may have had another row count
        d.aq.Mpad = k::ActQ8::pad(M);
        d.aq.K = D;
        std::memset(key_host + g * 32, 0, sizeof(uint64_t) * size_t(M));  // a row the check skips cannot pass
        float* y = sycl::malloc_device<float>(size_t(M) * vh, *d.q);
        lm_screen[g].head4(*d.q, d.aq, y, int(vh));
        k::argmax_rescore(*d.q, y, int(vh), int(vh), lm[g].qs, lm[g].d, d.aq, screen_delta, g * int(vh), key_host + g * 32, nc + g * kMaxM).wait();
        d.q->memcpy(l4.data(), y, l4.size() * 4).wait();
        for (int i = 0; i < M; ++i) {
            const float* L = l4.data() + size_t(i) * vh;
            const double margin = double(*std::max_element(L, L + vh)) - double(L[size_t(k::argmax_key_index(full[g][i])) - size_t(g) * vh]);
            if (full[g][i] > full[1 - g][i]) {  // the card that holds the winner
                scr_margin = std::max(scr_margin, margin);
                ++scr_hist[std::min(7, int(margin / 0.25))];
                scr_cand += nc[g * kMaxM + i];
            }
        }
        sycl::free(y, *d.q);
    }
    for (int i = 0; i < M; ++i) {
        ++scr_n;
        scr_diff += k::argmax_key_index(std::max(full[0][i], full[1][i])) != k::argmax_key_index(std::max(key_host[i], key_host[32 + i]));
        key_host[i] = full[0][i];
        key_host[32 + i] = full[1][i];
    }
    sycl::free(nc, *dv[0].q);
}

void TpEngine::depth_report() const {
    const Impl& m = *p_;
    if (!m.n_draft) return;
    std::printf("DEPTH draft step %.3f ms; verify", m.t_draft / double(m.n_draft));
    for (int M = 1; M <= 16; ++M)
        if (m.n_verify[M]) std::printf("  M=%d %.3f ms x%ld", M, m.t_verify[M] / double(m.n_verify[M]), m.n_verify[M]);
    std::printf("\n");
}

void TpEngine::screen_report() const {
    const Impl& m = *p_;
    if (!m.scr_n) return;
    std::printf("SCREEN positions %ld, token differs from the full W8 head: %ld, delta %.2f, rows rescored %.1f on average, W4 margin max %.3f, by 0.25:", m.scr_n, m.scr_diff,
                m.screen_delta, double(m.scr_cand) / double(m.scr_n), m.scr_margin);
    for (long h : m.scr_hist) std::printf(" %ld", h);
    std::printf("\n");
}

void TpEngine::forward_rows(const std::vector<int32_t>& toks, std::vector<float>& all) {
    Impl& m = *p_;
    const int M = int(toks.size());
    for (int i = 0; i < M; ++i) m.tok_host[i] = toks[size_t(i)];
    int32_t o[kMaxM];
    m.run_trunk(M, m.pos, false, false, nullptr, o, true);
    if (m.lm_screen[0].s4 && M > 1) m.screen_check(M);
    const size_t vh = size_t(m.cfg.vocab / 2);
    all.resize(size_t(M) * 2 * vh);
    for (int r = 0; r < M; ++r)
        for (int g = 0; g < 2; ++g) m.dv[g].q->memcpy(all.data() + (size_t(r) * 2 + size_t(g)) * vh, m.dv[g].logits + size_t(r) * vh, vh * 4);
    m.dv[0].q->wait();
    m.dv[1].q->wait();
    m.pos += M;
}

void TpEngine::Impl::profile_add(std::vector<std::pair<const char*, sycl::event>>& evs) {
    for (auto& [cat, e] : evs) {
        const double us = double(e.get_profiling_info<sycl::info::event_profiling::command_end>() - e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-3;
        auto& s = prof[cat];
        s.first += us;
        s.second += 1;
    }
    evs.clear();
    ++prof_steps;
}

// The state after a small step lives in the base state plus a replay log; a chunk (and a saved state) starts from the base state alone.
void TpEngine::Impl::flush_gdp() {
    if (!gdp_pending) return;
    *apply_host = gdp_pending;
    for (int g = 0; g < 2; ++g) {
        sycl::queue& q = *dv[g].q;
        q.memcpy(dv[g].gdp_apply, apply_host, sizeof(int32_t));
        for (auto& b : blk[g])
            if (b->gdp_state) k::gdp_flush<NHG>(q, b->gdp_state, b->gdp_xlog, b->gdp_ulog, dv[g].gdp_apply);
    }
    for (int g = 0; g < 2; ++g) dv[g].q->wait();
    gdp_pending = 0;
}

void TpEngine::Impl::drop_ckpts(int after) {
    while (!ckpts.empty() && ckpts.back().pos > after) {
        ck_unref(ckpts.back().slot);
        ckpts.pop_back();
    }
}

void TpEngine::Impl::ck_unref(int slot) {
    if (--ck_ref[size_t(slot)] == 0) ck_free.push_back(slot);
}

void TpEngine::Impl::drop_saved(size_t i) {
    for (int g = 0; g < 2; ++g)
        for (int32_t p : saved[i].pages[size_t(g)]) dv[g].kv.release(p);
    for (const auto& c : saved[i].ckpts) ck_unref(c.slot);
    saved.erase(saved.begin() + long(i));
}

void TpEngine::Impl::stash() {
    if (ckpts.empty() || int(hist.size()) < ckpts.back().pos) return;
    if (saved.size() >= size_t(kSaved)) drop_saved(0);
    Conv c;
    const size_t keep = size_t((ckpts.back().pos + k::KvView::kPage - 1) / k::KvView::kPage);
    for (int g = 0; g < 2; ++g) {
        const auto& ids = dv[g].kvseq.page_ids();
        c.pages[size_t(g)].assign(ids.begin(), ids.begin() + long(std::min(keep, ids.size())));
        for (int32_t p : c.pages[size_t(g)]) dv[g].kv.retain(p);
    }
    c.hist.assign(hist.begin(), hist.begin() + ckpts.back().pos);
    c.ckpts = ckpts;
    for (const auto& x : ckpts) ++ck_ref[size_t(x.slot)];
    saved.push_back(std::move(c));
}

void TpEngine::Impl::own_tail() {
    constexpr int P = k::KvView::kPage;
    for (int g = 0; g < 2; ++g) {
        auto& sq = dv[g].kvseq;
        auto& kv = dv[g].kv;
        sq.truncate(kv, pos);
        if (pos % P == 0 || sq.pages() == 0) continue;
        std::vector<int32_t> ids = sq.page_ids();
        const int32_t old = ids.back();
        if (kv.refs(old) == 1) continue;
        while (kv.free_pages() == 0 && !saved.empty()) drop_saved(0);
        if (kv.refs(old) == 1) continue;
        ids.back() = kv.alloc();
        kv.copy_page(ids.back(), old);
        for (size_t i = 0; i + 1 < ids.size(); ++i) kv.retain(ids[i]);  // held while the list is rebuilt
        sq.release(kv);
        sq.adopt(kv, ids);
        for (int32_t p : ids) kv.release(p);
    }
}

void TpEngine::Impl::kv_ensure(int g, int rows) {
    auto& d = dv[g];
    const int need = (rows + k::KvView::kPage - 1) / k::KvView::kPage - d.kvseq.pages();
    while (d.kv.free_pages() < need && !saved.empty()) drop_saved(0);
    d.kvseq.ensure(d.kv, rows);
}

// Copies the recurrent state at pos to host memory (queued behind the work that produces it; nothing waits). The state must be flushed.
void TpEngine::Impl::save_ckpt() {
    if (gdp_pending || pos <= 0 || (!ckpts.empty() && ckpts.back().pos >= pos)) return;
    constexpr size_t nx = size_t(3) * GL::kConvChannels, nl = GL::kStateFloats + nx;
    if (int(ckpts.size()) < kCkpts && ck_free.empty() && int(ck_mem.size()) >= kCkptSlots) while (ck_free.empty() && !saved.empty()) drop_saved(0);
    if (int(ckpts.size()) < kCkpts && ck_free.empty() && int(ck_mem.size()) < kCkptSlots) {
        std::array<float*, 2> h{};
        for (int g = 0; g < 2; ++g) {
            size_t n = 0;
            for (auto& bk : blk[g]) n += bk->gdp_state ? nl : 0;
            h[size_t(g)] = dv[g].host<float>(n);
        }
        ck_free.push_back(int(ck_mem.size()));
        ck_mem.push_back(h);
        ck_ref.push_back(0);
    }
    if (int(ckpts.size()) >= kCkpts || ck_free.empty()) {  // enough: give up the one closest to its neighbours, never the newest two
        size_t best = 0;
        int gap = 1 << 30;
        for (size_t i = 0; i + 2 < ckpts.size(); ++i) {
            const int d = ckpts[i + 1].pos - (i ? ckpts[i - 1].pos : 0);
            if (d < gap) gap = d, best = i;
        }
        ck_unref(ckpts[best].slot);
        ckpts.erase(ckpts.begin() + long(best));
        while (ck_free.empty() && !saved.empty()) drop_saved(0);
        if (ck_free.empty()) return;
    }
    const int slot = ck_free.back();
    ck_free.pop_back();
    ck_ref[size_t(slot)] = 1;
    for (int g = 0; g < 2; ++g) {
        float* h = ck_mem[size_t(slot)][size_t(g)];
        for (auto& bk : blk[g])
            if (bk->gdp_state) {
                dv[g].q->memcpy(h, bk->gdp_state, GL::kStateFloats * 4);
                dv[g].q->memcpy(h + GL::kStateFloats, bk->gdp_xlog, nx * 4);
                h += nl;
            }
    }
    ckpts.push_back({pos, slot});
}

int TpEngine::begin(const std::vector<int32_t>& prompt, int hint) {
    Impl& m = *p_;
    if (!m5_fast() || int(m.hist.size()) != m.pos || m.timeouts != m.ck_timeouts) reset();
    m.ck_timeouts = m.timeouts;
    // The conversation that shares the longest start with this prompt, down to a saved state
    auto shared = [&](const std::vector<int32_t>& h) {
        const int lim = int(std::min(h.size(), prompt.size() - 1));
        int L = 0;
        while (L < lim && h[size_t(L)] == prompt[size_t(L)]) ++L;
        return L;
    };
    auto usable = [](const std::vector<Impl::Ckpt>& c, int L) {
        int best = 0;
        for (const auto& x : c) if (x.pos <= L) best = x.pos;
        return best;
    };
    int L = shared(m.hist), at = usable(m.ckpts, L), from = -1;
    for (int i = int(m.saved.size()) - 1; i >= 0; --i) {
        const int l = shared(m.saved[size_t(i)].hist), a = usable(m.saved[size_t(i)].ckpts, l);
        if (a > at) at = a, L = l, from = i;
    }
    const std::vector<int> cuts{std::min(hint, L), std::max(hint, L)};
    // A prompt that goes on from (nearly) the end of a conversation takes it over; one that shares only its start leaves it as it is.
    auto goes_on = [&](int len) { return at * 4 >= len * 3 || len - at < 512; };
    if (from >= 0) {
        Impl::Conv c = m.saved[size_t(from)];  // a copy of the lists; its references are taken below
        for (int g = 0; g < 2; ++g) {
            c.pages[size_t(g)].resize(size_t((at + k::KvView::kPage - 1) / k::KvView::kPage));
            for (int32_t p : c.pages[size_t(g)]) m.dv[g].kv.retain(p);
        }
        while (!c.ckpts.empty() && c.ckpts.back().pos > at) c.ckpts.pop_back();
        for (const auto& x : c.ckpts) ++m.ck_ref[size_t(x.slot)];
        if (goes_on(int(c.hist.size()))) m.drop_saved(size_t(from));
        else std::rotate(m.saved.begin() + from, m.saved.begin() + from + 1, m.saved.end());  // most recently used
        m.stash();
        m.drop_ckpts(-1);
        for (int g = 0; g < 2; ++g) {
            m.dv[g].kvseq.release(m.dv[g].kv);
            m.dv[g].kvseq.adopt(m.dv[g].kv, c.pages[size_t(g)]);
            for (int32_t p : c.pages[size_t(g)]) m.dv[g].kv.release(p);
        }
        m.ckpts = std::move(c.ckpts);
        m.hist = std::move(c.hist);
    } else if (at == 0 || !goes_on(m.pos)) {
        m.stash();
    }
    m.drop_ckpts(at > 0 ? at : -1);
    if (m.ckpts.empty()) {
        m.clear_current();
    } else {
        const auto ck = m.ckpts.back();
        constexpr size_t nx = size_t(3) * GL::kConvChannels, nl = GL::kStateFloats + nx;
        for (int g = 0; g < 2; ++g) {
            const float* h = m.ck_mem[size_t(ck.slot)][size_t(g)];
            for (auto& bk : m.blk[g])
                if (bk->gdp_state) {
                    m.dv[g].q->memcpy(bk->gdp_state, h, GL::kStateFloats * 4);
                    m.dv[g].q->memcpy(bk->gdp_xlog, h + GL::kStateFloats, nx * 4);
                    h += nl;
                }
            m.dv[g].q->wait();  // the slot may be given away and rewritten
        }
        m.pos = ck.pos;
        m.hist.resize(size_t(ck.pos));
        m.pend_p0 = m.pend_m = m.gdp_pending = 0;
        m.pend_tok.clear();
        m.spec = {};
        m.own_tail();
    }
    m.cuts = cuts;
    return m.pos;
}

void TpEngine::end(int drop) {
    Impl& m = *p_;
    if (!m5_fast() || !m.blk[0][0] || m.timeouts != m.ck_timeouts) return;
    if (drop > 0 && drop < m.gdp_pending) {
        m.pos -= drop;
        m.gdp_pending -= drop;
        m.hist.resize(size_t(m.pos));
        m.pend_m = 0;
        m.pend_tok.clear();
    }
    if (m.pos - (m.ckpts.empty() ? 0 : m.ckpts.back().pos) < 32) return;
    m.flush_gdp();
    m.save_ckpt();
}

// M prompt rows at positions base.. through the trunk, plus the drafter's cache rows for them (toks[M] must be the next token).
// The same steps as submit_mt's fused path; no output head. Returns the number of all-reduces.
int TpEngine::Impl::submit_wide(int g, const int32_t* toks, int M, int base, int seq, std::vector<std::pair<const char*, sycl::event>>* evs) {
    auto P = [&](const char* cat, sycl::event e) {
        if (evs) evs->emplace_back(cat, std::move(e));
    };
    TDev& d = dv[g];
    TDev& peer = dv[1 - g];
    WBuf& w = wb[g];
    sycl::queue& q = *d.q;
    auto& bl = blk[g];
    const float eps = cfg.norm_eps;
    const int E = cfg.experts_per_tok, nmax = base + M, nb = int(bl.size());
    const bool sparse = nmax > k::mqa::kTopK;
    constexpr int ldu = kRed, NQ = NHA * k::mqa::kD;
    int32_t* nrow = w.nrow;
    P("w misc", q.parallel_for(sycl::range<1>(size_t(M)), [=](sycl::id<1> i) { nrow[i] = base + 1 + int(i[0]); }));
    P("w misc", k::embed_wide(q, embed_host, toks, w.S, D, M));

    const size_t words = size_t(w.P) * kRed / 2, ring = std::min<size_t>(4, mail_cap / words);
    if (ring < 3) throw std::runtime_error("tp: prompt chunk too large for the mailbox");
    int red = 0;
    auto AR = [&](float* x, int n, int ld) {
        const size_t off = size_t(seq + red) % ring * words;
        P("w send", k::mail_send_wide(q, x, n, ld, M, peer.mail_inbox + off));
        P("w recv", k::mail_recv_wide(q, x, n, ld, M, d.mail_inbox + off, err_host));
        ++red;
    };
    auto GW = [&](const char* cat, const Mat& mat, const k::ActQ8& a, float* y, int ldy) { P(cat, k::gemm_w8a8_wide(q, mat.qs, mat.dT, a, y, ldy, mat.N)); };
    auto step = [&](const k::WriteCoef* wc, const float* u2, const k::ReadCoef& r1, const float* nw1, float* x1, const TBlock* rt) {
        P("w residual", k::wide_step<true>(q, w.S, wc ? *wc : k::WriteCoef{}, wc ? w.u : nullptr, ldu, u2, r1, nw1, x1, w.aq, rt != nullptr, rt ? rt->moe_read : k::ReadCoef{},
                                           rt ? rt->moe_pre_norm : nullptr, w.aq2, D, eps, M));
    };
    const k::ReadCoef ro{{readout[0], readout[1], readout[2]}};
    auto write_then_next = [&](const k::WriteCoef& wc, const float* u2, int bi) {
        if (bi + 1 < nb) {
            TBlock& n = *bl[size_t(bi + 1)];
            step(&wc, u2, n.attn_read, n.attn_norm, n.spec.mixer == MixerKind::GDP ? nullptr : w.x, n.moe_ordinal >= 0 ? &n : nullptr);
        } else {
            step(&wc, u2, ro, final_norm[g], w.x, nullptr);
        }
    };

    for (int bi = 0; bi < nb; ++bi) {
        TBlock& b = *bl[size_t(bi)];
        const bool moe = b.moe_ordinal >= 0;
        if (bi == 0) step(nullptr, nullptr, b.attn_read, b.attn_norm, b.spec.mixer == MixerKind::GDP ? nullptr : w.x, moe ? &b : nullptr);
        const int J = k::WideMoe::jobs(M, E);
        if (moe) {
            GW("w router", b.gate_down, w.aq2, w.gz, 1280);
            P("w router", k::router_wide<10>(q, w.gz, 1280, b.router_bias, cfg.routed_scale, w.moe.ids, w.moe.gw, M));
            P("w jobs", k::moe_jobs(q, w.moe, b.slot_table, M, E));
            P("w jobs", k::pack_jobs(q, w.moe, w.gz + 512, 1280, J));
        }
        if (b.spec.mixer == MixerKind::GDP) {
            GW("w gdp gemm", b.gdp_proj, w.aq, w.proj, GL::kProjRows);
            P("w gdp prep", k::gdp_prep_wide<NHG>(q, w.proj, GL::kProjRows, b.gdp_xlog, b.gdp_small, w.gdp, M));
            P("w gdp scan", k::gdp_scan_wide<NHG>(q, b.gdp_state, w.gdp, M));
            P("w gdp post", k::gdp_post_wide<NHG>(q, w.proj, GL::kProjRows, b.gdp_xlog, b.gdp_small, w.gdp, w.aq, M));
            GW("w gdp gemm", b.gdp_wo, w.aq, w.u, ldu);
        } else {
            GW("w attn gemm", b.attn_qkvi, w.aq, w.proj, kAttnRows);
            const k::KvView kvv = d.kv.view(d.kvseq.table(), b.kv_layer);
            P("w attn store", k::attn_store_kv<NHA>(q, w.proj, b.idx_kn_w, b.idx_kn_b, cfg.dsa_norm_eps, kvv, k::mqa::RowN(nullptr, nrow), w.wi, M, kAttnRows));
            if (sparse) {
                P("w attn index", k::layernorm(q, w.x, b.idx_qn_w, b.idx_qn_b, w.xn, D, cfg.dsa_norm_eps, M));
                P("w attn index", k::quant_wide(q, w.xn, D, D, w.aq, M));
                GW("w attn gemm", b.idx_wq_b, w.aq, w.qi, 512);
            }
            for (int a = 0; a < M; a += WBuf::WA) {
                const int m = std::min(WBuf::WA, M - a), ngrid = base + a + m;
                k::MqaScratch s = *w.mqs;
                s.nrow = nrow + a;
                const int32_t* rows = nullptr;
                if (ngrid > k::mqa::kTopK) {
                    P("w attn index", k::indexer_scores_wide(q, w.qi + size_t(a) * 512, w.wi + size_t(a) * 4, kvv, ngrid, s.scores, m));
                    P("w attn topk", k::topk_select(q, s, ngrid, {}, m));
                    rows = s.rows;
                }
                P("w attn core", k::mqa_partial_big(q, w.proj + size_t(a) * kAttnRows, kvv, rows, s.nrow, ngrid, s.part_o, s.part_ml, m, kAttnRows));
                P("w attn core", k::mqa_combine_wide(q, s.part_o, s.part_ml, s.nrow, w.mix + size_t(a) * NQ, m, NQ));
            }
            P("w attn store", k::quant_wide(q, w.mix, NQ, NQ, w.aq, M));
            GW("w attn gemm", b.attn_wo, w.aq, w.u, ldu);
        }
        AR(w.u, D, ldu);
        if (b.spec.ffn == FfnKind::None) {
            write_then_next(b.attn_write, nullptr, bi);
            continue;
        }
        step(&b.attn_write, nullptr, b.ffn_read, b.ffn_norm, nullptr, nullptr);
        const Mat &w1 = moe ? b.sh_w1 : b.ffn_w1, &w2 = moe ? b.sh_w2 : b.ffn_w2;
        GW("w ffn", w1, w.aq, w.t, b.ffn_hidden);
        P("w act", k::act_q8<true>(q, w.t, b.ffn_hidden, cfg.act_clamp, w.aq, M));
        GW("w ffn", w2, w.aq, w.u, ldu);
        if (!moe) {
            AR(w.u, D, ldu);
            write_then_next(b.ffn_write, nullptr, bi);
            continue;
        }
        for (int u0 = 0; u0 < J; u0 += w.moe.slice) {
            const int c = std::min(w.moe.slice, J - u0);
            P("w expert up", k::expert_up_pk<8, 2, 1, 2>(q, w.moe.slot, w.moe.n, c, w.moe.zp, w.moe.hp, cfg.act_clamp, u0, 48 * 256));
            P("w expert down", k::expert_down_pk<8, 2, 1, 4, 2, 0, true>(q, w.moe.slot, w.moe.n, nullptr, c, w.moe.hp, 16, 0, w.moe.yp, u0, w.moe.tok, w.moe.pair));
        }
        P("w combine", k::combine_wide<10>(q, w.moe, w.u + D, kRed, M));
        AR(w.u, kRed, kRed);
        P("w residual", k::norm_q8<true>(q, w.u + D, kRed, b.routed_norm, nullptr, w.aq, 768, eps, M));
        GW("w latent up", b.latent_up, w.aq, w.u2, D);
        write_then_next(b.ffn_write, w.u2, bi);
    }
    if (has_mtp) {  // the drafter's cache needs its input rows only: K, V and index key of its one attention layer
        TBlock& b = *mtp[g];
        if (g == 0) {
            P("w mtp", k::embed_rows(q, embed_host, toks + 1, w.u2, D, M));
            P("w mtp", k::norm_q8<true>(q, w.u2, D, mtp_norm_in[0], nullptr, w.aq, D, eps, M));
        } else {
            P("w mtp", k::norm_q8<true>(q, w.x, D, mtp_norm_in[1], nullptr, w.aq, D, eps, M));
        }
        GW("w mtp", mtp_linear_half[g], w.aq, w.u2, D);
        AR(w.u2, D, D);
        P("w mtp", k::norm_q8<true>(q, w.u2, D, b.attn_norm, nullptr, w.aq, D, eps, M));
        P("w mtp", k::gemm_w8a8_wide(q, b.attn_qkvi.qs, b.attn_qkvi.dT, w.aq, w.proj + NQ, kAttnRows, kAttnRows - NQ, NQ, kAttnRows));
        P("w mtp", k::attn_store_kv<NHA>(q, w.proj, b.idx_kn_w, b.idx_kn_b, cfg.dsa_norm_eps, d.kv.view(d.kvseq.table(), b.kv_layer), k::mqa::RowN(nullptr, nrow), w.wi, M, kAttnRows));
    }
    return red;
}

void TpEngine::forward_wide(const std::vector<int32_t>& toks, std::vector<float>& all) {
    Impl& m = *p_;
    const int M = int(toks.size()) - 1;  // the last token is only the drafter's next token
    if (!m.wb[0].P || M > m.wb[0].P) throw std::runtime_error("forward_wide: chunk too large");
    m.flush_gdp();
    std::copy(toks.begin(), toks.end(), m.wide_tok);
    for (int g = 0; g < 2; ++g) m.kv_ensure(g, m.pos + M);
    int n = 0;
    for (int g = 0; g < 2; ++g) n = m.submit_wide(g, m.wide_tok, M, m.pos, m.wide_seq, nullptr);
    m.wide_seq += n;
    const size_t vh = size_t(m.cfg.vocab / 2);
    all.resize(size_t(M) * 2 * vh);
    for (int g = 0; g < 2; ++g) {
        TDev& d = m.dv[g];
        for (int r = 0; r < M; r += kMaxM) {
            const int c = std::min(kMaxM, M - r);
            k::quantize_act_q8(*d.q, m.wb[g].x + size_t(r) * D, D, c, D, d.aq);
            m.lm[g].mm_xmx(*d.q, d.aq, d.logits, int(vh));
            for (int i = 0; i < c; ++i) d.q->memcpy(all.data() + (size_t(r + i) * 2 + size_t(g)) * vh, d.logits + size_t(i) * vh, vh * 4);
            d.q->wait();
        }
    }
    if (*m.err_host) throw std::runtime_error("forward_wide: all-reduce timed out");
    m.pos += M;
}

void TpEngine::set_between(std::function<bool()> f) { p_->between = std::move(f); }
int TpEngine::set_wide_min(int rows) { return std::exchange(p_->wide_min, rows); }

int32_t TpEngine::prefill(const std::vector<int32_t>& toks, std::vector<float>* logits_out) {
    Impl& m = *p_;
    if (toks.empty()) throw std::runtime_error("prefill: empty tokens");
    if (m.pos + int(toks.size()) > m.opt.ctx) throw std::runtime_error("context full");

    // Fast batched TP2 XMX prefill in chunks of 12 tokens when all dense mats use XMX!
    const int chunk = m.use_mail ? ((m.use_xmx_moe && m.opt.w8 && m.opt.tp_w8_router) ? 12 : 6) : 1;
    int32_t next = 0;
    int32_t out_toks[kMaxM];
    size_t off = 0;
    // Everything but the last token in large chunks, two in flight; the small step below then gives the logits and the pending drafter row.
    if (m.wb[0].P && int(toks.size()) - 1 >= m.wide_min) {
        m.flush_gdp();
        std::copy(toks.begin(), toks.end(), m.wide_tok);
        sycl::event done[2][2];
        std::vector<std::pair<const char*, sycl::event>> evs;
        for (int c = 0; int(toks.size() - 1 - off) >= m.wide_min; ++c) {
            if (m.between && !m.between()) {
                for (int g = 0; g < 2; ++g) m.dv[g].q->wait();
                return -1;
            }
            int M = int(std::min<size_t>(size_t(m.wb[0].P), toks.size() - 1 - off));
            for (int cut : m.cuts)
                if (cut - m.pos >= m.wide_min && cut < m.pos + M) M = cut - m.pos;
            for (int g = 0; g < 2; ++g) m.kv_ensure(g, m.pos + M);
            int n = 0;
            for (int g = 0; g < 2; ++g) {
                n = m.submit_wide(g, m.wide_tok + off, M, m.pos, m.wide_seq, m.opt.profile ? &evs : nullptr);
                done[c & 1][g] = m.dv[g].q->ext_oneapi_submit_barrier();
            }
            m.wide_seq += n;
            if (c > 0)
                for (auto& e : done[(c - 1) & 1]) e.wait();
            for (int i = 0; i < M; ++i) m.hist.push_back(toks[off + size_t(i)]);
            m.pos += M;
            off += size_t(M);
            if (std::find(m.cuts.begin(), m.cuts.end(), m.pos) != m.cuts.end() || m.pos - (m.ckpts.empty() ? 0 : m.ckpts.back().pos) >= 4096) m.save_ckpt();
        }
        if (m.pos - (m.ckpts.empty() ? 0 : m.ckpts.back().pos) >= 64) m.save_ckpt();  // the prompt but for its last token: the next turn starts here at the latest
        for (int g = 0; g < 2; ++g) m.dv[g].q->wait();
        if (*m.err_host) {
            *m.err_host = 0;
            if (++m.timeouts <= 3) std::fprintf(stderr, "[tp] WARNING: all-reduce timed out while reading a prompt (pos %d)\n", m.pos);
        }
        if (m.opt.profile) m.profile_add(evs);
    }
    for (; off < toks.size(); ) {
        const int M = int(std::min<size_t>(size_t(chunk), toks.size() - off));
        const bool is_last = (off + size_t(M) == toks.size());
        for (int i = 0; i < M; ++i) m.tok_host[i] = toks[off + size_t(i)];
        m.run_trunk(M, m.pos, false, false, is_last ? logits_out : nullptr, out_toks);
        next = out_toks[M - 1];

        // Fill MTP KV cache for positions [m.pos .. m.pos + M - 1] whose next token is already known
        if (m.has_mtp) {
            const int known = is_last ? (M - 1) : M;
            if (known > 0) {
                if (!m5_fast()) m.dv[1].q->memcpy(m.dv[1].mtpH, m.dv[1].pHm, size_t(known) * D * sizeof(float)).wait();
                for (int i = 0; i < known; ++i) m.mtp_tok_host[i] = toks[off + size_t(i) + 1];
                m.run_mtp(known, m.pos, false, false);
            }
            if (is_last) {
                // Keep the final prompt token's post-norm hidden as pending for the first spec_round
                if (!m5_fast() || M > 1) m.dv[1].q->memcpy(m5_fast() ? m.dv[1].pHm : m.dv[1].mtpH, m.dv[1].pHm + size_t(M - 1) * D, D * sizeof(float)).wait();
                m.pend_p0 = m.pos + M - 1;
                m.pend_m = 1;
                m.pend_tok.clear();
            }
        }
        for (int i = 0; i < M; ++i) m.hist.push_back(toks[off + size_t(i)]);
        m.pos += M;
        off += size_t(M);
    }
    return next;
}

std::vector<int32_t> TpEngine::Impl::spec_round_tree(int32_t tn) {
    const int T = (opt.tp_tree >= 12) ? 12 : (opt.tp_tree >= 10 ? 10 : (opt.tp_tree >= 8 ? 8 : std::clamp(opt.tp_tree, 5, 7)));
    const int n = pos;
    if (n + T > opt.ctx) throw std::runtime_error("context full");

    hist.push_back(tn);
    const double t0 = now_ms_tp();

    // 1) Try lossless N-gram suffix lookup first (fast linear verify on repeated spans!)
    auto lk = suffix_lookup(std::min(5, kMaxM - 1));
    if (!lk.empty()) {
        for (int i = 0; i < pend_m - 1; ++i) mtp_tok_host[i] = pend_tok[size_t(i)];
        mtp_tok_host[pend_m - 1] = tn;
        run_mtp(pend_m, pend_p0, false, false);
        const double t1 = now_ms_tp();
        const int Dd = int(lk.size());
        const int M = Dd + 1;
        tok_host[0] = tn;
        for (int j = 0; j < Dd; ++j) tok_host[j + 1] = lk[size_t(j)];
        int32_t vfy[kMaxM];
        run_trunk(M, n, true, false, nullptr, vfy);
        int acc = 0;
        while (acc < Dd && lk[size_t(acc)] == vfy[acc]) ++acc;
        std::vector<int32_t> out(lk.begin(), lk.begin() + acc);
        out.push_back(vfy[acc]);
        for (int j = 0; j < acc; ++j) hist.push_back(lk[size_t(j)]);
        if (acc < Dd) {
            for (int g = 0; g < 2; ++g) {
                sycl::queue& q = *dv[g].q;
                for (auto& bp : blk[g]) {
                    if (!bp->snap_state) continue;
                    q.memcpy(bp->gdp_state, bp->snap_state + size_t(acc) * GL::kStateFloats, GL::kStateFloats * 4);
                    q.memcpy(bp->gdp_conv, bp->snap_conv + size_t(acc) * GL::kConvStateFloats, GL::kConvStateFloats * 4);
                }
            }
        }
        dv[1].q->memcpy(dv[1].mtpH, dv[1].pHm, size_t(acc + 1) * D * sizeof(float));
        dv[0].q->wait();
        dv[1].q->wait();
        pend_p0 = n;
        pend_m = acc + 1;
        pend_tok.assign(out.begin(), out.end() - 1);
        pos = n + acc + 1;
        const double t2 = now_ms_tp();
        spec.rounds++;
        spec.drafted += Dd;
        spec.accepted += acc;
        spec.emitted += acc + 1;
        spec.ms_draft += (t1 - t0);
        spec.ms_verify += (t2 - t1);
        return out;
    }

    // 2) Build Top-2 Speculative Draft Tree (8, 10, or 12 nodes in 3-4 batched MTP calls!)
    int32_t t_tok[kMaxM], t_par[kMaxM];
    uint32_t t_mask[kMaxM];
    t_tok[0] = tn;
    t_par[0] = -1;
    t_mask[0] = 1u;

    auto gather_mtp_h = [&](std::initializer_list<int32_t> idxs) {
        int cnt = 0;
        for (int32_t v : idxs) mtp_gather_host[cnt++] = v;
        dv[1].q->memcpy(dv[1].mtp_gather, mtp_gather_host, size_t(cnt) * sizeof(int32_t));
        k::gather_rows_f32(*dv[1].q, dv[1].mtpH_tree, dv[1].mtp_gather, dv[1].mtpH, D, cnt).wait();
    };

    // MTP Step 1: pending confirmed positions -> Top-2 children (nodes 1, 2)
    for (int i = 0; i < pend_m - 1; ++i) mtp_tok_host[i] = pend_tok[size_t(i)];
    mtp_tok_host[pend_m - 1] = tn;
    int32_t d1_a = 0, d1_b = 0;
    run_mtp_ex(pend_m, pend_p0, true, false, /*top2=*/true, /*use_tree=*/false, &d1_a, &d1_b);
    t_tok[1] = d1_a; t_par[1] = 0; t_mask[1] = t_mask[0] | (1u << 1);
    t_tok[2] = d1_b; t_par[2] = 0; t_mask[2] = t_mask[0] | (1u << 2);

    const int mtp_base = pend_p0 + pend_m;
    tree_base_host[1] = mtp_base;
    int M = 3;

    if (T <= 7) {
        // Zero-extra-draft-cost spine trees (Tree-5/6/7): ONLY 3 M=1 MTP calls total (~1.45 ms!),
        // capturing free top-2 backup siblings along the main spine!
        mtp_tok_host[0] = d1_a;
        int32_t d2_a = 0, d2_b = 0;
        run_mtp_ex(1, mtp_base, true, /*use_mtp_h=*/true, /*top2=*/(T >= 6), /*use_tree=*/false, &d2_a, &d2_b);
        t_tok[M] = d2_a; t_par[M] = 1; t_mask[M] = t_mask[1] | (1u << M);
        const int n2a = M++;
        if (T >= 6) {
            t_tok[M] = d2_b; t_par[M] = 1; t_mask[M] = t_mask[1] | (1u << M);
            ++M;
        }
        mtp_tok_host[0] = d2_a;
        int32_t d3_a = 0, d3_b = 0;
        run_mtp_ex(1, mtp_base + 1, true, /*use_mtp_h=*/true, /*top2=*/(T >= 7), /*use_tree=*/false, &d3_a, &d3_b);
        t_tok[M] = d3_a; t_par[M] = n2a; t_mask[M] = t_mask[n2a] | (1u << M);
        ++M;
        if (T >= 7) {
            t_tok[M] = d3_b; t_par[M] = n2a; t_mask[M] = t_mask[n2a] | (1u << M);
            ++M;
        }
    } else {
    dv[1].q->memcpy(dv[1].mtpH_tree, dv[1].mtp_h, D * sizeof(float)).wait();
    // MTP Step 2 (M=2 batched): nodes 1, 2 -> Top-2 each (nodes 3, 4, 5 [, 6])
    gather_mtp_h({0, 0});
    mtp_tok_host[0] = d1_a;
    mtp_tok_host[1] = d1_b;
    mtp_tree_mask_host[0] = (1u << 0);
    mtp_tree_mask_host[1] = (1u << 1);
    int32_t s2_t1[2], s2_t2[2];
    run_mtp_ex(2, mtp_base, true, false, /*top2=*/true, /*use_tree=*/true, s2_t1, s2_t2);
    dv[1].q->memcpy(dv[1].mtpH_tree + size_t(1) * D, dv[1].mtp_h, size_t(2) * D * sizeof(float)).wait();
    t_tok[3] = s2_t1[0]; t_par[3] = 1; t_mask[3] = t_mask[1] | (1u << 3);
    t_tok[4] = s2_t2[0]; t_par[4] = 1; t_mask[4] = t_mask[1] | (1u << 4);
    t_tok[5] = s2_t1[1]; t_par[5] = 2; t_mask[5] = t_mask[2] | (1u << 5);

    M = 6;
    if (T == 8) {
        // MTP Step 3 (M=2 batched): extend nodes 3 and 5 -> nodes 6, 7 (8-node depth-3 tree!)
        gather_mtp_h({1, 2});
        mtp_tok_host[0] = t_tok[3];
        mtp_tok_host[1] = t_tok[5];
        mtp_tree_mask_host[0] = (1u << 0) | (1u << 2);
        mtp_tree_mask_host[1] = (1u << 1) | (1u << 3);
        int32_t s3_t1[2];
        run_mtp_ex(2, mtp_base + 2, true, false, /*top2=*/false, /*use_tree=*/true, s3_t1, nullptr);
        t_tok[6] = s3_t1[0]; t_par[6] = 3; t_mask[6] = t_mask[3] | (1u << 6);
        t_tok[7] = s3_t1[1]; t_par[7] = 5; t_mask[7] = t_mask[5] | (1u << 7);
        M = 8;
    } else {
        // Node 6 = 2nd child of node 2
        t_tok[6] = s2_t2[1]; t_par[6] = 2; t_mask[6] = t_mask[2] | (1u << 6);
        // MTP Step 3 (M=3 batched): extend nodes 3, 4, 5 -> nodes 7, 8, 9 (10-node depth-3 tree!)
        gather_mtp_h({1, 1, 2});
        mtp_tok_host[0] = t_tok[3];
        mtp_tok_host[1] = t_tok[4];
        mtp_tok_host[2] = t_tok[5];
        mtp_tree_mask_host[0] = (1u << 0) | (1u << 2);
        mtp_tree_mask_host[1] = (1u << 0) | (1u << 3);
        mtp_tree_mask_host[2] = (1u << 1) | (1u << 4);
        int32_t s3_t1[3];
        run_mtp_ex(3, mtp_base + 2, true, false, /*top2=*/false, /*use_tree=*/true, s3_t1, nullptr);
        t_tok[7] = s3_t1[0]; t_par[7] = 3; t_mask[7] = t_mask[3] | (1u << 7);
        t_tok[8] = s3_t1[1]; t_par[8] = 4; t_mask[8] = t_mask[4] | (1u << 8);
        t_tok[9] = s3_t1[2]; t_par[9] = 5; t_mask[9] = t_mask[5] | (1u << 9);
        M = 10;
        if (T >= 12) {
            dv[1].q->memcpy(dv[1].mtpH_tree + size_t(3) * D, dv[1].mtp_h, size_t(3) * D * sizeof(float)).wait();
            // MTP Step 4 (M=2 batched): extend nodes 7, 8 -> nodes 10, 11 (12-node depth-4 tree!)
            gather_mtp_h({3, 4});
            mtp_tok_host[0] = t_tok[7];
            mtp_tok_host[1] = t_tok[8];
            mtp_tree_mask_host[0] = (1u << 0) | (1u << 2) | (1u << 5);
            mtp_tree_mask_host[1] = (1u << 0) | (1u << 3) | (1u << 6);
            int32_t s4_t1[2];
            run_mtp_ex(2, mtp_base + 5, true, false, /*top2=*/false, /*use_tree=*/true, s4_t1, nullptr);
            t_tok[10] = s4_t1[0]; t_par[10] = 7; t_mask[10] = t_mask[7] | (1u << 10);
            t_tok[11] = s4_t1[1]; t_par[11] = 8; t_mask[11] = t_mask[8] | (1u << 11);
            M = 12;
        }
    }
    }
    const double t1 = now_ms_tp();

    // 3) Verify ALL M tree nodes in ONE graph-captured TP2 XMX forward pass!
    for (int i = 0; i < M; ++i) {
        tok_host[i] = t_tok[i];
        tree_parent_host[i] = t_par[i];
        tree_mask_host[i] = t_mask[i];
    }
    tree_base_host[0] = n;
    int32_t vfy[kMaxM];
    run_trunk(M, n, /*save_snap=*/true, /*use_tree=*/true, nullptr, vfy);

    // 4) 100% lossless greedy tree walk
    int cur = 0;
    std::vector<int32_t> path{0};
    std::vector<int32_t> out;
    while (true) {
        const int32_t want = vfy[cur];
        int next_node = -1;
        for (int c = cur + 1; c < M; ++c) {
            if (t_par[c] == cur && t_tok[c] == want) {
                next_node = c;
                break;
            }
        }
        out.push_back(want);
        if (next_node < 0) break;
        path.push_back(next_node);
        cur = next_node;
    }
    const int acc = int(path.size()) - 1;
    for (int k = 0; k < acc; ++k) hist.push_back(out[size_t(k)]);

    // 5) Restore exact GDP state of winning leaf `cur`, compact accepted KV rows, gather MTP carry
    bool need_compact = false;
    for (int k = 0; k <= acc; ++k) {
        path_host[k] = path[size_t(k)];
        if (k > 0 && path[size_t(k)] != k) need_compact = true;
    }
    for (int g = 0; g < 2; ++g) {
        sycl::queue& q = *dv[g].q;
        if (cur != M - 1) {
            for (auto& bp : blk[g]) {
                if (!bp->snap_state) continue;
                q.memcpy(bp->gdp_state, bp->snap_state + size_t(cur) * GL::kStateFloats, GL::kStateFloats * 4);
                q.memcpy(bp->gdp_conv, bp->snap_conv + size_t(cur) * GL::kConvStateFloats, GL::kConvStateFloats * 4);
            }
        }
        if (need_compact) {
            q.memcpy(dv[g].path_dev, path_host, size_t(acc + 1) * sizeof(int32_t));
            for (auto& bp : blk[g]) {
                if (bp->kv_layer < 0) continue;
                k::kv_compact_rows(q, dv[g].kv.view(dv[g].kvseq.table(), bp->kv_layer), n, dv[g].path_dev, acc);
            }
        }
    }
    if (!need_compact) {
        dv[1].q->memcpy(dv[1].mtpH, dv[1].pHm, size_t(acc + 1) * D * sizeof(float));
    } else {
        k::gather_rows_f32(*dv[1].q, dv[1].pHm, dv[1].path_dev, dv[1].mtpH, D, acc + 1);
    }
    dv[0].q->wait();
    dv[1].q->wait();

    pend_p0 = n;
    pend_m = acc + 1;
    pend_tok.assign(out.begin(), out.end() - 1);
    pos = n + acc + 1;

    const double t2 = now_ms_tp();
    spec.rounds++;
    spec.drafted += (T >= 12 ? 4 : 3);  // max tree depth
    spec.accepted += acc;
    spec.emitted += acc + 1;
    spec.ms_draft += (t1 - t0);
    spec.ms_verify += (t2 - t1);
    if (acc >= 0 && acc < 5) spec.depth_hist[acc]++;
    return out;
}

std::vector<int32_t> TpEngine::spec_round_sampled(int32_t tn, const TpPick& pick) {
    Impl& m = *p_;
    if (!can_sample_spec()) throw std::runtime_error("tp: sampled drafting needs the two-pass output head");
    // rows below max + T log(pfloor) are never picked; the W4 screen may misplace a row by up to screen_delta
    *m.samp_delta = m.screen_delta - pick.temperature * std::log(std::max(pick.pfloor, 1e-4f));
    m.pick = &pick;
    try {
        auto r = spec_round(tn);
        m.pick = nullptr;
        return r;
    } catch (...) {
        m.pick = nullptr;
        throw;
    }
}

const std::vector<int32_t>& TpEngine::last_round() const { return p_->last_round; }

void TpEngine::set_ban(int32_t token) { p_->ban = token; }

bool TpEngine::can_sample_spec() const { return p_->has_mtp && p_->lm_screen[0].s4 && p_->opt.tp_tree < 5; }

std::vector<int32_t> TpEngine::spec_round(int32_t tn) {
    Impl& m = *p_;
    if (!m.has_mtp) throw std::runtime_error("tp spec_round: MTP disabled");
    if (m.opt.tp_tree >= 5) return m.spec_round_tree(tn);
    const int maxD = std::clamp(m.opt.mtp, 1, 7);
    const int n = m.pos;
    if (n + (m.pick ? Impl::kCopyMax : maxD) + 1 > m.opt.ctx) throw std::runtime_error("context full");

    // Append tn temporarily for suffix lookup
    m.hist.push_back(tn);

    const double t0 = now_ms_tp();
    std::vector<int32_t> drafts;
    std::vector<float> ps;
    std::vector<std::vector<std::pair<int32_t, float>>> rs, qs;  // per draft: the distribution it was drawn from; the drafter's own
    const float alpha = m.pick && m.pick->alpha >= 0 ? m.pick->alpha : m.couple_alpha;
    const float conf_keep = m.pick && m.pick->keep >= 0 ? m.pick->keep : m.conf_keep, conf_send = m.pick && m.pick->send >= 0 ? m.pick->send : m.conf_send;
    const bool drawn = m.pick && m.pick->couple && alpha > 0.f && m5_fast();
    // The draft of the step just run, and the chance that it stays (the overlap of the drafter's distribution with the one drawn from)
    auto next_draft = [&](int32_t best) -> int32_t {
        if (!drawn) { ps.push_back(m.draft_p); return best; }
        const float a = alpha / std::max(0.05f, m.pick->temperature);
        auto r = m.draft_q;
        double z = 0, zt = 0, keep = 0;
        for (auto& x : r) zt += std::pow(double(x.second), 1.0 / std::max(0.05f, m.pick->temperature)), x.second = float(std::pow(double(x.second) / m.draft_p, double(a))), z += x.second;
        for (auto& x : r) x.second = float(x.second / z);
        for (size_t i = 0; i < r.size(); ++i) keep += std::min(double(r[i].second), m.pick->temperature == 1.f ? double(m.draft_q[i].second) : std::pow(double(m.draft_q[i].second), 1.0 / std::max(0.05f, m.pick->temperature)) / zt);
        double u = m.pick->uniform();
        size_t at = 0;
        while (at + 1 < r.size() && u >= r[at].second) u -= r[at++].second;
        ps.push_back(float(keep));
        const int32_t t = r[at].first;
        rs.push_back(std::move(r));
        if (m.couple_log) qs.push_back(m.draft_q);
        return t;
    };

    // 1) Try 100% lossless N-gram suffix copy lookup first!
    auto lk = m.suffix_lookup(maxD);
    if (!lk.empty()) {
        // Still keep MTP's KV cache synchronized for pending confirmed positions (no lm_head!)
        for (int i = 0; i < m.pend_m - 1; ++i) m.mtp_tok_host[i] = m.pend_tok[size_t(i)];
        m.mtp_tok_host[m.pend_m - 1] = tn;
        m.run_mtp(m.pend_m, m.pend_p0, false, false);
        drafts = std::move(lk);
    } else {
        const int Dd = m5_fast() ? maxD : m.choose_depth();
        // Run MTP over pending positions -> predicts drafts[0]
        for (int i = 0; i < m.pend_m - 1; ++i) m.mtp_tok_host[i] = m.pend_tok[size_t(i)];
        m.mtp_tok_host[m.pend_m - 1] = tn;
        const int32_t d0 = m.run_mtp(m.pend_m, m.pend_p0, true, false);
        // Copying: the text so far repeats an earlier stretch and the drafter does not object to its next token
        const int copy_min = m.pick && m.pick->copy >= 0 ? int(m.pick->copy) : m.copy_min;
        size_t at = 0;
        int len = 0;
        bool copied = false;
        if (m.pick && copy_min >= 2 && m5_fast() && m.find_copy(copy_min, at, len)) {
            float q0 = !drawn && d0 == m.hist[at] ? m.draft_p : 0.f;
            if (drawn) for (const auto& x : m.draft_q) if (x.first == m.hist[at]) q0 = x.second;
            if (q0 >= 0.25f || len >= 16) {
                const size_t K = std::min<size_t>(size_t(len < 8 ? 4 : len < 16 ? 7 : Impl::kCopyMax), m.hist.size() - at);
                for (size_t i = 0; i < K; ++i) {
                    drafts.push_back(m.hist[at + i]);
                    if (drawn) rs.push_back(std::vector<std::pair<int32_t, float>>(1, {m.hist[at + i], 1.f}));
                    ps.push_back(1.f);
                }
                copied = true;
                ++m.spec.lookups;
            }
        }
        if (!copied) drafts.push_back(next_draft(d0));
        float cum = ps.back();
        // Chained MTP draft steps 1..Dd-1
        for (int j = 1; j < Dd && !copied; ++j) {
            if (cum < conf_keep) break;
            const int p = m.pend_p0 + m.pend_m - 1 + j;
            m.mtp_tok_host[0] = drafts.back();
            const int32_t dj = m.run_mtp(1, p, true, true);
            drafts.push_back(next_draft(dj));
            cum *= ps.back();
        }
        m.n_draft += long(drafts.size());
        while (drafts.size() > 1 && cum < conf_send) {
            drafts.pop_back();
            cum /= ps.back();
            ps.pop_back();
        }
    }
    const double t1 = now_ms_tp();

    // 2) Verify [tn, drafts[0..Dd-1]] in ONE graph-captured TP2 forward pass!
    const int Dd = int(drafts.size());
    const int M = Dd + 1;
    m.tok_host[0] = tn;
    for (int j = 0; j < Dd; ++j) m.tok_host[j + 1] = drafts[size_t(j)];
    int32_t vfy[kMaxM];
    m.last_round.assign(m.tok_host, m.tok_host + M);
    m.run_trunk(M, n, /*save_snap=*/true, /*use_tree=*/false, nullptr, vfy);

    // 3) Lossless verification & GDP rollback
    // Sampled: each row's token is drawn from the target distribution given the drafts before it, and a draft stays only if it is that token,
    // so the output has exactly the distribution of one-token-at-a-time sampling.
    auto target = [&](int r) -> int32_t {
        if (!m.pick) return vfy[r];
        std::vector<std::pair<int32_t, float>> c;
        for (int g = 0; g < 2; ++g) {
            const uint64_t* p = m.cand_host[g] + size_t(r) * k::kMaxCand;
            for (int i = 0; i < std::min(m.cand_n[g][r], k::kMaxCand); ++i) c.push_back({int32_t(uint32_t(p[i])), sycl::bit_cast<float>(uint32_t(p[i] >> 32))});
        }
        if (r < Dd && size_t(r) < rs.size()) return vfy[r] = m.pick->couple(c, vfy[r], drafts[size_t(r)], rs[size_t(r)]);
        return vfy[r] = m.pick->pick(c, vfy[r]);
    };
    if (m.couple_log && m.pick && !qs.empty()) {  // every row's candidates, for tuning off line
        std::fprintf(m.couple_log, "R %d %.3f", Dd, t1 - t0);
        for (int r = 0; r < M; ++r) {
            std::vector<std::pair<float, int32_t>> c;
            for (int g = 0; g < 2; ++g)
                for (int i = 0; i < std::min(m.cand_n[g][r], k::kMaxCand); ++i) {
                    const uint64_t v = m.cand_host[g][size_t(r) * k::kMaxCand + size_t(i)];
                    c.push_back({sycl::bit_cast<float>(uint32_t(v >> 32)), int32_t(uint32_t(v))});
                }
            std::sort(c.rbegin(), c.rend());
            std::fprintf(m.couple_log, " | P");
            for (size_t i = 0; i < std::min<size_t>(c.size(), 40); ++i) std::fprintf(m.couple_log, " %d:%.3f", c[i].second, c[i].first - c[0].first);
            if (r < Dd) {
                std::fprintf(m.couple_log, " D %d Q", drafts[size_t(r)]);
                for (const auto& x : qs[size_t(r)]) std::fprintf(m.couple_log, " %d:%.4f", x.first, x.second);
            }
        }
        std::fprintf(m.couple_log, "\n");
        std::fflush(m.couple_log);
    }
    int acc = 0;
    while (acc < Dd && drafts[size_t(acc)] == target(acc)) ++acc;
    if (acc == Dd) target(acc);

    std::vector<int32_t> out(drafts.begin(), drafts.begin() + acc);
    out.push_back(vfy[acc]);
    for (int j = 0; j < acc; ++j) m.hist.push_back(drafts[size_t(j)]);

    m.gdp_pending = acc + 1;
    if (acc < Dd && !m5_fast()) {
        for (int g = 0; g < 2; ++g) {
            sycl::queue& q = *m.dv[g].q;
            for (auto& bp : m.blk[g]) {
                if (!bp->snap_state) continue;
                q.memcpy(bp->gdp_state, bp->snap_state + size_t(acc) * GL::kStateFloats, GL::kStateFloats * 4);
                q.memcpy(bp->gdp_conv, bp->snap_conv + size_t(acc) * GL::kConvStateFloats, GL::kConvStateFloats * 4);
            }
        }
    }
    // Copy accepted verified trunk hidden rows [0..acc] into GPU1's mtpH for next round
    if (!m5_fast()) {
        m.dv[1].q->memcpy(m.dv[1].mtpH, m.dv[1].pHm, size_t(acc + 1) * D * sizeof(float));
        m.dv[0].q->wait();
        m.dv[1].q->wait();
    }

    m.pend_p0 = n;
    m.pend_m = acc + 1;
    m.pend_tok.assign(out.begin(), out.end() - 1);
    m.pos = n + acc + 1;

    const double t2 = now_ms_tp();
    m.t_draft += t1 - t0;
    m.t_verify[M] += t2 - t1;
    ++m.n_verify[M];
    if (m.conf_log) {
        std::fprintf(m.conf_log, "%d %d %.3f %.3f", Dd, acc, t1 - t0, t2 - t1);
        for (float p : ps) std::fprintf(m.conf_log, " %.4f", p);
        std::fprintf(m.conf_log, "\n");
        std::fflush(m.conf_log);
    }
    constexpr double kEma = 0.1;
    for (int j = 0; j < std::min({acc + 1, Dd, 8}); ++j)
        m.spec_p[j] += kEma * ((j < acc ? 1.0 : 0.0) - m.spec_p[j]);
    m.spec.rounds++;
    m.spec.drafted += Dd;
    m.spec.accepted += acc;
    m.spec.emitted += acc + 1;
    m.spec.ms_draft += (t1 - t0);
    m.spec.ms_verify += (t2 - t1);
    double& cd = m.spec_cost[std::min(Dd, 8) - 1];
    cd = cd > 0.0 ? cd + 0.2 * ((t2 - t0) - cd) : (t2 - t0);
    if (Dd >= 1 && Dd <= 5) m.spec.depth_hist[Dd - 1]++;
    return out;
}

void TpEngine::print_profile() const {
    const Impl& m = *p_;
    if (!m.prof_steps) return;
    double tot = 0;
    for (auto& [c, s] : m.prof) tot += s.first;
    if (m.un_n > 0) std::fprintf(stderr, "[tp profile] unique experts per block (M > 1): %.1f\n", m.un_sum / m.un_n);
    std::fprintf(stderr, "[tp profile] %d steps, device time per step summed over both GPUs:\n", m.prof_steps);
    for (auto& [c, s] : m.prof)
        std::fprintf(stderr, "  %-16s %8.1f us  (%5.1f launches)\n", c.c_str(), s.first / m.prof_steps, double(s.second) / m.prof_steps);
    std::fprintf(stderr, "  %-16s %8.1f us\n", "total", tot / m.prof_steps);
}

}  // namespace nemo
