#include "model/catalog.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace nemo {

const char* group_name(Group g) {
    switch (g) {
        case Group::Embedding: return "embedding";
        case Group::LMHead: return "lm_head";
        case Group::Globals: return "globals";
        case Group::MixerGDP: return "gdp_mixer";
        case Group::MixerAttn: return "attn_mixer";
        case Group::SharedExpert: return "shared_expert";
        case Group::MoERouting: return "moe_routing";
        case Group::DenseFFN: return "dense_ffn";
        case Group::Residual: return "wide_residual";
        case Group::RoutedExpert: return "routed_experts";
        case Group::MTPDense: return "mtp_dense";
        case Group::MTPExpert: return "mtp_experts";
        case Group::Vision: return "vision";
        case Group::QScale: return "fp8_qscale";
        default: return "?";
    }
}

namespace {

bool starts_with(std::string_view s, std::string_view p) { return s.substr(0, p.size()) == p; }
bool ends_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(s.size() - p.size()) == p;
}

// Parses "<prefix><int>.<rest>"; returns -1 if it does not match.
int parse_index(std::string_view name, std::string_view prefix, std::string_view& rest) {
    if (!starts_with(name, prefix)) return -1;
    std::string_view s = name.substr(prefix.size());
    size_t dot = s.find('.');
    if (dot == std::string_view::npos || dot == 0) return -1;
    int v = 0;
    for (size_t i = 0; i < dot; ++i) {
        if (s[i] < '0' || s[i] > '9') return -1;
        v = v * 10 + (s[i] - '0');
    }
    rest = s.substr(dot + 1);
    return v;
}

int expert_slot(std::string_view rest) {
    // rest after "experts.<e>." is one of w1.weight, w1.weight_scale, w2.weight, w2.weight_scale
    if (rest == "w1.weight") return 0;
    if (rest == "w1.weight_scale") return 1;
    if (rest == "w2.weight") return 2;
    if (rest == "w2.weight_scale") return 3;
    return -1;
}

bool is_matrix_bf16(const TensorInfo& t) {
    return t.dtype == DType::BF16 && t.shape.size() == 2 && t.shape[0] >= 256 && t.shape[1] >= 256;
}

void finalize_expert(const Checkpoint& ck, ExpertRef& e, const std::string& what) {
    uint64_t lo = UINT64_MAX, hi = 0;
    e.bytes = 0;
    for (size_t i = 0; i < 4; ++i) {
        if (e.tensors[i] == SIZE_MAX) throw std::runtime_error("catalog: incomplete expert " + what);
        const TensorInfo& t = ck.tensors[e.tensors[i]];
        if (i && t.shard != ck.tensors[e.tensors[0]].shard) lo = 0;  // force non-contiguous
        lo = std::min(lo, t.file_offset);
        hi = std::max(hi, t.file_offset + t.nbytes);
        e.bytes += t.nbytes;
    }
    e.shard = ck.tensors[e.tensors[0]].shard;
    e.contiguous = (hi - lo) == e.bytes;
    e.file_offset = lo;
}

}  // namespace

Catalog build_catalog(const ModelConfig& cfg, const Checkpoint& ck) {
    Catalog cat;
    cat.block_bytes.resize(cfg.blocks.size());

    // checkpoint sublayer index -> block index
    std::vector<int> sub_to_block(cfg.n_sublayers, -1);
    for (const auto& b : cfg.blocks) {
        sub_to_block[b.mixer_sublayer] = b.index;
        if (b.ffn_sublayer >= 0) sub_to_block[b.ffn_sublayer] = b.index;
        if (b.ffn == FfnKind::ShortcutMoE) cat.moe_blocks.push_back(b.index);
    }
    std::vector<int> block_to_moe(cfg.blocks.size(), -1);
    for (size_t i = 0; i < cat.moe_blocks.size(); ++i) block_to_moe[cat.moe_blocks[i]] = int(i);

    ExpertRef blank;
    blank.tensors.fill(SIZE_MAX);
    cat.experts.assign(cat.moe_blocks.size(), std::vector<ExpertRef>(cfg.n_experts, blank));
    cat.mtp_experts.assign(cfg.mtp_layers > 0 ? cfg.n_experts : 0, blank);

    for (size_t ti = 0; ti < ck.tensors.size(); ++ti) {
        const TensorInfo& t = ck.tensors[ti];
        const std::string_view n = t.name;
        TensorRef r;
        r.tensor = ti;
        std::string_view rest;

        if (ends_with(n, ".qscale_weight")) {
            r.group = Group::QScale;
        } else if (n == "tok_embeddings.weight") {
            r.group = Group::Embedding;
        } else if (n == "output.weight") {
            r.group = Group::LMHead;
            r.w8_eligible = true;
        } else if (n == "norm.weight" || starts_with(n, "wide_residual_readout.")) {
            r.group = Group::Globals;
        } else if (starts_with(n, "vision_encoder.") || starts_with(n, "patch_merger.") ||
                   starts_with(n, "pre_mm_projector_norm.") || starts_with(n, "vision_language_adapter.")) {
            r.group = Group::Vision;
            r.w8_eligible = is_matrix_bf16(t);
        } else if (starts_with(n, "mtp_")) {
            std::string_view erest;
            int layer = parse_index(n, "mtp_layers.", rest);
            int e = layer >= 0 ? parse_index(rest, "experts.", erest) : -1;
            if (e >= 0) {
                int slot = expert_slot(erest);
                if (slot < 0 || layer != 0 || e >= cfg.n_experts) throw std::runtime_error("catalog: bad MTP expert " + t.name);
                cat.mtp_experts[e].tensors[slot] = ti;
                r.group = Group::MTPExpert;
            } else {
                r.group = Group::MTPDense;
                r.w8_eligible = is_matrix_bf16(t) && rest.find("indexer") == std::string_view::npos &&
                                rest.find("routed_expert") == std::string_view::npos && rest != "gate.weight";
            }
        } else {
            int sub = parse_index(n, "layers.", rest);
            if (sub < 0 || sub >= cfg.n_sublayers || sub_to_block[sub] < 0)
                throw std::runtime_error("catalog: unclassified tensor " + t.name);
            const int blk = sub_to_block[sub];
            const BlockSpec& b = cfg.blocks[blk];
            r.block = blk;
            std::string_view erest;
            int e = parse_index(rest, "experts.", erest);
            if (e >= 0) {
                int slot = expert_slot(erest);
                int moe = block_to_moe[blk];
                if (slot < 0 || moe < 0 || e >= cfg.n_experts) throw std::runtime_error("catalog: bad expert " + t.name);
                cat.experts[moe][e].tensors[slot] = ti;
                r.group = Group::RoutedExpert;
            } else if (starts_with(rest, "attention_connection.") || starts_with(rest, "ffn_connection.")) {
                r.group = Group::Residual;
            } else if (starts_with(rest, "attention.") || rest == "attention_norm.weight") {
                r.group = b.mixer == MixerKind::GDP ? Group::MixerGDP : Group::MixerAttn;
                // Indexer projections stay BF16 (small, precision-sensitive top-k selection).
                r.w8_eligible = is_matrix_bf16(t) && rest.find("indexer") == std::string_view::npos &&
                                rest.find("w_beta") == std::string_view::npos &&
                                rest.find("w_decay") == std::string_view::npos;
            } else if (starts_with(rest, "shared_experts.")) {
                r.group = Group::SharedExpert;
                r.w8_eligible = is_matrix_bf16(t);
            } else if (starts_with(rest, "ffn.")) {
                r.group = Group::DenseFFN;
                r.w8_eligible = is_matrix_bf16(t);
            } else if (rest == "ffn_norm.weight") {
                r.group = b.ffn == FfnKind::Dense ? Group::DenseFFN : Group::SharedExpert;
            } else if (rest == "gate.weight" || rest == "router_biases" || starts_with(rest, "routed_expert_") ||
                       starts_with(rest, "shortcut_moe_")) {
                r.group = Group::MoERouting;
            } else {
                throw std::runtime_error("catalog: unclassified tensor " + t.name);
            }
        }

        cat.group_bytes[size_t(r.group)] += t.nbytes;
        if (r.w8_eligible) cat.group_w8_eligible_bytes[size_t(r.group)] += t.nbytes;
        if (r.block >= 0) {
            auto& bb = cat.block_bytes[r.block];
            switch (r.group) {
                case Group::MixerGDP:
                case Group::MixerAttn: bb.mixer += t.nbytes; break;
                case Group::SharedExpert: bb.shared += t.nbytes; break;
                case Group::MoERouting: bb.routing += t.nbytes; break;
                case Group::DenseFFN: bb.dense_ffn += t.nbytes; break;
                case Group::Residual: bb.residual += t.nbytes; break;
                default: break;
            }
            if (r.w8_eligible) bb.w8_eligible += t.nbytes;
        }
        cat.refs.push_back(r);
    }

    for (size_t m = 0; m < cat.experts.size(); ++m)
        for (int e = 0; e < cfg.n_experts; ++e)
            finalize_expert(ck, cat.experts[m][e], "moe " + std::to_string(m) + " expert " + std::to_string(e));
    for (int e = 0; e < int(cat.mtp_experts.size()); ++e)
        finalize_expert(ck, cat.mtp_experts[e], "mtp expert " + std::to_string(e));

    cat.expert_bytes = cat.experts.at(0).at(0).bytes;
    for (const auto& layer : cat.experts)
        for (const auto& e : layer)
            if (e.bytes != cat.expert_bytes) throw std::runtime_error("catalog: experts differ in size");
    return cat;
}

}  // namespace nemo
