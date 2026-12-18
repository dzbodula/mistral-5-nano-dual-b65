#include "model/config.hpp"

#include <stdexcept>

#include "util/json.hpp"

namespace nemo {
namespace {

void require(bool cond, const std::string& what) {
    if (!cond) throw std::runtime_error("params.json: unsupported configuration: " + what);
}

}  // namespace

int ModelConfig::count_blocks(MixerKind m) const {
    int n = 0;
    for (const auto& b : blocks) n += b.mixer == m;
    return n;
}

int ModelConfig::count_blocks(FfnKind f) const {
    int n = 0;
    for (const auto& b : blocks) n += b.ffn == f;
    return n;
}

int64_t ModelConfig::kv_bytes_per_token_per_layer(bool fp8) const {
    const int64_t kv = int64_t(n_kv_heads) * head_dim * 2;  // K and V
    const int64_t idx = dsa_head_dim;
    if (fp8) return kv + idx + 4;  // FP8 K/V/index key + one FP32 scale for the index key
    return (kv + idx) * 2;
}

int64_t ModelConfig::gdp_state_bytes_per_layer() const {
    const int64_t state = int64_t(gdp_v_heads) * gdp_qk_dim * gdp_v_dim * 4;
    const int64_t channels = int64_t(gdp_qk_heads) * gdp_qk_dim * (1 + gdp_householder) +
                             int64_t(gdp_v_heads) * gdp_v_dim * gdp_householder;
    const int64_t conv = channels * (gdp_conv_kernel - 1) * 2;
    return state + conv;
}

ModelConfig load_model_config(const std::string& path) {
    const json::Value p = json::parse_file(path);
    ModelConfig c;

    c.dim = int(p["dim"].as_int());
    c.n_sublayers = int(p["n_layers"].as_int());
    c.vocab = int(p["vocab_size"].as_int());
    c.max_positions = int(p["max_position_embeddings"].as_int());
    c.norm_eps = float(p["norm_eps"].as_double());
    c.tied_embeddings = p["tied_embeddings"].as_bool();

    c.n_heads = int(p["n_heads"].as_int());
    c.n_kv_heads = int(p["n_kv_heads"].as_int());
    c.head_dim = int(p["head_dim"].as_int());
    const auto& dsa = p["dsa"];
    c.dsa_topk = int(dsa["topk"].as_int());
    c.dsa_heads = int(dsa["n_heads"].as_int());
    c.dsa_head_dim = int(dsa["head_dim"].as_int());
    c.dsa_norm_eps = float(dsa["norm_eps"].as_double());
    c.fp8_kv_cache = dsa["fp8_kv_cache"].as_bool();
    c.fp8_indexer = dsa["fp8_indexer"].as_bool();

    c.dense_hidden = int(p["hidden_dim"].as_int());
    c.act_clamp = float(p["squared_relu_tanh_clamp_scale"].as_double());

    const auto& moe = p["moe"];
    c.n_experts = int(moe["num_experts"].as_int());
    c.experts_per_tok = int(moe["num_experts_per_tok"].as_int());
    c.n_shared_experts = int(moe["num_shared_experts"].as_int());
    c.expert_hidden = int(moe["expert_hidden_dim"].as_int());
    c.expert_latent = int(moe["expert_latent_dim"].as_int());
    c.routed_scale = float(moe["routed_scale"].as_double());

    const auto& gdp = p["gdp"];
    c.gdp_qk_heads = int(gdp["n_qk_heads"].as_int());
    c.gdp_v_heads = int(gdp["n_v_heads"].as_int());
    c.gdp_qk_dim = int(gdp["qk_head_dim"].as_int());
    c.gdp_v_dim = int(gdp["v_head_dim"].as_int());
    c.gdp_conv_kernel = int(gdp["conv_kernel_size"].as_int());
    c.gdp_householder = int(gdp["num_householder"].as_int());

    const auto& wr = p["residual"]["wide_residual"];
    c.n_residual_streams = int(wr["num_residuals"].as_int());
    c.retention_max_forget = float(wr["retention"]["max_forget"].as_double());

    const auto& mtp = p["mtp"];
    if (mtp.is_object()) {
        c.mtp_layers = int(mtp["n_layers"].as_int());
        c.mtp_depth = int(mtp["depth"].as_int());
    }
    const auto& vis = p["vision_encoder"];
    if (vis.is_object()) {
        c.has_vision = true;
        c.vision_layers = int(vis["num_hidden_layers"].as_int());
        c.vision_hidden = int(vis["hidden_size"].as_int());
        c.image_token_id = int(vis["image_token_id"].as_int());
        c.image_break_token_id = int(vis["image_break_token_id"].as_int());
        c.image_end_token_id = int(vis["image_end_token_id"].as_int());
        c.vision_patch = int(vis["patch_size"].as_int());
        c.vision_merge = int(vis["spatial_merge_size"].as_int());
        c.vision_max_image = int(vis["max_image_size"].as_int());
        c.vision_heads = int(vis["num_attention_heads"].as_int());
        c.vision_ffn = int(vis["intermediate_size"].as_int());
        c.vision_rope_theta = vis["rope_theta"].as_double();
    }

    // Hardcoded architecture checks (see docs/architecture.md).
    require(c.dim == 3072, "dim");
    require(!c.tied_embeddings, "tied embeddings");
    require(c.n_kv_heads == 1 && c.n_heads == 16 && c.head_dim == 256, "attention heads");
    require(p["nope"].is_string() && p["nope"].as_string() == "nope", "expected NoPE attention");
    require(moe["renorm_strategy"].as_string() == "NORMALIZED_SIGMOID", "router renorm");
    require(moe["router_bias_space"].as_string() == "score", "router bias space");
    require(moe["shortcut_moe_pos1"].as_bool(), "shortcut MoE position");
    require(c.n_shared_experts == 1, "shared experts");
    require(p["ffn_type"].as_string() == "squared_relu", "ffn type");
    require(c.gdp_householder == 3 && c.gdp_conv_kernel == 4, "GDP householder/conv");
    require(c.n_residual_streams == 3, "wide residual streams");
    require(p["unemb_logits_in_fp32"].as_bool(), "fp32 logits");

    // Block structure from the hybrid pattern: [M*][-E]?
    c.layer_pattern = p["hybrid_layer_pattern"].as_string();
    require(int(c.layer_pattern.size()) == c.n_sublayers, "pattern length");
    const std::string& pat = c.layer_pattern;
    for (size_t i = 0; i < pat.size();) {
        BlockSpec b;
        b.index = int(c.blocks.size());
        b.mixer_sublayer = int(i);
        if (pat[i] == 'M') b.mixer = MixerKind::GDP;
        else if (pat[i] == '*') b.mixer = MixerKind::Attention;
        else require(false, std::string("pattern char '") + pat[i] + "' at " + std::to_string(i));
        ++i;
        if (i < pat.size() && pat[i] == 'E') {
            b.ffn = FfnKind::ShortcutMoE;
            ++i;
        } else if (i < pat.size() && pat[i] == '-') {
            b.ffn = FfnKind::Dense;
            b.ffn_sublayer = int(i);
            ++i;
        }
        c.blocks.push_back(b);
    }
    require(c.blocks.size() == 40, "expected 40 blocks");
    require(c.count_blocks(MixerKind::GDP) == 32 && c.count_blocks(MixerKind::Attention) == 8, "mixer counts");
    require(c.count_blocks(FfnKind::ShortcutMoE) == 28 && c.count_blocks(FfnKind::Dense) == 4, "ffn counts");
    return c;
}

}  // namespace nemo
