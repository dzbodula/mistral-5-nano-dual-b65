// NemoChonk-Nano model configuration, parsed from the Mistral-format params.json
// and validated against the architecture this engine is hardcoded for.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace nemo {

enum class MixerKind : uint8_t { GDP, Attention };
enum class FfnKind : uint8_t { None, Dense, ShortcutMoE };

// One block = one mixer sublayer plus an optional FFN sublayer ([M*][-E]?).
struct BlockSpec {
    int index = 0;            // 0..39
    MixerKind mixer = MixerKind::GDP;
    FfnKind ffn = FfnKind::None;
    int mixer_sublayer = 0;   // checkpoint layers.{i} index of the mixer (MoE tensors live here too)
    int ffn_sublayer = -1;    // checkpoint index of a dense FFN ('-'), -1 otherwise
};

struct ModelConfig {
    int dim = 0;
    int n_sublayers = 0;
    int vocab = 0;
    int max_positions = 0;
    float norm_eps = 0.f;
    bool tied_embeddings = true;

    // Attention (sparse MQA)
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int dsa_topk = 0;
    int dsa_heads = 0;
    int dsa_head_dim = 0;
    float dsa_norm_eps = 0.f;
    bool fp8_kv_cache = false;
    bool fp8_indexer = false;

    // Dense FFN
    int dense_hidden = 0;
    float act_clamp = 0.f;  // relu(c*tanh(x/c))^2

    // MoE
    int n_experts = 0;
    int experts_per_tok = 0;
    int n_shared_experts = 0;
    int expert_hidden = 0;
    int expert_latent = 0;
    float routed_scale = 0.f;

    // GDP
    int gdp_qk_heads = 0;
    int gdp_v_heads = 0;
    int gdp_qk_dim = 0;
    int gdp_v_dim = 0;
    int gdp_conv_kernel = 0;
    int gdp_householder = 0;

    // Wide residual
    int n_residual_streams = 0;
    float retention_max_forget = 0.f;

    // MTP
    int mtp_layers = 0;
    int mtp_depth = 0;

    // Vision
    bool has_vision = false;
    int vision_layers = 0;
    int vision_hidden = 0;
    int image_token_id = 10, image_break_token_id = 12, image_end_token_id = 13;
    int vision_patch = 14, vision_merge = 2, vision_max_image = 1540, vision_heads = 16, vision_ffn = 6144;
    double vision_rope_theta = 10000.0;

    std::string layer_pattern;
    std::vector<BlockSpec> blocks;

    int count_blocks(MixerKind m) const;
    int count_blocks(FfnKind f) const;

    // KV bytes per token per attention layer (K + V + indexer key incl. FP32 scale for FP8).
    int64_t kv_bytes_per_token_per_layer(bool fp8) const;
    // Recurrent bytes per GDP layer: FP32 state + BF16 conv tail.
    int64_t gdp_state_bytes_per_layer() const;
};

// Parses params.json; throws std::runtime_error on any mismatch with the
// hardcoded architecture assumptions.
ModelConfig load_model_config(const std::string& params_json_path);

}  // namespace nemo
