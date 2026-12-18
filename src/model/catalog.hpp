// Classifies every checkpoint tensor into a placement group and indexes the
// routed experts by (moe_layer, expert). Every tensor must be classified:
// an unknown name is a hard error, so checkpoint drift is caught at load time.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "model/config.hpp"
#include "model/safetensors.hpp"

namespace nemo {

enum class Group : uint8_t {
    Embedding,     // tok_embeddings (lookup only; host by default)
    LMHead,        // output.weight
    Globals,       // final norm, wide-residual readout
    MixerGDP,      // GDP projections, conv, decay, norms of GDP mixers
    MixerAttn,     // sparse-MQA projections + indexer
    SharedExpert,  // shared expert + its pre-norm
    MoERouting,    // router gate/bias, latent down/up, routed norm, shortcut read/norm
    DenseFFN,      // 4 dense relu^2 FFNs
    Residual,      // wide-residual read/write/retention logits
    RoutedExpert,  // MXFP4 routed experts (trunk)
    MTPDense,      // MTP head, everything except its experts
    MTPExpert,     // MXFP4 routed experts of the MTP head
    Vision,        // vision encoder + adapter
    QScale,        // reference FP8 block scales for BF16 weights (only used by the W8 path)
    Count
};
constexpr int kGroupCount = int(Group::Count);
const char* group_name(Group g);

struct TensorRef {
    size_t tensor = 0;  // index into Checkpoint::tensors
    Group group = Group::Globals;
    int block = -1;     // 0..39 for per-block tensors
    bool w8_eligible = false;  // large BF16 matrix that the W8 path may repack
};

// One routed expert: w1, w1_scale, w2, w2_scale.
struct ExpertRef {
    std::array<size_t, 4> tensors{};
    uint64_t bytes = 0;
    bool contiguous = false;  // all four tensors are one contiguous file range
    uint64_t file_offset = 0; // start of the range when contiguous
    int shard = 0;
};

struct Catalog {
    std::vector<TensorRef> refs;
    std::array<uint64_t, kGroupCount> group_bytes{};
    std::array<uint64_t, kGroupCount> group_w8_eligible_bytes{};

    // Per block (0..39) resident bytes, split by group.
    struct BlockBytes {
        uint64_t mixer = 0, shared = 0, routing = 0, dense_ffn = 0, residual = 0;
        uint64_t w8_eligible = 0;
        uint64_t total() const { return mixer + shared + routing + dense_ffn + residual; }
    };
    std::vector<BlockBytes> block_bytes;

    // moe_layers[i] = block index of the i-th MoE block; experts[i][e].
    std::vector<int> moe_blocks;
    std::vector<std::vector<ExpertRef>> experts;
    std::vector<ExpertRef> mtp_experts;
    uint64_t expert_bytes = 0;  // bytes of one routed expert (all equal)

    uint64_t bytes(Group g) const { return group_bytes[size_t(g)]; }
};

Catalog build_catalog(const ModelConfig& cfg, const Checkpoint& ck);

// Size of a BF16 matrix after a W8 repack (8-bit values + one 8-bit E8M0 scale per 32).
inline uint64_t w8_bytes_from_bf16(uint64_t bf16_bytes) { return bf16_bytes / 2 + bf16_bytes / 64; }

}  // namespace nemo
