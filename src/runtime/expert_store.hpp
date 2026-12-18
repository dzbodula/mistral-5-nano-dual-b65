// Host-resident routed-expert store (default offload policy).
//
// All routed MXFP4 experts (trunk + optional MTP) live in pinned host memory
// allocated with sycl::malloc_host in a context that contains every GPU, so any
// GPU can DMA from it or read it zero-copy. One allocation per MoE layer
// (512 slots); slot e holds expert e's packed bytes exactly as stored on disk:
//   [w1 4096x384 U8][w1_scale 4096x24 U8][w2 768x2048 U8][w2_scale 768x128 U8]
// (the order is taken from the file; see ExpertLayout for the actual offsets).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <vector>

#include "model/catalog.hpp"
#include "model/safetensors.hpp"

namespace nemo {

// Byte offsets of the four tensors inside one expert slot.
struct ExpertLayout {
    uint64_t w1 = 0, w1_scale = 0, w2 = 0, w2_scale = 0;
    uint64_t bytes = 0;
};

struct LoadStats {
    double seconds = 0;
    uint64_t bytes = 0;
    double alloc_seconds = 0;
};

class ExpertStore {
public:
    ExpertStore(sycl::context ctx, const Catalog& cat, const Checkpoint& ck, bool include_mtp);
    ~ExpertStore();
    ExpertStore(const ExpertStore&) = delete;
    ExpertStore& operator=(const ExpertStore&) = delete;

    // Reads every expert from disk into pinned memory with `threads` readers.
    LoadStats load(int threads);

    int layers() const { return int(layer_ptrs_.size()); }  // trunk MoE layers (+1 if MTP)
    int experts_per_layer() const { return experts_per_layer_; }
    uint64_t slot_bytes() const { return layout_.bytes; }
    const ExpertLayout& layout() const { return layout_; }
    uint8_t* expert(int layer, int e) const { return layer_ptrs_[layer] + uint64_t(e) * layout_.bytes; }
    uint64_t total_bytes() const { return uint64_t(layers()) * experts_per_layer_ * layout_.bytes; }

private:
    sycl::context ctx_;
    const Catalog& cat_;
    const Checkpoint& ck_;
    bool include_mtp_;
    int experts_per_layer_ = 0;
    ExpertLayout layout_;
    std::vector<uint8_t*> layer_ptrs_;
    double alloc_seconds_ = 0;
};

}  // namespace nemo
