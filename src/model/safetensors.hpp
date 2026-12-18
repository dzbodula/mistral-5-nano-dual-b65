// Safetensors header reader for the sharded Mistral-format checkpoint.
// Only headers are parsed here; tensor bytes are read later by the loader
// with pread() straight into their destination (malloc_host / staging).
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo {

enum class DType : uint8_t { BF16, F16, F32, U8, I8, F8_E4M3, Unknown };

DType parse_dtype(const std::string& s);
const char* dtype_name(DType d);
int dtype_size(DType d);

struct TensorInfo {
    std::string name;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;
    int shard = 0;          // index into Checkpoint::shards
    uint64_t file_offset = 0;  // absolute byte offset in the shard file
    uint64_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

struct Checkpoint {
    std::string dir;
    std::vector<std::string> shards;  // absolute file paths
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> by_name;
    uint64_t total_bytes = 0;

    const TensorInfo* find(const std::string& name) const {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &tensors[it->second];
    }
    const TensorInfo& at(const std::string& name) const;
};

// Reads a tensor's raw bytes into dst (t.nbytes bytes) with pread.
void read_tensor(const Checkpoint& ck, const TensorInfo& t, void* dst);
std::vector<uint8_t> read_tensor(const Checkpoint& ck, const std::string& name);

// Opens <dir>/consolidated.safetensors.index.json (or a single
// consolidated.safetensors) and parses every shard header.
Checkpoint open_checkpoint(const std::string& dir);

}  // namespace nemo
