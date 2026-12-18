#include "model/safetensors.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <filesystem>
#include <set>
#include <stdexcept>

#include "util/json.hpp"

namespace nemo {

DType parse_dtype(const std::string& s) {
    if (s == "BF16") return DType::BF16;
    if (s == "F16") return DType::F16;
    if (s == "F32") return DType::F32;
    if (s == "U8") return DType::U8;
    if (s == "I8") return DType::I8;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    return DType::Unknown;
}

const char* dtype_name(DType d) {
    switch (d) {
        case DType::BF16: return "BF16";
        case DType::F16: return "F16";
        case DType::F32: return "F32";
        case DType::U8: return "U8";
        case DType::I8: return "I8";
        case DType::F8_E4M3: return "F8_E4M3";
        default: return "?";
    }
}

int dtype_size(DType d) {
    switch (d) {
        case DType::BF16:
        case DType::F16: return 2;
        case DType::F32: return 4;
        case DType::U8:
        case DType::I8:
        case DType::F8_E4M3: return 1;
        default: return 0;
    }
}

const TensorInfo& Checkpoint::at(const std::string& name) const {
    const TensorInfo* t = find(name);
    if (!t) throw std::runtime_error("checkpoint: missing tensor " + name);
    return *t;
}

void read_tensor(const Checkpoint& ck, const TensorInfo& t, void* dst) {
    const std::string& path = ck.shards.at(t.shard);
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    uint64_t done = 0;
    auto* p = static_cast<uint8_t*>(dst);
    while (done < t.nbytes) {
        ssize_t r = ::pread(fd, p + done, t.nbytes - done, off_t(t.file_offset + done));
        if (r <= 0) {
            ::close(fd);
            throw std::runtime_error("short read of " + t.name);
        }
        done += uint64_t(r);
    }
    ::close(fd);
}

std::vector<uint8_t> read_tensor(const Checkpoint& ck, const std::string& name) {
    const TensorInfo& t = ck.at(name);
    std::vector<uint8_t> v(t.nbytes);
    read_tensor(ck, t, v.data());
    return v;
}

namespace {

std::string read_exact(int fd, uint64_t offset, uint64_t n, const std::string& path) {
    std::string buf(n, '\0');
    uint64_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, buf.data() + done, n - done, off_t(offset + done));
        if (r <= 0) throw std::runtime_error("short read on " + path);
        done += uint64_t(r);
    }
    return buf;
}

void parse_shard(Checkpoint& ck, int shard_idx) {
    const std::string& path = ck.shards[shard_idx];
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path);
    const uint64_t file_size = uint64_t(::lseek(fd, 0, SEEK_END));
    std::string len_bytes = read_exact(fd, 0, 8, path);
    uint64_t header_len = 0;
    for (int i = 7; i >= 0; --i) header_len = (header_len << 8) | uint8_t(len_bytes[i]);
    if (header_len == 0 || header_len > (64ull << 20)) throw std::runtime_error("bad header length in " + path);
    std::string header = read_exact(fd, 8, header_len, path);
    ::close(fd);

    const json::Value h = json::parse(header);
    const uint64_t data_start = 8 + header_len;
    for (const auto& [name, v] : *h.obj) {
        if (name == "__metadata__") continue;
        TensorInfo t;
        t.name = name;
        t.dtype = parse_dtype(v["dtype"].as_string());
        if (t.dtype == DType::Unknown) throw std::runtime_error("unknown dtype for " + name);
        for (size_t i = 0; i < v["shape"].size(); ++i) t.shape.push_back(v["shape"][i].as_int());
        const uint64_t a = uint64_t(v["data_offsets"][0].as_int());
        const uint64_t b = uint64_t(v["data_offsets"][1].as_int());
        t.shard = shard_idx;
        t.file_offset = data_start + a;
        t.nbytes = b - a;
        if (t.nbytes != uint64_t(t.numel()) * dtype_size(t.dtype))
            throw std::runtime_error("size mismatch for " + name);
        if (t.file_offset + t.nbytes > file_size)
            throw std::runtime_error("tensor " + name + " extends past end of " + path);
        ck.total_bytes += t.nbytes;
        ck.by_name.emplace(t.name, ck.tensors.size());
        ck.tensors.push_back(std::move(t));
    }
}

}  // namespace

Checkpoint open_checkpoint(const std::string& dir) {
    namespace fs = std::filesystem;
    Checkpoint ck;
    ck.dir = dir;
    const fs::path index = fs::path(dir) / "consolidated.safetensors.index.json";
    if (fs::exists(index)) {
        const json::Value idx = json::parse_file(index.string());
        std::set<std::string> files;
        for (const auto& [name, file] : *idx["weight_map"].obj) files.insert(file.as_string());
        for (const auto& f : files) ck.shards.push_back((fs::path(dir) / f).string());
    } else if (fs::exists(fs::path(dir) / "consolidated.safetensors")) {
        ck.shards.push_back((fs::path(dir) / "consolidated.safetensors").string());
    } else {
        throw std::runtime_error("no safetensors checkpoint found in " + dir);
    }
    for (int i = 0; i < int(ck.shards.size()); ++i) parse_shard(ck, i);
    return ck;
}

}  // namespace nemo
