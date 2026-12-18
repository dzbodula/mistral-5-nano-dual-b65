// Paged KV pool of one GPU (multi-session serving, step 1).
//
// A page holds kernels::KvView::kPage (64) rows of every attention layer placed on this GPU
// (layer l's region at l * KvView::kLayerBytes). Sessions own pages through a KvSeq: a host page
// list plus a device page table that the attention kernels read (graph-safe: the table pointer
// never changes, entries are appended with small in-order copies before the forward that needs them).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/sparse_mqa_decode.hpp"

namespace nemo {

class KvPool {
public:
    void init(sycl::queue& q, int layers, int pages) {
        q_ = &q;
        layers_ = layers;
        page_bytes_ = uint64_t(layers) * kernels::KvView::kLayerBytes;
        pages_ = pages;
        if (layers == 0 || pages == 0) return;
        base_ = sycl::malloc_device<uint8_t>(page_bytes_ * uint64_t(pages), q);
        if (!base_) throw std::runtime_error("KV pool: out of VRAM (" + std::to_string(page_bytes_ * pages / 1e9) + " GB)");
        free_.clear();
        for (int p = pages - 1; p >= 0; --p) free_.push_back(p);
        ref_.assign(size_t(pages), 0);
    }
    ~KvPool() {
        if (base_) sycl::free(base_, *q_);
    }
    int alloc() {
        if (free_.empty()) throw std::runtime_error("KV pool exhausted");
        const int p = free_.back();
        free_.pop_back();
        ref_[size_t(p)] = 1;
        return p;
    }
    // Pages are reference counted: sessions that fork from a shared prefix and the prefix cache
    // hold the same (full, never rewritten) pages.
    void retain(int p) {
        if (ref_.at(size_t(p)) <= 0) throw std::runtime_error("KV pool: retain of a free page");
        ++ref_[size_t(p)];
    }
    void release(int p) {
        if (ref_.at(size_t(p)) <= 0) throw std::runtime_error("KV pool: double release");
        if (--ref_[size_t(p)] == 0) free_.push_back(p);
    }
    int refs(int p) const { return ref_.at(size_t(p)); }
    void copy_page(int dst, int src) {  // whole page (all layers), on the pool's queue
        q_->memcpy(base_ + uint64_t(dst) * page_bytes_, base_ + uint64_t(src) * page_bytes_, page_bytes_);
    }
    void to_host(int p, uint8_t* h) { q_->memcpy(h, base_ + uint64_t(p) * page_bytes_, page_bytes_); }
    void from_host(int p, const uint8_t* h) { q_->memcpy(base_ + uint64_t(p) * page_bytes_, h, page_bytes_); }
    uint64_t page_bytes() const { return page_bytes_; }
    kernels::KvView view(const int32_t* table, int layer) const {
        return kernels::KvView{base_, table, page_bytes_, uint64_t(layer) * kernels::KvView::kLayerBytes};
    }
    int layers() const { return layers_; }
    int pages() const { return pages_; }
    int free_pages() const { return int(free_.size()); }
    uint64_t bytes() const { return page_bytes_ * uint64_t(pages_); }

private:
    sycl::queue* q_ = nullptr;
    uint8_t* base_ = nullptr;
    uint64_t page_bytes_ = 0;
    int layers_ = 0, pages_ = 0;
    std::vector<int> free_;
    std::vector<int> ref_;
};

// One session's pages on one GPU.
class KvSeq {
public:
    // table_ext: this session's slice of a shared [sessions][cap_pages] device array (batched
    // kernels index it by session); nullptr = own allocation.
    void init(sycl::queue& q, int cap_rows, int32_t* table_ext = nullptr) {
        q_ = &q;
        cap_pages_ = (cap_rows + kernels::KvView::kPage - 1) / kernels::KvView::kPage;
        own_table_ = table_ext == nullptr;
        table_ = own_table_ ? sycl::malloc_device<int32_t>(size_t(cap_pages_), q) : table_ext;
        host_ = sycl::malloc_host<int32_t>(size_t(cap_pages_), q);  // pinned mirror: copy source stays valid
        if (!table_ || !host_) throw std::runtime_error("KV table: out of memory");
    }
    ~KvSeq() {
        if (table_ && own_table_) sycl::free(table_, *q_);
        if (host_) sycl::free(host_, *q_);
    }
    // Make rows [0, rows) addressable (allocates pages, appends table entries on the queue).
    void ensure(KvPool& pool, int rows) {
        const int need = (rows + kernels::KvView::kPage - 1) / kernels::KvView::kPage;
        if (need > cap_pages_) throw std::runtime_error("KV: session context capacity exceeded");
        const size_t old = pages_.size();
        while (int(pages_.size()) < need) {
            host_[pages_.size()] = pool.alloc();
            pages_.push_back(host_[pages_.size()]);
        }
        if (pages_.size() > old) q_->memcpy(table_ + old, host_ + old, (pages_.size() - old) * sizeof(int32_t));
    }
    void release(KvPool& pool) {
        for (int p : pages_) pool.release(p);
        pages_.clear();
    }
    // Starts an empty sequence on shared pages (one reference each), e.g. a prefix-cache fork.
    void adopt(KvPool& pool, const std::vector<int32_t>& pages) {
        if (!pages_.empty()) throw std::runtime_error("KV: adopt into a non-empty session");
        if (int(pages.size()) > cap_pages_) throw std::runtime_error("KV: session context capacity exceeded");
        for (size_t i = 0; i < pages.size(); ++i) {
            pool.retain(pages[i]);
            host_[i] = pages[i];
            pages_.push_back(pages[i]);
        }
        if (!pages_.empty()) q_->memcpy(table_, host_, pages_.size() * sizeof(int32_t));
    }
    const std::vector<int32_t>& page_ids() const { return pages_; }
    int32_t last_page() const { return pages_.back(); }
    void truncate(KvPool& pool, int rows) {  // keep the pages of the first `rows` rows
        const size_t keep = size_t((rows + kernels::KvView::kPage - 1) / kernels::KvView::kPage);
        while (pages_.size() > keep) {
            pool.release(pages_.back());
            pages_.pop_back();
        }
    }
    const int32_t* table() const { return table_; }
    int pages() const { return int(pages_.size()); }
    int cap_pages() const { return cap_pages_; }

private:
    sycl::queue* q_ = nullptr;
    int32_t* table_ = nullptr;
    int32_t* host_ = nullptr;
    int cap_pages_ = 0;
    bool own_table_ = true;
    std::vector<int32_t> pages_;
};

}  // namespace nemo
