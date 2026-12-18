// Tekken (tiktoken-style byte-level BPE) tokenizer for NemoChonk (tekken.json v15).
//
// ids 0..999 are special/control tokens; vocab entry with rank r has id r + 1000.
// Text is pre-split with the tokenizer's regex (hand-implemented, see tekken.cpp),
// then each piece is BPE-merged by rank. Special tokens are never produced from
// raw text: the chat template inserts them by id.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nemo {

class TekkenTokenizer {
public:
    explicit TekkenTokenizer(const std::string& tekken_json_path);

    std::vector<int32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string token_bytes(int32_t id) const;  // raw bytes (special tokens: their string)

    int32_t special_id(const std::string& name) const;  // throws if unknown
    int num_special() const { return num_special_; }
    int vocab_size() const { return vocab_size_; }
    int32_t bos() const { return bos_; }
    int32_t eos() const { return eos_; }

    // Regex pre-tokenization only (exposed for tests).
    std::vector<std::string_view> pre_tokenize(std::string_view text) const;

private:
    void bpe(std::string_view piece, std::vector<int32_t>& out) const;

    int num_special_ = 0;
    int vocab_size_ = 0;
    int32_t bos_ = 1, eos_ = 2;
    std::vector<std::string> id_to_bytes_;                  // by id
    std::unordered_map<std::string, int32_t> bytes_to_rank_;  // vocab bytes -> rank
    std::unordered_map<std::string, int32_t> special_by_name_;
};

}  // namespace nemo
