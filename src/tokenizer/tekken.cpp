#include "tokenizer/tekken.hpp"

#include <algorithm>
#include <climits>
#include <stdexcept>

#include "util/json.hpp"

namespace nemo {
namespace {

// ---- Unicode classes -------------------------------------------------------

struct Range {
    uint32_t first, last;
    uint8_t bits;
};
constexpr Range kRanges[] = {
#include "tokenizer/unicode_tables.inc"
};
enum : uint8_t { Lu = 1, Ll = 2, Lt = 4, Lm = 8, Lo = 16, M = 32, N = 64, WS = 128 };
constexpr uint8_t kL = Lu | Ll | Lt | Lm | Lo;
constexpr uint8_t kUpper = Lu | Lt | Lm | Lo | M;  // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
constexpr uint8_t kLower = Ll | Lm | Lo | M;       // [\p{Ll}\p{Lm}\p{Lo}\p{M}]

uint8_t cp_bits(uint32_t cp) {
    if (cp < 128) {
        // Fast path for ASCII.
        if (cp >= 'a' && cp <= 'z') return Ll;
        if (cp >= 'A' && cp <= 'Z') return Lu;
        if (cp >= '0' && cp <= '9') return N;
        if (cp == ' ' || (cp >= 9 && cp <= 13)) return WS;
        return 0;
    }
    size_t lo = 0, hi = sizeof(kRanges) / sizeof(kRanges[0]);
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (kRanges[mid].last < cp) lo = mid + 1;
        else hi = mid;
    }
    if (lo < sizeof(kRanges) / sizeof(kRanges[0]) && kRanges[lo].first <= cp) return kRanges[lo].bits;
    return 0;
}

// Decoded text: codepoints with their byte offsets.
struct Chars {
    std::vector<uint32_t> cp;
    std::vector<uint8_t> bits;
    std::vector<size_t> off;  // size n+1
};

Chars decode_utf8(std::string_view s) {
    Chars c;
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b = uint8_t(s[i]);
        uint32_t cp = b;
        size_t len = 1;
        if (b >= 0xF0 && b < 0xF8) len = 4, cp = b & 0x07;
        else if (b >= 0xE0 && b < 0xF0) len = 3, cp = b & 0x0F;
        else if (b >= 0xC0 && b < 0xE0) len = 2, cp = b & 0x1F;
        bool ok = len == 1 ? b < 0x80 : i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) {
            const uint8_t cb = uint8_t(s[i + k]);
            if ((cb & 0xC0) != 0x80) ok = false;
            else cp = (cp << 6) | (cb & 0x3F);
        }
        if (!ok) {  // invalid byte: treat as a lone non-letter, non-space char
            cp = 0xFFFD;
            len = 1;
        }
        c.off.push_back(i);
        c.cp.push_back(cp);
        c.bits.push_back(cp == 0xFFFD && !ok ? uint8_t(0) : cp_bits(cp));
        i += len;
    }
    c.off.push_back(s.size());
    return c;
}

// ---- Pre-tokenizer ---------------------------------------------------------
// Pattern (tekken v15), tried left to right at each position like fancy-regex:
//  1 [^\r\n\p{L}\p{N}]?[U]*[W]+       U=[Lu Lt Lm Lo M]  W=[Ll Lm Lo M]
//  2 [^\r\n\p{L}\p{N}]?[U]+[W]*
//  3 \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
//  4 \p{N}{1,2}
//  5  ?[^\s\p{L}\p{N}]+[\r\n/]*
//  6 \s*[\r\n]+
//  7 \s+(?!\S)
//  8 \s+

class Splitter {
public:
    explicit Splitter(const Chars& c) : c_(c), n_(c.cp.size()) {}

    // Returns the end index (exclusive, in chars) of the match at p.
    size_t match(size_t p) const {
        size_t e;
        if ((e = alt_letters(p, true)) != npos) return e;
        if ((e = alt_letters(p, false)) != npos) return e;
        if ((e = alt_numbers(p)) != npos) return e;
        if ((e = alt_punct(p)) != npos) return e;
        if ((e = alt_newlines(p)) != npos) return e;
        if ((e = alt_spaces(p)) != npos) return e;
        return p + 1;  // unreachable for valid input; never stall
    }

private:
    static constexpr size_t npos = SIZE_MAX;
    const Chars& c_;
    size_t n_;

    bool is(size_t i, uint8_t mask) const { return i < n_ && (c_.bits[i] & mask); }
    bool is_crlf(size_t i) const { return i < n_ && (c_.cp[i] == '\r' || c_.cp[i] == '\n'); }
    bool is_p0(size_t i) const { return i < n_ && !is_crlf(i) && !(c_.bits[i] & (kL | N)); }
    size_t run(size_t i, uint8_t mask) const {
        size_t j = i;
        while (is(j, mask)) ++j;
        return j - i;
    }

    // Alternatives 1 (upper_star=true: U*W+) and 2 (U+W*), each with optional P0 prefix.
    size_t alt_letters(size_t p, bool first) const {
        for (int with_prefix = 1; with_prefix >= 0; --with_prefix) {
            size_t s = p;
            if (with_prefix) {
                if (!is_p0(p)) continue;
                s = p + 1;
            }
            const size_t u = run(s, kUpper);
            if (first) {
                for (size_t k = u + 1; k-- > 0;) {
                    if (is(s + k, kLower)) return s + k + run(s + k, kLower);
                }
            } else if (u >= 1) {
                return s + u + run(s + u, kLower);
            }
        }
        return npos;
    }

    size_t alt_numbers(size_t p) const {
        const size_t r = run(p, N);
        if (r == 0) return npos;
        // Alternative 3: largest k in {3,2,1} with (r-k) % 3 == 0.
        for (size_t k = std::min<size_t>(3, r); k >= 1; --k)
            if ((r - k) % 3 == 0) return p + k;
        return p + std::min<size_t>(2, r);  // alternative 4 (not reachable)
    }

    bool punct_char(size_t i) const { return i < n_ && !(c_.bits[i] & (WS | kL | N)); }

    size_t alt_punct(size_t p) const {
        size_t s = p;
        if (p < n_ && c_.cp[p] == ' ' && punct_char(p + 1)) s = p + 1;
        if (!punct_char(s)) return npos;
        size_t e = s;
        while (punct_char(e)) ++e;
        while (e < n_ && (c_.cp[e] == '\r' || c_.cp[e] == '\n' || c_.cp[e] == '/')) ++e;
        return e;
    }

    size_t alt_newlines(size_t p) const {
        const size_t r = run(p, WS);
        for (size_t k = r; k-- > 0;)  // last CR/LF inside the whitespace run
            if (is_crlf(p + k)) return p + k + 1;
        return npos;
    }

    size_t alt_spaces(size_t p) const {
        const size_t r = run(p, WS);
        if (r == 0) return npos;
        if (p + r >= n_) return p + r;  // 7: run reaches end of text
        if (r >= 2) return p + r - 1;   // 7: leave the last space to prefix the next token
        return p + r;                   // 8
    }
};

std::string b64decode(const std::string& in) {
    static int8_t table[256];
    static bool init = false;
    if (!init) {
        std::fill(std::begin(table), std::end(table), int8_t(-1));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) table[uint8_t(a[i])] = int8_t(i);
        init = true;
    }
    std::string out;
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        if (ch == '=') break;
        const int8_t v = table[uint8_t(ch)];
        if (v < 0) throw std::runtime_error("tekken: bad base64");
        acc = (acc << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += char((acc >> bits) & 0xFF);
        }
    }
    return out;
}

}  // namespace

TekkenTokenizer::TekkenTokenizer(const std::string& path) {
    const json::Value j = json::parse_file(path);
    const auto& cfg = j["config"];
    num_special_ = int(cfg["default_num_special_tokens"].as_int());
    vocab_size_ = int(cfg["default_vocab_size"].as_int());
    if (cfg["version"].as_string() != "v15") throw std::runtime_error("tekken: unsupported version " + cfg["version"].as_string());

    id_to_bytes_.resize(vocab_size_);
    const auto& specials = j["special_tokens"];
    for (size_t i = 0; i < specials.size(); ++i) {
        const int rank = int(specials[i]["rank"].as_int());
        const std::string& s = specials[i]["token_str"].as_string();
        if (rank >= num_special_) throw std::runtime_error("tekken: special rank out of range");
        id_to_bytes_[rank] = s;
        special_by_name_[s] = rank;
    }
    const auto& vocab = j["vocab"];
    const size_t n_vocab = std::min<size_t>(vocab.size(), size_t(vocab_size_ - num_special_));
    bytes_to_rank_.reserve(n_vocab * 2);
    for (size_t i = 0; i < n_vocab; ++i) {
        const int rank = int(vocab[i]["rank"].as_int());
        std::string bytes = b64decode(vocab[i]["token_bytes"].as_string());
        id_to_bytes_[rank + num_special_] = bytes;
        bytes_to_rank_.emplace(std::move(bytes), rank);
    }
    bos_ = special_id("<s>");
    eos_ = special_id("</s>");
}

int32_t TekkenTokenizer::special_id(const std::string& name) const {
    auto it = special_by_name_.find(name);
    if (it == special_by_name_.end()) throw std::runtime_error("tekken: unknown special token " + name);
    return it->second;
}

std::vector<std::string_view> TekkenTokenizer::pre_tokenize(std::string_view text) const {
    const Chars c = decode_utf8(text);
    Splitter sp(c);
    std::vector<std::string_view> out;
    for (size_t p = 0; p < c.cp.size();) {
        const size_t e = sp.match(p);
        out.push_back(text.substr(c.off[p], c.off[e] - c.off[p]));
        p = e;
    }
    return out;
}

void TekkenTokenizer::bpe(std::string_view piece, std::vector<int32_t>& out) const {
    if (auto it = bytes_to_rank_.find(std::string(piece)); it != bytes_to_rank_.end()) {
        out.push_back(it->second + num_special_);
        return;
    }
    // Classic tiktoken merge loop over byte boundaries.
    std::vector<size_t> b(piece.size() + 1);
    for (size_t i = 0; i <= piece.size(); ++i) b[i] = i;
    auto rank_of = [&](size_t i) -> int32_t {  // rank of merging parts i and i+1
        if (i + 2 >= b.size()) return INT32_MAX;
        auto it = bytes_to_rank_.find(std::string(piece.substr(b[i], b[i + 2] - b[i])));
        return it == bytes_to_rank_.end() ? INT32_MAX : it->second;
    };
    std::vector<int32_t> ranks(b.size());
    for (size_t i = 0; i < b.size(); ++i) ranks[i] = rank_of(i);
    while (b.size() > 2) {
        size_t best = 0;
        for (size_t i = 1; i + 2 < b.size(); ++i)
            if (ranks[i] < ranks[best]) best = i;
        if (ranks[best] == INT32_MAX) break;
        b.erase(b.begin() + long(best) + 1);
        ranks.erase(ranks.begin() + long(best) + 1);
        ranks[best] = rank_of(best);
        if (best > 0) ranks[best - 1] = rank_of(best - 1);
    }
    for (size_t i = 0; i + 1 < b.size(); ++i) {
        auto it = bytes_to_rank_.find(std::string(piece.substr(b[i], b[i + 1] - b[i])));
        if (it == bytes_to_rank_.end()) throw std::runtime_error("tekken: byte not in vocab");
        out.push_back(it->second + num_special_);
    }
}

std::vector<int32_t> TekkenTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    for (auto piece : pre_tokenize(text)) bpe(piece, out);
    return out;
}

std::string TekkenTokenizer::token_bytes(int32_t id) const {
    if (id < 0 || id >= int32_t(id_to_bytes_.size())) throw std::runtime_error("tekken: id out of range");
    return id_to_bytes_[id];
}

std::string TekkenTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string s;
    for (int32_t id : ids) {
        if (id < num_special_) continue;  // control tokens are not text
        s += token_bytes(id);
    }
    return s;
}

}  // namespace nemo
