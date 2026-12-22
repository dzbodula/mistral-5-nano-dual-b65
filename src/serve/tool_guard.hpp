// Keeps a tool call well formed while it is being written: of the tokens the sampler may choose from, those that would break the JSON of the
// arguments, name an argument the tool does not have, repeat one, or end the call without a required one are left out. The rest keep their
// probabilities. If nothing is left the choice stays free (and the guard rests until the next call).
#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace nemo {

struct ToolSpec {
    bool any_key = true;  // the schema lists no properties, or allows others
    std::vector<std::string> keys, required;
};

// Accepts exactly the prefixes of one JSON object (RFC 8259), byte by byte.
class JsonPrefix {
public:
    explicit JsonPrefix(const ToolSpec* t = nullptr) : tool_(t) {}
    bool feed(const std::string& s) {
        for (char c : s) if (!byte((unsigned char)c)) return false;
        return true;
    }
    bool done() const { return st_ == Done; }

private:
    enum S : uint8_t { Start, KeyOrEnd, Key, Colon, Value, ValueOrEnd, After, Str, Esc, U, Lit, Minus, Zero, Int, Dot, Frac, E, ESign, Exp, Done };
    static bool ws(unsigned char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
    bool ended() { st_ = stack_.empty() ? Done : After; return true; }
    bool top_key() const { return in_key_ && stack_.size() == 1 && tool_ && !tool_->any_key; }
    bool key_ok(bool whole) const {
        for (const auto& k : tool_->keys)
            if (std::find(seen_.begin(), seen_.end(), k) == seen_.end() && (whole ? k == key_ : k.compare(0, key_.size(), key_) == 0)) return true;
        return false;
    }
    bool open_string(bool key) {
        st_ = Str; in_key_ = key; key_.clear();
        return !top_key() || key_ok(false);
    }
    bool close(char open) {
        if (stack_.empty() || stack_.back() != open) return false;
        if (stack_.size() == 1 && tool_)
            for (const auto& r : tool_->required) if (std::find(seen_.begin(), seen_.end(), r) == seen_.end()) return false;
        stack_.pop_back();
        return ended();
    }
    bool value(unsigned char c) {
        if (c == '{') { stack_.push_back('{'); st_ = KeyOrEnd; return true; }
        if (c == '[') { stack_.push_back('['); st_ = ValueOrEnd; return true; }
        if (c == '"') return open_string(false);
        if (c == '-') { st_ = Minus; return true; }
        if (c == '0') { st_ = Zero; return true; }
        if (c >= '1' && c <= '9') { st_ = Int; return true; }
        lit_ = c == 't' ? "rue" : c == 'f' ? "alse" : c == 'n' ? "ull" : nullptr;
        st_ = Lit;
        return lit_ != nullptr;
    }
    bool after(unsigned char c) {  // behind a complete value inside an object or array
        st_ = After;
        if (ws(c)) return true;
        if (c == ',') { st_ = stack_.back() == '{' ? Key : Value; return true; }
        if (c == '}') return close('{');
        if (c == ']') return close('[');
        return false;
    }
    bool byte(unsigned char c) {
        const bool digit = c >= '0' && c <= '9';
        switch (st_) {
            case Start: if (ws(c)) return true; return c == '{' && value(c);
            case KeyOrEnd: if (c == '}') return close('{'); [[fallthrough]];
            case Key: if (ws(c)) return true; return c == '"' && open_string(true);
            case Colon: if (c == ':') st_ = Value; return c == ':' || ws(c);
            case ValueOrEnd: if (c == ']') return close('['); [[fallthrough]];
            case Value: return ws(c) || value(c);
            case After: return after(c);
            case Str:
                if (c == '"') {
                    if (!in_key_) return ended();
                    if (top_key() && !key_ok(true)) return false;
                    if (stack_.size() == 1) seen_.push_back(key_);
                    in_key_ = false; st_ = Colon;
                    return true;
                }
                if (c == '\\') { st_ = Esc; return !top_key(); }
                if (c < 0x20) return false;
                if (in_key_) { key_ += char(c); return !top_key() || key_ok(false); }
                return true;
            case Esc:
                if (c == 'u') { st_ = U; hex_ = 4; return true; }
                st_ = Str;
                return c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't';
            case U:
                if (--hex_ == 0) st_ = Str;
                return digit || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            case Lit: if (c != (unsigned char)*lit_) return false; return *++lit_ ? true : ended();
            case Minus: st_ = c == '0' ? Zero : Int; return digit;
            case Zero: case Int:
                if (digit) return st_ == Int;
                if (c == '.') { st_ = Dot; return true; }
                if (c == 'e' || c == 'E') { st_ = E; return true; }
                return after(c);
            case Dot: st_ = Frac; return digit;
            case Frac: if (digit) return true; if (c == 'e' || c == 'E') { st_ = E; return true; } return after(c);
            case E: st_ = digit ? Exp : ESign; return digit || c == '+' || c == '-';
            case ESign: st_ = Exp; return digit;
            case Exp: return digit || after(c);
            case Done: return ws(c);
        }
        return false;
    }
    const ToolSpec* tool_;
    S st_ = Start;
    bool in_key_ = false;
    int hex_ = 0;
    const char* lit_ = nullptr;
    std::string stack_, key_;
    std::vector<std::string> seen_;
};

// Follows the tokens of one answer. Tok: num_special(), special_id(name), token_bytes(id), eos().
template <class Tok> class ToolGuardT {
public:
    ToolGuardT(const Tok& t, std::map<std::string, ToolSpec> tools)
        : tok_(t), tools_(std::move(tools)), calls_(t.special_id("[TOOL_CALLS]")), args_(t.special_id("[ARGS]")) {}
    bool active() const { return mode_ != Off; }
    bool allows(int32_t t) const {
        if (mode_ == Off) return true;
        if (t < tok_.num_special()) {
            if (mode_ == Name) return t == args_ && tools_.count(name_);
            return (t == calls_ || t == tok_.eos()) && json_.done();
        }
        const std::string b = tok_.token_bytes(t);
        if (mode_ == Name) {
            const std::string n = name_ + b;
            const auto it = tools_.lower_bound(n);
            return it != tools_.end() && it->first.compare(0, n.size(), n) == 0;
        }
        JsonPrefix j = json_;
        return j.feed(b);
    }
    void push(int32_t t) {
        if (t == calls_) { mode_ = Name; name_.clear(); return; }
        if (mode_ == Off) return;
        if (t == args_ && mode_ == Name) {
            const auto it = tools_.find(name_);
            json_ = JsonPrefix(it == tools_.end() ? nullptr : &it->second);
            mode_ = Args;
        } else if (t < tok_.num_special()) mode_ = Off;
        else if (mode_ == Name) name_ += tok_.token_bytes(t);
        else if (!json_.feed(tok_.token_bytes(t))) mode_ = Off;
    }
    // Leaves out what does not fit. True if something the sampler could have chosen was left out.
    bool filter(std::vector<std::pair<int32_t, float>>& c) const {
        if (mode_ == Off || c.empty()) return false;
        std::vector<std::pair<int32_t, float>> k;
        for (const auto& x : c) if (allows(x.first)) k.push_back(x);
        if (k.empty() || k.size() == c.size()) return false;
        c.swap(k);
        return true;
    }

private:
    enum M : uint8_t { Off, Name, Args };
    const Tok& tok_;
    std::map<std::string, ToolSpec> tools_;
    int32_t calls_, args_;
    M mode_ = Off;
    std::string name_;
    JsonPrefix json_;
};

// Ends one stretch of thinking once it is `soft` tokens long, at the next line break, or after `soft + slack` tokens wherever it is.
template <class Tok> class ThinkLimitT {
public:
    ThinkLimitT(const Tok& t, int soft, int slack = 160) : tok_(t), open_(t.special_id("[THINK]")), close_(t.special_id("[/THINK]")), soft_(soft), hard_(soft + slack) {}
    int32_t forced() const { return in_ && (n_ >= hard_ || (n_ >= soft_ && line_end_)) ? close_ : -1; }
    void push(int32_t t) {
        if (t == open_) { in_ = true; n_ = 0; line_end_ = false; }
        else if (t < tok_.num_special()) in_ = false;
        else if (in_) {
            ++n_;
            if (n_ >= soft_) { const std::string b = tok_.token_bytes(t); line_end_ = !b.empty() && b.back() == '\n'; }
        }
    }

private:
    const Tok& tok_;
    int32_t open_, close_;
    int soft_, hard_, n_ = 0;
    bool in_ = false, line_end_ = false;
};

}  // namespace nemo
