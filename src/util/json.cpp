#include "util/json.hpp"

#include <charconv>
#include <cmath>
#include <fstream>
#include <sstream>

namespace nemo::json {
namespace {

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    Value parse_root() {
        Value v = parse_value();
        skip_ws();
        if (pos_ != s_.size()) fail("trailing characters");
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    [[noreturn]] void fail(const char* what) const {
        throw std::runtime_error("json parse error at offset " + std::to_string(pos_) + ": " + what);
    }
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t')) ++pos_;
    }
    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) fail("unexpected end");
        return s_[pos_];
    }
    void expect(char c) {
        if (peek() != c) fail("unexpected character");
        ++pos_;
    }
    bool consume_literal(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) == lit) {
            pos_ += lit.size();
            return true;
        }
        return false;
    }

    Value parse_value() {
        char c = peek();
        Value v;
        switch (c) {
            case '{': return parse_object();
            case '[': return parse_array();
            case '"':
                v.kind = Value::Kind::String;
                v.str = parse_string();
                return v;
            case 't':
                if (!consume_literal("true")) fail("bad literal");
                v.kind = Value::Kind::Bool;
                v.b = true;
                return v;
            case 'f':
                if (!consume_literal("false")) fail("bad literal");
                v.kind = Value::Kind::Bool;
                return v;
            case 'n':
                if (!consume_literal("null")) fail("bad literal");
                return v;
            default: return parse_number();
        }
    }

    Value parse_object() {
        expect('{');
        Value v;
        v.kind = Value::Kind::Object;
        v.obj = std::make_shared<Object>();
        if (peek() == '}') {
            ++pos_;
            return v;
        }
        while (true) {
            if (peek() != '"') fail("expected key");
            std::string key = parse_string();
            expect(':');
            v.obj->insert_or_assign(std::move(key), parse_value());
            char c = peek();
            ++pos_;
            if (c == '}') break;
            if (c != ',') fail("expected , or }");
        }
        return v;
    }

    Value parse_array() {
        expect('[');
        Value v;
        v.kind = Value::Kind::Array;
        v.arr = std::make_shared<Array>();
        if (peek() == ']') {
            ++pos_;
            return v;
        }
        while (true) {
            v.arr->push_back(parse_value());
            char c = peek();
            ++pos_;
            if (c == ']') break;
            if (c != ',') fail("expected , or ]");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t cp = 0;
        for (int i = 0; i < 4; ++i) {
            char h = s_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= h - '0';
            else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
            else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
            else fail("bad hex digit");
        }
        return cp;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (true) {
            if (pos_ >= s_.size()) fail("unterminated string");
            char c = s_[pos_++];
            if (c == '"') break;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (pos_ >= s_.size()) fail("bad escape");
            char e = s_[pos_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp < 0xDC00 && s_.substr(pos_, 2) == "\\u") {
                        pos_ += 2;
                        uint32_t lo = parse_hex4();
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
        return out;
    }

    Value parse_number() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
        while (pos_ < s_.size()) {
            char c = s_[pos_];
            if ((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+') ++pos_;
            else break;
        }
        if (start == pos_) fail("unexpected character");
        std::string_view tok = s_.substr(start, pos_ - start);
        Value v;
        v.kind = Value::Kind::Number;
        auto [p, ec] = std::from_chars(tok.data(), tok.data() + tok.size(), v.num);
        if (ec != std::errc()) fail("bad number");
        int64_t iv = 0;
        auto [pi, eci] = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
        v.i64 = (eci == std::errc() && pi == tok.data() + tok.size()) ? iv : static_cast<int64_t>(std::llround(v.num));
        return v;
    }
};

}  // namespace

Value parse(std::string_view text) { return Parser(text).parse_root(); }

Value parse_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse(ss.str());
}

}  // namespace nemo::json
