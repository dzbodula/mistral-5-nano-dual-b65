// Minimal JSON DOM parser: enough for params.json, safetensors headers and the
// index file. Not a general-purpose library: no \u surrogate pairs beyond BMP,
// numbers parsed as double (+ int64 when integral).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nemo::json {

struct Value;
using Object = std::map<std::string, Value, std::less<>>;
using Array = std::vector<Value>;

struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    double num = 0.0;
    int64_t i64 = 0;
    std::string str;
    std::shared_ptr<Array> arr;
    std::shared_ptr<Object> obj;

    bool is_null() const { return kind == Kind::Null; }
    bool is_object() const { return kind == Kind::Object; }
    bool is_array() const { return kind == Kind::Array; }
    bool is_string() const { return kind == Kind::String; }
    bool is_number() const { return kind == Kind::Number; }

    const Value& operator[](std::string_view key) const {
        static const Value null_value;
        if (kind != Kind::Object) return null_value;
        auto it = obj->find(key);
        return it == obj->end() ? null_value : it->second;
    }
    const Value& operator[](size_t idx) const { return arr->at(idx); }
    bool has(std::string_view key) const { return kind == Kind::Object && obj->find(key) != obj->end(); }
    size_t size() const {
        if (kind == Kind::Array) return arr->size();
        if (kind == Kind::Object) return obj->size();
        return 0;
    }

    int64_t as_int() const {
        if (kind != Kind::Number) throw std::runtime_error("json: expected number");
        return i64;
    }
    double as_double() const {
        if (kind != Kind::Number) throw std::runtime_error("json: expected number");
        return num;
    }
    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("json: expected string");
        return str;
    }
    bool as_bool() const {
        if (kind != Kind::Bool) throw std::runtime_error("json: expected bool");
        return b;
    }
};

Value parse(std::string_view text);
Value parse_file(const std::string& path);

}  // namespace nemo::json
