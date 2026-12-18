// Chat template (mistralai-NemoChonk.jinja from llama.cpp PR #35028, reproduced in C++) and the
// output parser for [THINK] / [TOOL_CALLS] ... [ARGS] ... generations.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../../third_party/json.hpp"

namespace nemo {

class TekkenTokenizer;

namespace chat {

using ojson = nlohmann::ordered_json;

// json.dumps(x, ensure_ascii=False) with Python's default separators (", ", ": "), key order kept
// (the template's `tojson`).
std::string py_json(const ojson& j);

struct Rendered {
    std::vector<int32_t> tokens;
    std::vector<std::string> image_urls;  // in [IMG] order (the caller expands each into image tokens)
    std::vector<size_t> image_pos;        // token index of each image placeholder (not yet expanded)
};

// messages: OpenAI-style array (system/user/assistant/tool; content string or parts; assistant
// reasoning_content / tool_calls / prefix; tool tool_call_id). tools: OpenAI tools array or null.
// effort: low | high | max. json_schema: null or a schema object. Throws std::invalid_argument on
// unsupported input (mirrors the template's raise_exception).
Rendered render(const TekkenTokenizer& tok, const ojson& messages, const ojson& tools, const std::string& effort,
                const ojson& json_schema);

// Incremental parser of generated tokens.
class OutputParser {
public:
    explicit OutputParser(const TekkenTokenizer& tok);
    struct Delta {
        std::string reasoning, content;  // newly completed UTF-8 text
    };
    Delta push(int32_t token);  // token != eos
    Delta flush();              // end of generation: remaining bytes
    struct ToolCall {
        std::string name, arguments;
    };
    const std::vector<ToolCall>& tool_calls() const { return calls_; }
    bool in_tool_calls() const { return mode_ == Mode::Name || mode_ == Mode::Args; }

private:
    enum class Mode { Content, Think, Name, Args };
    const TekkenTokenizer& tok_;
    int32_t think_, end_think_, tool_calls_, args_;
    Mode mode_ = Mode::Content;
    std::string pend_;  // bytes of an incomplete UTF-8 sequence
    std::vector<ToolCall> calls_;
    void emit(const std::string& bytes, Delta& d, bool final);
};

// Length of the longest prefix of s that ends on a complete UTF-8 sequence.
size_t utf8_complete(const std::string& s);

}  // namespace chat
}  // namespace nemo
