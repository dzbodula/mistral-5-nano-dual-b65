// Renders chat-template test cases (JSON array of {messages, tools?, reasoning_effort?, json_schema?})
// and prints one JSON string per case (the decoded prompt, special tokens as their names), for the
// comparison against the Jinja template in tests/chat/check_template.py.
#include <cstdio>
#include <fstream>
#include <sstream>

#include "serve/chat.hpp"
#include "tokenizer/tekken.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: nemo_chatrender TEKKEN_JSON CASES_JSON\n");
        return 2;
    }
    nemo::TekkenTokenizer tok(argv[1]);
    std::ifstream f(argv[2]);
    std::stringstream ss;
    ss << f.rdbuf();
    const auto cases = nemo::chat::ojson::parse(ss.str());
    nemo::chat::ojson out = nemo::chat::ojson::array();
    for (const auto& c : cases) {
        try {
            const auto r = nemo::chat::render(tok, c["messages"], c.contains("tools") ? c["tools"] : nemo::chat::ojson(),
                                              c.value("reasoning_effort", ""), c.contains("json_schema") ? c["json_schema"] : nemo::chat::ojson());
            std::string text;
            for (int32_t t : r.tokens) text += tok.token_bytes(t);  // special tokens as their names
            out.push_back({{"text", text}, {"ntok", r.tokens.size()}});
        } catch (const std::exception& e) {
            out.push_back({{"error", e.what()}});
        }
    }
    std::printf("%s\n", out.dump(1).c_str());
    return 0;
}
