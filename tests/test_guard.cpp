// test_guard FILE: lines {"keys":[..]|null,"required":[..],"args":"..."}; prints per line: accepted whole (1/0). Plain bytes, no GPU, no tokenizer.
#include <cstdio>
#include <fstream>
#include "../third_party/json.hpp"
#include "serve/tool_guard.hpp"
int main(int, char** a) {
    std::ifstream f(a[1]); std::string l;
    while (std::getline(f, l)) {
        const auto j = nlohmann::json::parse(l); nemo::ToolSpec t;
        if (!j["keys"].is_null()) t.any_key = false, t.keys = j["keys"].get<std::vector<std::string>>();
        t.required = j["required"].get<std::vector<std::string>>();
        nemo::JsonPrefix p(&t); const bool ok = p.feed(j["args"].get<std::string>()) && p.done(); std::puts(ok ? "1" : "0");
    }
}
