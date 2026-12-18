// Tokenizer CLI.
//   nemo_tokenize --tekken FILE --text "hello"            -> ids
//   nemo_tokenize --tekken FILE --json-in strings.json   -> JSON [[ids...], ...] on stdout
//   nemo_tokenize --tekken FILE --bench corpus.txt       -> encode throughput
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "tokenizer/tekken.hpp"
#include "util/json.hpp"

int main(int argc, char** argv) {
    std::string tekken, text, json_in, bench;
    bool have_text = false;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--tekken" && i + 1 < argc) tekken = argv[++i];
        else if (s == "--text" && i + 1 < argc) text = argv[++i], have_text = true;
        else if (s == "--json-in" && i + 1 < argc) json_in = argv[++i];
        else if (s == "--bench" && i + 1 < argc) bench = argv[++i];
        else {
            std::fprintf(stderr, "usage: nemo_tokenize --tekken FILE (--text T | --json-in F | --bench F)\n");
            return 2;
        }
    }
    try {
        auto t0 = std::chrono::steady_clock::now();
        nemo::TekkenTokenizer tok(tekken);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (have_text) {
            auto ids = tok.encode(text);
            for (auto id : ids) std::printf("%d ", id);
            std::printf("\nroundtrip %s (load %.2fs)\n", tok.decode(ids) == text ? "OK" : "MISMATCH", load_s);
        }
        if (!json_in.empty()) {
            const auto arr = nemo::json::parse_file(json_in);
            std::printf("[");
            for (size_t i = 0; i < arr.size(); ++i) {
                const auto ids = tok.encode(arr[i].as_string());
                std::printf("%s[", i ? ",\n" : "");
                for (size_t k = 0; k < ids.size(); ++k) std::printf("%s%d", k ? "," : "", ids[k]);
                std::printf("]");
            }
            std::printf("]\n");
        }
        if (!bench.empty()) {
            std::ifstream f(bench, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            const std::string data = ss.str();
            t0 = std::chrono::steady_clock::now();
            const auto ids = tok.encode(data);
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("%zu bytes -> %zu tokens in %.3f s (%.1f MB/s), roundtrip %s\n", data.size(), ids.size(), s,
                        data.size() / 1e6 / s, tok.decode(ids) == data ? "OK" : "MISMATCH");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
