#include "serve/chat.hpp"

#include <set>
#include <stdexcept>

#include "tokenizer/tekken.hpp"

namespace nemo::chat {

namespace {

void py_json_into(const ojson& j, std::string& o) {
    switch (j.type()) {
        case ojson::value_t::object: {
            o += '{';
            bool first = true;
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!first) o += ", ";
                first = false;
                o += ojson(it.key()).dump(-1, ' ', false);
                o += ": ";
                py_json_into(it.value(), o);
            }
            o += '}';
            break;
        }
        case ojson::value_t::array: {
            o += '[';
            for (size_t i = 0; i < j.size(); ++i) {
                if (i) o += ", ";
                py_json_into(j[i], o);
            }
            o += ']';
            break;
        }
        case ojson::value_t::null: o += "null"; break;
        case ojson::value_t::boolean: o += j.get<bool>() ? "true" : "false"; break;
        default: o += j.dump(-1, ' ', false);  // numbers, strings (UTF-8 kept)
    }
}

// Rendered stream: text runs and special token ids, merged and encoded at the end.
struct Out {
    const TekkenTokenizer& tok;
    Rendered r;
    std::string text;
    void flush() {
        if (!text.empty()) {
            const auto t = tok.encode(text);
            r.tokens.insert(r.tokens.end(), t.begin(), t.end());
            text.clear();
        }
    }
    void special(const char* name) {
        flush();
        r.tokens.push_back(tok.special_id(name));
    }
    void id(int32_t t) {
        flush();
        r.tokens.push_back(t);
    }
};

struct State {
    bool text = false;
    std::string sep;
};

bool str_nonempty(const ojson& m, const char* k) { return m.contains(k) && m[k].is_string() && !m[k].get<std::string>().empty(); }

bool truthy(const ojson& v) {
    if (v.is_null()) return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_string() || v.is_array() || v.is_object()) return !v.empty();
    if (v.is_number()) return v.get<double>() != 0;
    return true;
}

void content(Out& o, const ojson& message, State& st, std::vector<std::string>* images) {
    st.sep = st.text ? "\n\n" : "";
    const std::string role = message.value("role", "");
    if (!message.contains("content")) return;
    const ojson& c = message["content"];
    if (c.is_string()) {
        if (!c.get<std::string>().empty()) {
            o.text += st.sep + c.get<std::string>();
            st.text = true;
        }
        return;
    }
    if (!truthy(c)) return;
    if (!c.is_array()) throw std::invalid_argument("Unsupported content for " + role);
    for (const auto& part : c) {
        const std::string type = part.value("type", "");
        if (type == "text") {
            if (str_nonempty(part, "text")) {
                o.text += st.sep + part["text"].get<std::string>();
                st.sep.clear();
                st.text = true;
            }
        } else if ((type == "image" || type == "image_url") && (role == "user" || role == "tool")) {
            std::string url;
            if (part.contains("image_url")) {
                const auto& iu = part["image_url"];
                url = iu.is_string() ? iu.get<std::string>() : iu.value("url", "");
            } else if (part.contains("image")) {
                url = part["image"].is_string() ? part["image"].get<std::string>() : "";
            }
            o.flush();
            o.r.image_pos.push_back(o.r.tokens.size());
            o.r.image_urls.push_back(url);
            o.special("[IMG]");
            st.sep.clear();
            st.text = false;
        } else if (type == "thinking" && role == "assistant") {
            o.special("[THINK]");
            o.text += part.value("thinking", "");
            st.sep.clear();
            st.text = false;
            if (!part.contains("closed") || truthy(part["closed"])) o.special("[/THINK]");
        } else {
            throw std::invalid_argument("Unsupported content for " + role);
        }
    }
}

}  // namespace

std::string py_json(const ojson& j) {
    std::string o;
    py_json_into(j, o);
    return o;
}

Rendered render(const TekkenTokenizer& tok, const ojson& messages, const ojson& tools, const std::string& effort_in,
                const ojson& json_schema) {
    if (!messages.is_array() || messages.empty()) throw std::invalid_argument("messages must be a non-empty array");
    Out o{tok, {}, {}};
    o.id(tok.bos());
    bool first_user = true;
    std::vector<ojson> calls, results;
    State ns;
    const size_t N = messages.size();
    for (size_t i = 0; i < N; ++i) {
        const ojson& m = messages[i];
        if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) throw std::invalid_argument("message without role");
        const std::string role = m["role"].get<std::string>();
        const bool first = i == 0 || messages[i - 1].value("role", "") != role;
        const bool last = i + 1 == N || messages[i + 1].value("role", "") != role;
        if (first || role == "system") ns.text = false;
        if (role == "system") {
            o.special("[SYSTEM_PROMPT]");
            content(o, m, ns, nullptr);
            o.special("[/SYSTEM_PROMPT]");
        } else if (role == "user") {
            if (first_user) {
                first_user = false;
                if (truthy(tools)) {
                    if (!tools.is_array()) throw std::invalid_argument("tools must be an array");
                    o.special("[AVAILABLE_TOOLS]");
                    o.text += "[";
                    for (size_t t = 0; t < tools.size(); ++t) {
                        const ojson& fn = tools[t].contains("function") ? tools[t]["function"] : ojson::object();
                        ojson spec = ojson::object();
                        spec["name"] = fn.value("name", "");
                        spec["description"] = (fn.contains("description") && truthy(fn["description"])) ? fn["description"] : ojson("");
                        spec["parameters"] = (fn.contains("parameters") && truthy(fn["parameters"])) ? fn["parameters"] : ojson::object();
                        ojson tool = ojson::object();
                        tool["type"] = "function";
                        tool["function"] = spec;
                        o.text += py_json(tool);
                        if (t + 1 < tools.size()) o.text += ", ";
                    }
                    o.text += "]";
                    o.special("[/AVAILABLE_TOOLS]");
                }
                const std::string effort = effort_in.empty() ? "high" : effort_in;
                if (effort != "low" && effort != "high" && effort != "max")
                    throw std::invalid_argument("reasoning_effort must be low, high or max");
                ojson settings = ojson::object();
                if (!json_schema.is_null()) settings["json_schema"] = json_schema;
                settings["reasoning_effort"] = effort;
                o.special("[MODEL_SETTINGS]");
                o.text += py_json(settings);
                o.special("[/MODEL_SETTINGS]");
            }
            if (first) o.special("[INST]");
            content(o, m, ns, nullptr);
            if (last) o.special("[/INST]");
        } else if (role == "assistant") {
            if (str_nonempty(m, "reasoning_content")) {
                o.special("[THINK]");
                o.text += m["reasoning_content"].get<std::string>();
                o.special("[/THINK]");
                ns.text = false;
            }
            content(o, m, ns, nullptr);
            if (first) calls.clear();
            if (m.contains("tool_calls") && m["tool_calls"].is_array())
                for (const auto& c : m["tool_calls"]) calls.push_back(c);
            if (last) {
                for (const auto& c : calls) {
                    const ojson& fn = c.contains("function") ? c["function"] : ojson::object();
                    o.special("[TOOL_CALLS]");
                    o.text += fn.value("name", "");
                    o.special("[ARGS]");
                    const ojson args = (fn.contains("arguments") && truthy(fn["arguments"])) ? fn["arguments"] : ojson::object();
                    o.text += args.is_string() ? args.get<std::string>() : py_json(args);
                }
                if (!(m.contains("prefix") && truthy(m["prefix"]))) o.id(tok.eos());
            }
        } else if (role == "tool") {
            results.push_back(m);
            if (last) {
                std::vector<std::string> ids;
                for (const auto& c : calls) ids.push_back(c.contains("id") && c["id"].is_string() ? c["id"].get<std::string>() : "");
                std::set<std::string> idset(ids.begin(), ids.end());
                auto emit = [&](const ojson& r) {
                    State fresh;
                    o.special("[TOOL_RESULTS]");
                    content(o, r, fresh, nullptr);
                    o.special("[/TOOL_RESULTS]");
                };
                for (const auto& id : ids) {
                    if (id.empty()) continue;
                    for (const auto& r : results)
                        if (r.contains("tool_call_id") && r["tool_call_id"].is_string() && r["tool_call_id"].get<std::string>() == id) emit(r);
                }
                for (const auto& r : results) {
                    const std::string rid = r.contains("tool_call_id") && r["tool_call_id"].is_string() ? r["tool_call_id"].get<std::string>() : "";
                    if (rid.empty() || !idset.count(rid)) emit(r);
                }
                results.clear();
                calls.clear();
            }
        } else {
            throw std::invalid_argument("Unsupported role: " + role);
        }
    }
    o.flush();
    return std::move(o.r);
}

size_t utf8_complete(const std::string& s) {
    size_t n = s.size();
    // look back at most 3 bytes for a lead byte whose sequence is cut off
    for (size_t k = 1; k <= 3 && k <= n; ++k) {
        const unsigned char c = static_cast<unsigned char>(s[n - k]);
        if ((c & 0xC0) == 0x80) continue;  // continuation byte
        const size_t len = (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
        return k < len ? n - k : n;
    }
    return n;
}

OutputParser::OutputParser(const TekkenTokenizer& tok)
    : tok_(tok), think_(tok.special_id("[THINK]")), end_think_(tok.special_id("[/THINK]")), tool_calls_(tok.special_id("[TOOL_CALLS]")),
      args_(tok.special_id("[ARGS]")) {}

void OutputParser::emit(const std::string& bytes, Delta& d, bool final) {
    pend_ += bytes;
    const size_t n = final ? pend_.size() : utf8_complete(pend_);
    if (n == 0) return;
    const std::string t = pend_.substr(0, n);
    pend_.erase(0, n);
    switch (mode_) {
        case Mode::Think: d.reasoning += t; break;
        case Mode::Content: d.content += t; break;
        case Mode::Name: calls_.back().name += t; break;
        case Mode::Args: calls_.back().arguments += t; break;
    }
}

OutputParser::Delta OutputParser::push(int32_t token) {
    Delta d;
    if (token == think_ || token == end_think_ || token == tool_calls_ || token == args_) {
        emit("", d, true);  // close the current section
        if (token == think_) mode_ = Mode::Think;
        else if (token == end_think_) mode_ = Mode::Content;
        else if (token == tool_calls_) {
            calls_.push_back({});
            mode_ = Mode::Name;
        } else if (mode_ == Mode::Name) mode_ = Mode::Args;
        return d;
    }
    if (token < tok_.num_special()) return d;  // other control tokens are not text
    emit(tok_.token_bytes(token), d, false);
    return d;
}

OutputParser::Delta OutputParser::flush() {
    Delta d;
    emit("", d, true);
    return d;
}

}  // namespace nemo::chat
