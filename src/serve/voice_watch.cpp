#include "serve/voice_watch.hpp"

#include <stdexcept>

#include "../third_party/httplib.h"

namespace nemo {

VoiceWatch::VoiceWatch(const std::string& url, int poll_ms) {
    const size_t s = url.find("://"), p = s == std::string::npos ? std::string::npos : url.find('/', s + 3);
    if (p == std::string::npos) throw std::runtime_error("voice url: expected http://host:port/path");
    const std::string base = url.substr(0, p), path = url.substr(p);
    th_ = std::thread([this, base, path, poll_ms] {
        httplib::Client c(base);
        c.set_connection_timeout(0, 200000);
        c.set_read_timeout(0, 500000);
        c.set_keep_alive(true);
        while (run_.load()) {
            if (!active_.load()) {
                busy_.store(false);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            bool b = false;
            if (auto r = c.Get(path); r && r->status == 200) {
                size_t k = r->body.find("\"speaking\"");
                if (k != std::string::npos) {
                    k = r->body.find_first_not_of(" :", k + 10);
                    b = k != std::string::npos && r->body.compare(k, 4, "null") != 0 && r->body.compare(k, 5, "false") != 0;
                }
            }
            busy_.store(b);
            std::this_thread::sleep_for(std::chrono::milliseconds(poll_ms));
        }
    });
}

VoiceWatch::~VoiceWatch() {
    run_.store(false);
    if (th_.joinable()) th_.join();
}

}  // namespace nemo
