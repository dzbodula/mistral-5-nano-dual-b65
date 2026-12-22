// Watches a speech service on this machine: busy() is true while it is speaking (its /health answers {"speaking": "<id>"}; null when silent).
// Polls only while a request is being answered here. A service that is down or slow counts as silent.
#pragma once
#include <atomic>
#include <chrono>
#include <memory>
#include <string>
#include <thread>

namespace nemo {

class VoiceWatch {
public:
    VoiceWatch(const std::string& url, int poll_ms);  // http://host:port/path
    ~VoiceWatch();
    void active(bool on) { active_.store(on); }
    bool busy() const { return busy_.load(); }

private:
    std::atomic<bool> run_{true}, active_{false}, busy_{false};
    std::thread th_;
};

}  // namespace nemo
