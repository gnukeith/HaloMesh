#pragma once

#include "bucket_plan.hpp"
#include "execution_policy.hpp"
#include "runtime.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace hm::audio::xdna2::test {

struct FakeClock {
    uint64_t now_ns = 1000000000ull;
    std::vector<uint64_t> sleeps;
    bool fail_sleep = false;
    std::vector<std::string> *event_log = nullptr;
};

inline uint64_t fake_now(void *user) {
    return static_cast<FakeClock *>(user)->now_ns;
}

inline bool fake_sleep(uint64_t delay_ns, void *user) {
    auto *c = static_cast<FakeClock *>(user);
    c->sleeps.push_back(delay_ns);
    if (c->event_log) c->event_log->push_back("sleep:" + std::to_string(delay_ns));
    if (c->fail_sleep) return false;
    c->now_ns += delay_ns;
    return true;
}

inline ExecutionClock make_clock(FakeClock &c) {
    ExecutionClock clk;
    clk.now_ns = fake_now;
    clk.sleep_ns = fake_sleep;
    clk.user = &c;
    return clk;
}

inline std::string sha(char c) { return std::string(64u, c); }

inline AotManifest make_manifest_base() {
    AotManifest m;
    m.fastflowlm_version = kPinnedFlmVersion;
    m.fastflowlm_commit = kPinnedFlmCommit;
    m.fastflowlm_license = kPinnedFlmLicense;
    m.aie_build_image = kPinnedAieBuildImage;
    m.xrt_version = kPinnedXrtVersion;
    m.mlir_aie_commit = kPinnedMlirAieCommit;
    m.peano_version = kPinnedPeanoVersion;
    m.precision = kPureBf16PrecisionId;
    for (uint32_t i = 0; i < kNumBuckets; ++i) {
        m.buckets[i].duration_s = bucket_table()[i].duration_s;
    }
    return m;
}

} // namespace hm::audio::xdna2::test
