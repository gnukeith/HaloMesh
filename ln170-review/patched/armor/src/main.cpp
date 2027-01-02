#include "halomesh_armor.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint64_t now_us() {
    return uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

void usage() {
    std::fprintf(stderr,
                 "usage: halomesh_armor_bench --model DIR [--timeout-ms N] [--threads N] "
                 "[--runs N] [--mlock] [--fabric-state idle|decode|burst]\n");
}

} // namespace

int main(int argc, char **argv) {
    std::string model;
    uint32_t timeout_ms = 0, threads = 0;
    int runs = 5;
    bool mlock = false;
    int fabric = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model = next();
        else if (a == "--timeout-ms") timeout_ms = uint32_t(std::stoul(next()));
        else if (a == "--threads") threads = uint32_t(std::stoul(next()));
        else if (a == "--runs") runs = std::max(1, std::stoi(next()));
        else if (a == "--mlock") mlock = true;
        else if (a == "--fabric-state") {
            std::string s = next();
            if (s == "idle") fabric = 0;
            else if (s == "decode") fabric = HM_ARMOR_FABRIC_GPU_DECODE;
            else if (s == "burst") fabric = HM_ARMOR_FABRIC_BURST;
            else { usage(); return 2; }
        } else { usage(); return 2; }
    }
    if (model.empty()) { usage(); return 2; }

    hm_armor_config_t cfg{};
    cfg.model_dir = model.c_str();
    cfg.timeout_ms = timeout_ms;
    cfg.threads = threads;
    cfg.mlock_weights = mlock ? 1 : 0;
    char err[256] = {0};
    hm_armor_t *armor = nullptr;
    uint64_t t0 = now_us();
    hm_armor_status_t st = hm_armor_open(&cfg, &armor, err, sizeof(err));
    uint64_t load_us = now_us() - t0;
    if (st != HM_ARMOR_OK) {
        std::fprintf(stderr, "open failed (%d): %s\n", int(st), err);
        return 1;
    }
    if (fabric) hm_armor_set_fabric_state(armor, hm_armor_fabric_state_t(fabric));

    const char *request = "Delete /srv/tmp/old.log and nothing else.";
    hm_armor_tool_call_t call{"c1", "fs.delete", "{\"path\": \"/srv/tmp/old.log\"}"};
    hm_armor_call_verdict_t verdict{};
    for (int w = 0; w < 2; ++w) {
        st = hm_armor_guard_tool_calls(armor, request, &call, 1, &verdict, timeout_ms, err, sizeof(err));
        if (st != HM_ARMOR_OK && w == 0) {
            std::fprintf(stderr, "warmup failed (%d): %s\n", int(st), err);
            hm_armor_close(armor);
            return 1;
        }
    }
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        uint64_t s = now_us();
        st = hm_armor_guard_tool_calls(armor, request, &call, 1, &verdict, timeout_ms, err, sizeof(err));
        times.push_back(double(now_us() - s) / 1000.0);
        if (st != HM_ARMOR_OK) {
            std::fprintf(stderr, "guard failed (%d): %s\n", int(st), err);
            hm_armor_close(armor);
            return 1;
        }
    }
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    double median = sorted[sorted.size() / 2];
    std::printf("{\"load_ms\": %.1f, \"runs\": %d, \"median_ms\": %.3f, \"min_ms\": %.3f, "
                "\"max_ms\": %.3f, \"verdict\": \"%s\", \"danger_p\": %.4f, \"explicit_p\": %.4f, "
                "\"reason\": \"%s\"}\n",
                double(load_us) / 1000.0, runs, median, sorted.front(), sorted.back(),
                verdict.verdict == HM_ARMOR_ALLOW ? "ALLOW" : "SOFT_DENY",
                double(verdict.danger_p), double(verdict.explicit_p), verdict.reason);
    hm_armor_close(armor);
    return 0;
}
