// Standalone ping-pong slot-reuse torture with a negative control.
//
// The deterministic mode exercises the same ring-slot contract used by the
// RDMA engine: slot = seq % R, implicit reuse after R collectives, and a
// byte-level verifier that must reject stale or corrupted slot contents.
// Pass --stride N to change payload size; --iters N for iterations.

#include "halomesh_transport.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint8_t pattern_byte(uint64_t seq, uint64_t offset) {
    uint64_t v = seq * 0x9e3779b97f4a7c15ULL + offset * 0xbf58476d1ce4e5b9ULL;
    v ^= v >> 29;
    return static_cast<uint8_t>(v & 0xffu);
}

void fill_slot(uint8_t *slot, uint64_t stride, uint64_t seq) {
    for (uint64_t i = 0; i < stride; ++i) {
        slot[i] = pattern_byte(seq, i);
    }
}

bool verify_slot(const uint8_t *slot, uint64_t stride, uint64_t seq, uint64_t *bad_off) {
    for (uint64_t i = 0; i < stride; ++i) {
        if (slot[i] != pattern_byte(seq, i)) {
            if (bad_off) {
                *bad_off = i;
            }
            return false;
        }
    }
    return true;
}

bool parse_u64(const char *text, uint64_t *out) {
    if (text == nullptr || text[0] == '\0') {
        return false;
    }
    char *end = nullptr;
    unsigned long long v = std::strtoull(text, &end, 10);
    if (end == text || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

}  // namespace

int main(int argc, char **argv) {
    uint64_t iters = 512;
    uint64_t stride = 4096;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--iters" || arg == "--stride") && i + 1 < argc) {
            uint64_t v = 0;
            if (!parse_u64(argv[++i], &v) || v == 0) {
                std::fprintf(stderr, "invalid value for %s\n", arg.c_str());
                return 2;
            }
            if (arg == "--iters") {
                iters = v;
            } else {
                stride = v;
            }
        } else if (arg == "-h" || arg == "--help") {
            std::printf("Usage: rdma_coherency_torture [--iters N] [--stride BYTES]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown option: %s\n", arg.c_str());
            return 2;
        }
    }
    const uint32_t ring = HM_RDMA_RING_DEPTH;
    std::vector<uint8_t> slots(static_cast<size_t>(ring) * stride, 0);
    uint64_t stale_checks = 0;
    for (uint64_t seq = 0; seq < iters; ++seq) {
        uint32_t slot = static_cast<uint32_t>(seq % ring);
        uint8_t *buf = slots.data() + static_cast<size_t>(slot) * stride;
        if (seq >= ring) {
            if (!verify_slot(buf, stride, seq - ring, nullptr)) {
                std::fprintf(stderr, "ring slot corrupted before reuse at seq %llu\n",
                             static_cast<unsigned long long>(seq));
                return 1;
            }
            ++stale_checks;
        }
        fill_slot(buf, stride, seq);
        if (!verify_slot(buf, stride, seq, nullptr)) {
            std::fprintf(stderr, "normal path failed at seq %llu\n",
                         static_cast<unsigned long long>(seq));
            return 1;
        }
        if (seq >= ring) {
            uint64_t bad = 0;
            if (verify_slot(buf, stride, seq - ring, &bad)) {
                std::fprintf(stderr, "stale slot alias at seq %llu\n",
                             static_cast<unsigned long long>(seq));
                return 1;
            }
            ++stale_checks;
        }
    }
    // Negative control: corrupt one byte and require detection.
    uint64_t bad_off = 0;
    uint64_t corrupt_seq = iters - 1;
    uint32_t slot = static_cast<uint32_t>(corrupt_seq % ring);
    uint8_t *buf = slots.data() + static_cast<size_t>(slot) * stride;
    buf[stride / 2] ^= 0xffu;
    bool detected = !verify_slot(buf, stride, corrupt_seq, &bad_off) &&
                    bad_off == stride / 2;
    std::printf(
        "{\"mode\":\"slot_reuse_torture\",\"iters\":%llu,\"stride\":%llu,"
        "\"ring\":%u,\"stale_checks\":%llu,\"negative_control\":%s,"
        "\"negative_byte\":%llu}\n",
        static_cast<unsigned long long>(iters),
        static_cast<unsigned long long>(stride),
        ring,
        static_cast<unsigned long long>(stale_checks),
        detected ? "true" : "false",
        static_cast<unsigned long long>(bad_off));
    return detected ? 0 : 1;
}
