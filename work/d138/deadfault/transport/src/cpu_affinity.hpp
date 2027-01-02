#pragma once

#include "halomesh_transport.h"

#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace hm_affinity {

struct OnlineCpus {
    bool mask[CPU_SETSIZE]{};

    OnlineCpus() {
        bool any = false;
        FILE *f = std::fopen("/sys/devices/system/cpu/online", "r");
        if (f != nullptr) {
            char line[1024] = {};
            if (std::fgets(line, sizeof(line), f) != nullptr) {
                parse_ranges(line, any);
            }
            std::fclose(f);
        }
        if (!any) {
            long n = sysconf(_SC_NPROCESSORS_ONLN);
            if (n < 1) n = 1;
            if (n > CPU_SETSIZE) n = CPU_SETSIZE;
            for (long i = 0; i < n; ++i) mask[i] = true;
        }
    }

    void parse_ranges(const char *line, bool &any) {
        const char *p = line;
        while (*p != '\0' && *p != '\n') {
            while (*p == ' ' || *p == '\t') ++p;
            uint32_t first = 0;
            if (!parse_dec(p, &first)) return;
            uint32_t last = first;
            if (*p == '-') {
                ++p;
                if (!parse_dec(p, &last)) return;
            }
            if (last < first || last >= CPU_SETSIZE) return;
            for (uint32_t c = first; c <= last; ++c) {
                mask[c] = true;
                any = true;
            }
            if (*p == ',') {
                ++p;
                continue;
            }
            while (*p == ' ' || *p == '\t') ++p;
            if (*p != '\0' && *p != '\n') return;
            break;
        }
    }

    static bool parse_dec(const char *&p, uint32_t *out) {
        if (*p < '0' || *p > '9') return false;
        uint64_t value = 0;
        while (*p >= '0' && *p <= '9') {
            value = value * 10 + static_cast<uint64_t>(*p - '0');
            if (value > 0xffffffffULL) return false;
            ++p;
        }
        *out = static_cast<uint32_t>(value);
        return true;
    }
};

inline const OnlineCpus &online_cpus() {
    static const OnlineCpus cpus;
    return cpus;
}

inline bool is_online(uint32_t cpu) {
    return cpu < CPU_SETSIZE && online_cpus().mask[cpu];
}

inline bool parse_id_strict(const char *s, size_t len, uint32_t *out) {
    if (s == nullptr || len == 0 || len > 10) return false;
    uint64_t value = 0;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        value = value * 10 + static_cast<uint64_t>(s[i] - '0');
        if (value > 0xffffffffULL) return false;
    }
    *out = static_cast<uint32_t>(value);
    return true;
}

struct AffinityConfig {
    bool has_rdma_cpu = false;
    uint32_t rdma_cpu = 0;
    std::vector<uint32_t> reduce_cpus;
};

inline hm_transport_status_t parse_env(AffinityConfig &cfg) {
    cfg = AffinityConfig{};
    const char *rdma = std::getenv("HALOMESH_RDMA_CPU");
    if (rdma != nullptr && rdma[0] != '\0') {
        uint32_t cpu = 0;
        if (!parse_id_strict(rdma, std::strlen(rdma), &cpu) || !is_online(cpu)) {
            return HM_TRANSPORT_E_INVALID;
        }
        cfg.has_rdma_cpu = true;
        cfg.rdma_cpu = cpu;
    }
    const char *list = std::getenv("HALOMESH_REDUCE_CPUS");
    if (list != nullptr && list[0] != '\0') {
        const char *p = list;
        for (;;) {
            const char *comma = std::strchr(p, ',');
            const size_t len = comma != nullptr ? static_cast<size_t>(comma - p) : std::strlen(p);
            uint32_t cpu = 0;
            if (!parse_id_strict(p, len, &cpu) || !is_online(cpu)) {
                return HM_TRANSPORT_E_INVALID;
            }
            cfg.reduce_cpus.push_back(cpu);
            if (cfg.reduce_cpus.size() > 256) {
                return HM_TRANSPORT_E_INVALID;
            }
            if (comma == nullptr) break;
            p = comma + 1;
        }
    }
    return HM_TRANSPORT_OK;
}

inline hm_transport_status_t pin_thread(uint32_t cpu) {
    if (!is_online(cpu)) {
        return HM_TRANSPORT_E_INVALID;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (rc != 0) {
        return HM_TRANSPORT_E_RDMA_INIT;
    }
    return HM_TRANSPORT_OK;
}

struct GlobalConfig {
    std::mutex mutex;
    bool loaded = false;
    AffinityConfig cfg;
};

inline GlobalConfig &global_config() {
    static GlobalConfig config;
    return config;
}

inline hm_transport_status_t configure_from_env() {
    AffinityConfig cfg;
    hm_transport_status_t st = parse_env(cfg);
    if (st != HM_TRANSPORT_OK) {
        return st;
    }
    if (cfg.has_rdma_cpu) {
        st = pin_thread(cfg.rdma_cpu);
        if (st != HM_TRANSPORT_OK) {
            return st;
        }
    }
    GlobalConfig &g = global_config();
    std::lock_guard<std::mutex> lock(g.mutex);
    g.cfg = cfg;
    g.loaded = true;
    return HM_TRANSPORT_OK;
}

inline void load_without_pinning_for_worker() {
    GlobalConfig &g = global_config();
    {
        std::lock_guard<std::mutex> lock(g.mutex);
        if (g.loaded) return;
    }
    AffinityConfig cfg;
    hm_transport_status_t st = parse_env(cfg);
    if (st != HM_TRANSPORT_OK) {
        std::fprintf(stderr,
                     "halomesh: invalid CPU affinity environment; reducer workers stay unpinned\n");
        return;
    }
    std::lock_guard<std::mutex> lock(g.mutex);
    if (!g.loaded) {
        g.cfg = cfg;
        g.loaded = true;
    }
}

inline void apply_reducer_worker_affinity(unsigned worker_id) {
    load_without_pinning_for_worker();
    std::vector<uint32_t> cpus;
    {
        GlobalConfig &g = global_config();
        std::lock_guard<std::mutex> lock(g.mutex);
        cpus = g.cfg.reduce_cpus;
    }
    if (cpus.empty()) {
        return;
    }
    const uint32_t cpu = cpus[worker_id % cpus.size()];
    if (pin_thread(cpu) != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "halomesh: failed to pin reducer worker %u to CPU %u\n",
                     worker_id, cpu);
    }
}

}  // namespace hm_affinity
