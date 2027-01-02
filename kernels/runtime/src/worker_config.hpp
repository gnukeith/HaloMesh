#pragma once

#include "halomesh_runtime.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <utility>

#ifndef HM_NEMO_NANO
#define HM_NEMO_NANO 0
#endif

namespace {

std::string env_str(const char *name) {
    const char *v = std::getenv(name);
    return v ? std::string(v) : std::string();
}

uint64_t env_u64(const char *name, uint64_t def) {
    const char *v = std::getenv(name);
    if (!v || !*v) return def;
    return std::strtoull(v, nullptr, 0);
}

bool legacy_shard_env_set() {
    static constexpr const char *kLegacyShardEnv[] = {
        "HALOMESH_INDEX", "HALOMESH_TEXT", "HALOMESH_MTP", "HALOMESH_VISION",
        "HALOMESH_TEXT_BYTES", "HALOMESH_MTP_BYTES", "HALOMESH_VISION_BYTES",
    };
    for (const char *name : kLegacyShardEnv) {
        const char *value = std::getenv(name);
        if (value && *value) return true;
    }
    return false;
}

bool parse_link(const std::string &text, hm_runtime_link_cfg_t *link, uint32_t *peer_id,
                std::string *store) {
    /* dev:netdev:local_ip:peer_ip:peer_id:gid:port */
    unsigned long long pid = 0, gid = 0, port = 1;
    char dev[64] = {}, net[32] = {}, lip[64] = {}, pip[64] = {};
    if (std::sscanf(text.c_str(), "%63[^:]:%31[^:]:%63[^:]:%63[^:]:%llu:%llu:%llu", dev, net,
                    lip, pip, &pid, &gid, &port) != 7)
        return false;
    store[0] = dev;
    store[1] = net;
    store[2] = lip;
    store[3] = pip;
    link->dev_name = store[0].c_str();
    link->netdev = store[1].c_str();
    link->local_ip = store[2].c_str();
    link->peer_ip = store[3].c_str();
    *peer_id = uint32_t(pid);
    link->peer_id = uint32_t(pid);
    link->gid_index = uint8_t(gid);
    link->port_num = uint8_t(port);
    return true;
}

} // namespace

#if HM_NEMO_NANO
constexpr size_t kGgufParts = 2;
#else
constexpr size_t kGgufParts = 6;
#endif

inline bool parse_gguf_shards(const std::string &raw,
                              std::array<std::string, kGgufParts> *out) {
    auto is_space = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    size_t start = 0;
    for (size_t i = 0; i < out->size(); ++i) {
        size_t comma = raw.find(',', start);
        if ((comma == std::string::npos) != (i + 1 == out->size())) return false;
        size_t end = comma == std::string::npos ? raw.size() : comma;
        size_t b = start, e = end;
        while (b < e && is_space(raw[b])) ++b;
        while (e > b && is_space(raw[e - 1])) --e;
        if (e == b) return false;
        std::string path = raw.substr(b, e - b);
        for (size_t j = 0; j < i; ++j)
            if ((*out)[j] == path) return false;
        (*out)[i] = std::move(path);
        if (comma == std::string::npos) return true;
        start = comma + 1;
    }
    return false;
}

inline int run_configured_rank(hm_engine_status_t (*run)(hm_engine_t *)) {
    std::string index_path = env_str("HALOMESH_INDEX");
    std::string text_path = env_str("HALOMESH_TEXT");
    std::string mtp_path = env_str("HALOMESH_MTP");
    std::string vision_path = env_str("HALOMESH_VISION");
    std::string gguf_raw = env_str("HALOMESH_GGUF_SHARDS");
    std::array<std::string, kGgufParts> gguf_paths{};
    const bool use_gguf = gguf_raw.find_first_not_of(" \t\r\n") != std::string::npos;
    if (use_gguf) {
        if (legacy_shard_env_set()) {
            std::fprintf(stderr,
                         "halomesh_worker: HALOMESH_GGUF_SHARDS cannot be combined with legacy "
                         "shard settings\n");
            return 2;
        }
        if (!parse_gguf_shards(gguf_raw, &gguf_paths)) {
            std::fprintf(stderr,
                         "halomesh_worker: HALOMESH_GGUF_SHARDS must list %zu nonempty distinct "
                         "target GGUF parts\n",
                         kGgufParts);
            return 2;
        }
    } else if (index_path.empty() || text_path.empty()) {
        std::fprintf(stderr,
                     "halomesh_worker: set HALOMESH_GGUF_SHARDS (%zu paths) or "
                     "HALOMESH_INDEX/HALOMESH_TEXT, plus fabric env\n",
                     kGgufParts);
        return 2;
    }
    hm_engine_config_t cfg{};
    cfg.abi_version = HM_ENGINE_ABI_VERSION;
    cfg.rank = uint32_t(env_u64("HALOMESH_RANK", 1));
    cfg.world_size = HM_ENGINE_WORLD_SIZE;
    cfg.kv_pool_bytes = env_u64("HALOMESH_KV_POOL", 4ULL * 1024 * 1024 * 1024);
    cfg.hot_cache_bytes = env_u64("HALOMESH_HOT_CACHE", 0);
    cfg.load_queue_depth = uint32_t(env_u64("HALOMESH_LOAD_DEPTH", 16));
    cfg.index_path = (!use_gguf && !index_path.empty()) ? index_path.c_str() : nullptr;
    cfg.tokenizer_path = nullptr;
    hm_engine_t *eng = nullptr;
    hm_engine_status_t st = hm_engine_create(&cfg, &eng);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "hm_engine_create failed: %d\n", int(st));
        return 1;
    }
    std::array<const char *, kGgufParts> gguf_ptrs{};
    if (use_gguf)
        for (size_t i = 0; i < gguf_paths.size(); ++i) gguf_ptrs[i] = gguf_paths[i].c_str();
    hm_load_shards_req_t req{};
    req.text_path = use_gguf ? nullptr : text_path.c_str();
    req.mtp_path = use_gguf || mtp_path.empty() ? nullptr : mtp_path.c_str();
    req.vision_path = use_gguf || vision_path.empty() ? nullptr : vision_path.c_str();
    req.expected_bytes[0] = use_gguf ? 0 : env_u64("HALOMESH_TEXT_BYTES", 0);
    req.expected_bytes[1] = use_gguf ? 0 : env_u64("HALOMESH_MTP_BYTES", 0);
    req.expected_bytes[2] = use_gguf ? 0 : env_u64("HALOMESH_VISION_BYTES", 0);
    req.verify_blake3 = uint8_t(env_u64("HALOMESH_VERIFY", 0));
    req.gguf_paths = use_gguf ? gguf_ptrs.data() : nullptr;
    req.gguf_count = use_gguf ? uint32_t(kGgufParts) : 0u;
    hm_load_shards_out_t lout{};
    st = hm_engine_load_shards(eng, &req, &lout);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "hm_engine_load_shards failed: %d stage=%u file=%u tensor=%llu\n",
                     int(st), lout.error_stage, lout.error_file,
                     static_cast<unsigned long long>(lout.error_tensor_id));
        hm_engine_destroy(eng);
        std::fflush(nullptr);
        _exit(1);
    }
    hm_runtime_fabric_config_t fc{};
    fc.abi_version = HM_RUNTIME_ABI_VERSION;
    fc.node_id = uint32_t(env_u64("HALOMESH_NODE_ID", cfg.rank));
    fc.qps_per_peer = uint32_t(env_u64("HALOMESH_QPS", 2));
    fc.timeout_ms = uint32_t(env_u64("HALOMESH_TIMEOUT_MS", 30000));
    std::string key = env_str("HALOMESH_KEY");
    if (key.empty()) {
        std::fprintf(stderr, "halomesh_worker: HALOMESH_KEY required\n");
        hm_engine_destroy(eng);
        std::fflush(nullptr);
        _exit(2);
    }
    fc.key_path = key.c_str();
    std::string l0 = env_str("HALOMESH_LINK0"), l1 = env_str("HALOMESH_LINK1");
    std::string ls0[4], ls1[4];
    uint32_t peer0 = 0, peer1 = 0;
    if (!parse_link(l0, &fc.links[0], &peer0, ls0) || !parse_link(l1, &fc.links[1], &peer1, ls1)) {
        std::fprintf(stderr, "halomesh_worker: invalid HALOMESH_LINK0/1 format\n");
        hm_engine_destroy(eng);
        std::fflush(nullptr);
        _exit(2);
    }
    std::string e1 = env_str("HALOMESH_ENGRAM1"), e14 = env_str("HALOMESH_ENGRAM14");
    std::string tmap = env_str("HALOMESH_TOKEN_MAP");
    fc.engram_layer1_path = e1.c_str();
    fc.engram_layer14_path = e14.c_str();
    fc.engram_token_map_path = tmap.c_str();
    fc.engram_hot_bytes = env_u64("HALOMESH_ENGRAM_HOT", 0);
    st = hm_engine_connect_fabric(eng, &fc);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "hm_engine_connect_fabric failed: %d\n", int(st));
        hm_engine_destroy(eng);
        std::fflush(nullptr);
        _exit(1);
    }
    st = run(eng);
    if (st != HM_ENGINE_OK) {
        std::fprintf(stderr, "rank stopped: %d\n", int(st));
        std::fflush(stderr);
    }
    hm_engine_destroy(eng);
    // Bypass OpenSSL/ROCm static destructors after bounded teardown so any
    // detached snapshot writer or retained worker cannot race process exit.
    std::fflush(nullptr);
    _exit(st == HM_ENGINE_OK ? 0 : 1);
}
