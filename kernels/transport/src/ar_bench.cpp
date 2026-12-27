// Standalone 3-node RoCE v2 AllReduce microbenchmark using the production engine.
//
// Bootstrap is a per-link HMAC-SHA256 authenticated handshake over the fabric
// netdev. All tensor payload traffic uses raw verbs RC RDMA writes; there is no
// tensor TCP fallback. Each iteration carries per-rank/per-iteration salted
// values and verifies every output byte against the canonical FP32 oracle.

#include "halomesh_transport.h"

#include <time.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

struct BenchMode {
    const char *name;
    hm_rdma_mode_t id;
    bool two_round;
    hm_rdma_dtype_t input;
    hm_rdma_dtype_t output;
};

constexpr auto fp32 = HM_RDMA_DTYPE_FP32;
constexpr auto bf16 = HM_RDMA_DTYPE_BF16;
constexpr BenchMode modes[] = {
    {"one_round_fp32", HM_RDMA_MODE_ONE_ROUND_FP32, false, fp32, fp32},
    {"two_round_fp32", HM_RDMA_MODE_TWO_ROUND_FP32, true, fp32, fp32},
    {"one_round_bf16", HM_RDMA_MODE_ONE_ROUND_BF16, false, bf16, fp32},
    {"prefill_rs_bf16_ag", HM_RDMA_MODE_PREFILL_RS_BF16_AG, true, fp32, bf16},
    {"bf16_to_bf16", HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16, false, bf16, bf16},
    {"f32_to_bf16", HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16, false, fp32, bf16},
    {"prefill_bf16_rs_ag", HM_RDMA_MODE_PREFILL_BF16_RS_AG, true, bf16, bf16},
};

struct Options {
    uint32_t node_id = 0;
    uint32_t payload_bytes = 20480;
    uint32_t iters = 100;
    uint32_t warmup = 2;
    uint32_t slots = HM_RDMA_RING_DEPTH;
    uint32_t qps = HM_RDMA_DEFAULT_QPS;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t tail_cols = 0;
    uint32_t chunks = 0;
    uint64_t threshold_bytes = HM_RDMA_DEFAULT_THRESHOLD_BYTES;
    bool threshold_set = false;
    uint64_t timeout_ns = HM_RDMA_DEFAULT_TIMEOUT_NS * 5;
    uint64_t stripe_bytes = HM_RDMA_STRIPE_MIN_BYTES;
    std::string key_file;
    const BenchMode *mode = nullptr;  // Legacy automatic FP32 protocol selection.
    std::string dev[2];
    std::string netdev[2];
    std::string local_ip[2];
    std::string peer_ip[2];
    uint32_t peer_id[2] = {0, 0};
    uint32_t gid_index[2] = {0, 0};
    bool verify = true;
};

void usage(FILE *out) {
    std::fprintf(
        out,
        "Usage: ar_bench --node-id 0|1|2 --dev0 DEV --dev1 DEV "
        "--netdev0 IF --netdev1 IF --peer0 ID --peer1 ID --gid0 IDX --gid1 IDX "
        "--local-ip0 IP --local-ip1 IP --peer-ip0 IP --peer-ip1 IP "
        "[--key-file PATH] [--payload-bytes N] [--iters N] [--warmup N] "
        "[--slots N] [--qps 1|2|4] [--threshold-bytes N] [--stripe-bytes N] "
        "[--rows N --cols N [--tail-cols N]] [--chunks N] "
        "[--mode one_round_fp32|two_round_fp32|one_round_bf16|prefill_rs_bf16_ag|"
        "bf16_to_bf16|f32_to_bf16|prefill_bf16_rs_ag|allreduce|fp32|bf16|prefill] [--timeout-ms N] [--no-verify]\n"
        "--chunks N requires an explicit two-round --mode (two_round_fp32, prefill_rs_bf16_ag, or prefill_bf16_rs_ag).\n"
        "HM_RDMA_TWO_ROUND_THRESHOLD overrides the automatic one-round threshold when --threshold-bytes is absent.\n");
}

bool parse_u64(const std::string &text, uint64_t &out) {
    if (text.empty() || text.size() > 20) {
        return false;
    }
    uint64_t v = 0;
    for (char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (std::numeric_limits<uint64_t>::max() - d) / 10) {
            return false;
        }
        v = v * 10 + d;
    }
    out = v;
    return true;
}

bool parse_u32(const std::string &text, uint32_t &out, uint32_t max_value) {
    uint64_t v = 0;
    if (!parse_u64(text, v) || v > max_value) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_args(int argc, char **argv, Options &opt) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            usage(stdout);
            std::exit(0);
        }
        if (arg == "--no-verify") {
            opt.verify = false;
            continue;
        }
        if (i + 1 >= argc) {
            std::fprintf(stderr, "missing value for %s\n", arg.c_str());
            return false;
        }
        std::string val = argv[++i];
        uint64_t num = 0;
        uint32_t u32 = 0;
        if (arg == "--node-id" && parse_u32(val, u32, HM_RDMA_WORLD_SIZE - 1)) {
            opt.node_id = u32;
        } else if (arg == "--payload-bytes" &&
                   parse_u32(val, u32, std::numeric_limits<uint32_t>::max())) {
            opt.payload_bytes = u32;
        } else if (arg == "--iters" && parse_u32(val, u32, 10000000u)) {
            opt.iters = u32;
        } else if (arg == "--warmup" && parse_u32(val, u32, 1000000u)) {
            opt.warmup = u32;
        } else if (arg == "--slots" && parse_u32(val, u32, HM_RDMA_MAX_SLOTS)) {
            opt.slots = u32;
        } else if (arg == "--qps" && parse_u32(val, u32, 4u)) {
            opt.qps = u32;
        } else if (arg == "--rows" && parse_u32(val, u32, 1000000u)) {
            opt.rows = u32;
        } else if (arg == "--cols" && parse_u32(val, u32, 1000000u)) {
            opt.cols = u32;
        } else if (arg == "--tail-cols" && parse_u32(val, u32, 1000000u)) {
            opt.tail_cols = u32;
        } else if (arg == "--threshold-bytes" && parse_u64(val, num) && num != 0) {
            opt.threshold_bytes = num;
            opt.threshold_set = true;
        } else if (arg == "--stripe-bytes" && parse_u64(val, num)) {
            opt.stripe_bytes = num;
        } else if (arg == "--chunks" && parse_u32(val, u32, HM_RDMA_MAX_TILES)) {
            opt.chunks = u32;
        } else if (arg == "--timeout-ms" && parse_u64(val, num) && num != 0 &&
                   num <= 3600000ULL) {
            opt.timeout_ns = num * 1000000ULL;
        } else if (arg == "--key-file") {
            opt.key_file = val;
        } else if (arg == "--mode") {
            opt.mode = nullptr;
            if (val == "allreduce" || val == "fp32") continue;
            if (val == "bf16") val = "one_round_bf16";
            if (val == "prefill") val = "prefill_rs_bf16_ag";
            for (const auto &mode : modes) {
                if (val == mode.name) opt.mode = &mode;
            }
            if (!opt.mode) {
                std::fprintf(stderr, "invalid mode: %s\n", val.c_str());
                return false;
            }
        } else if (arg == "--dev0") {
            opt.dev[0] = val;
        } else if (arg == "--dev1") {
            opt.dev[1] = val;
        } else if (arg == "--netdev0") {
            opt.netdev[0] = val;
        } else if (arg == "--netdev1") {
            opt.netdev[1] = val;
        } else if (arg == "--peer0" && parse_u32(val, u32, HM_RDMA_WORLD_SIZE - 1)) {
            opt.peer_id[0] = u32;
        } else if (arg == "--peer1" && parse_u32(val, u32, HM_RDMA_WORLD_SIZE - 1)) {
            opt.peer_id[1] = u32;
        } else if (arg == "--gid0" && parse_u32(val, u32, 255u)) {
            opt.gid_index[0] = u32;
        } else if (arg == "--gid1" && parse_u32(val, u32, 255u)) {
            opt.gid_index[1] = u32;
        } else if (arg == "--local-ip0") {
            opt.local_ip[0] = val;
        } else if (arg == "--local-ip1") {
            opt.local_ip[1] = val;
        } else if (arg == "--peer-ip0") {
            opt.peer_ip[0] = val;
        } else if (arg == "--peer-ip1") {
            opt.peer_ip[1] = val;
        } else {
            std::fprintf(stderr, "unknown or invalid option: %s %s\n", arg.c_str(), val.c_str());
            return false;
        }
    }
    return true;
}

float salted_partial(uint32_t rank, uint32_t iter, uint64_t index) {
    uint64_t x = (static_cast<uint64_t>(rank) + 1) * 0x9E3779B97F4A7C15ULL ^
                 (static_cast<uint64_t>(iter) + 1) * 0xC2B2AE3D27D4EB4FULL ^
                 (index + 1) * 0x165667B19E3779F9ULL;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    uint32_t exp = 120u + static_cast<uint32_t>((x >> 35) % 8u);
    uint32_t mant = static_cast<uint32_t>(x & 0x7fffffu);
    uint32_t sign = static_cast<uint32_t>((x >> 47) & 1u) << 31;
    uint32_t bits = sign | (exp << 23) | mant;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float oracle_partial(const BenchMode &mode, uint32_t rank, uint32_t iter, uint64_t index) {
    float v = salted_partial(rank, iter, index);
    if (mode.input == bf16) {
        return hm_rdma_bf16_to_f32(hm_rdma_f32_to_bf16_rne(v));
    }
    return v;
}

void fill_tx(const Options &opt, hm_rdma_collective_t &coll, uint32_t iter) {
    if (opt.mode->input == bf16) {
        uint16_t *dst = static_cast<uint16_t *>(coll.tx);
        size_t n = static_cast<size_t>(coll.input_bytes / sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) {
            dst[i] = hm_rdma_f32_to_bf16_rne(salted_partial(opt.node_id, iter, i));
        }
        return;
    }
    float *dst = static_cast<float *>(coll.tx);
    size_t n = static_cast<size_t>(coll.input_bytes / sizeof(float));
    for (size_t i = 0; i < n; ++i) {
        dst[i] = salted_partial(opt.node_id, iter, i);
    }
}

bool verify_result(const Options &opt, const hm_rdma_collective_t &coll, uint32_t iter) {
    uint32_t dtype = 0;
    const void *data = nullptr;
    uint64_t bytes = 0;
    if (hm_rdma_collective_result_view(&coll, &dtype, &data, &bytes) != HM_TRANSPORT_OK ||
        data == nullptr || bytes != coll.output_bytes) {
        std::fprintf(stderr, "typed result view failed\n");
        return false;
    }
    if (dtype != opt.mode->output || bytes != opt.payload_bytes / (dtype == bf16 ? 2 : 1)) {
        std::fprintf(stderr, "unexpected output dtype/bytes\n");
        return false;
    }
    for (size_t i = 0; i < opt.payload_bytes / 4; ++i) {
        float p0 = oracle_partial(*opt.mode, 0, iter, i);
        float p1 = oracle_partial(*opt.mode, 1, iter, i);
        float p2 = oracle_partial(*opt.mode, 2, iter, i);
        float sum = (p0 + p1) + p2;
        if (dtype == bf16) {
            uint16_t got = static_cast<const uint16_t *>(data)[i];
            uint16_t ref = hm_rdma_f32_to_bf16_rne(sum);
            if (got != ref) {
                std::fprintf(stderr, "verification mismatch at %zu (bf16): got %04x expected %04x\n",
                             i, static_cast<unsigned>(got), static_cast<unsigned>(ref));
                return false;
            }
        } else {
            float got = static_cast<const float *>(data)[i];
            if (std::memcmp(&sum, &got, sizeof(float)) != 0) {
                std::fprintf(stderr, "verification mismatch at %zu: got %.9g expected %.9g\n",
                             i, static_cast<double>(got), static_cast<double>(sum));
                return false;
            }
        }
    }
    return true;
}

uint64_t elapsed_ns(const struct timespec &a, const struct timespec &b) {
    return static_cast<uint64_t>(b.tv_sec - a.tv_sec) * 1000000000ULL +
           static_cast<uint64_t>(b.tv_nsec - a.tv_nsec);
}

uint64_t percentile(const std::vector<uint64_t> &sorted, size_t num, size_t den) {
    if (sorted.empty()) {
        return 0;
    }
    size_t idx = sorted.size() * num / den;
    if (idx >= sorted.size()) {
        idx = sorted.size() - 1;
    }
    return sorted[idx];
}

}  // namespace

int main(int argc, char **argv) {
    Options opt;
    if (!parse_args(argc, argv, opt)) {
        usage(stderr);
        return 2;
    }
    if (!opt.threshold_set) {
        const char *threshold_env = std::getenv("HM_RDMA_TWO_ROUND_THRESHOLD");
        if (threshold_env != nullptr && threshold_env[0] != '\0') {
            uint64_t value = 0;
            if (!parse_u64(threshold_env, value) || value == 0) {
                std::fprintf(stderr, "invalid HM_RDMA_TWO_ROUND_THRESHOLD\n");
                return 2;
            }
            opt.threshold_bytes = value;
        }
    }
    if (opt.node_id >= HM_RDMA_WORLD_SIZE || opt.payload_bytes == 0 ||
        (opt.payload_bytes % 4) != 0 ||
        opt.payload_bytes > HM_RDMA_MAX_PAYLOAD_BYTES || opt.iters == 0 ||
        opt.slots < 2 || opt.slots > HM_RDMA_MAX_SLOTS ||
        !(opt.qps == 1 || opt.qps == 2 || opt.qps == 4)) {
        std::fprintf(stderr, "invalid options\n");
        return 2;
    }
    if ((opt.rows == 0) != (opt.cols == 0)) {
        std::fprintf(stderr, "--rows and --cols must be supplied together\n");
        return 2;
    }
    if (opt.rows != 0) {
        uint64_t cells = static_cast<uint64_t>(opt.rows) * opt.cols;
        if (opt.tail_cols > opt.cols || cells > UINT64_MAX / 4 ||
            cells * 4 != opt.payload_bytes) {
            std::fprintf(stderr, "rows*cols*4 must equal payload-bytes and tail<=cols\n");
            return 2;
        }
    } else if (opt.tail_cols != 0) {
        std::fprintf(stderr, "--tail-cols requires --rows and --cols\n");
        return 2;
    }
    bool automatic = !opt.mode && opt.rows == 0 && opt.chunks == 0;
    if (!opt.mode) {
        int protocol = automatic ? hm_rdma_select_protocol(opt.payload_bytes, opt.threshold_bytes) : 0;
        opt.mode = &modes[protocol];
    }
    if (opt.chunks > 0 && !opt.mode->two_round) {
        std::fprintf(stderr, "--chunks requires a two-round mode\n");
        return 2;
    }
    const uint64_t input_bytes = opt.payload_bytes / (opt.mode->input == bf16 ? 2 : 1);
    uint64_t egress_bytes = 0;
    if (opt.mode->two_round && opt.rows != 0) {
        std::fprintf(stderr, "two-round modes require three nonempty shards and no rows\n");
        return 2;
    }
    if (hm_rdma_mode_egress_bytes(opt.payload_bytes, opt.mode->id, opt.node_id,
                                  &egress_bytes) != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "mode/payload has no valid egress layout\n");
        return 2;
    }
    if (static_cast<uint64_t>(opt.warmup) + opt.iters > 0xffffffffULL) {
        std::fprintf(stderr, "warmup + iters overflow\n");
        return 2;
    }
    for (int i = 0; i < 2; ++i) {
        if (opt.dev[i].empty() || opt.netdev[i].empty() ||
            opt.local_ip[i].empty() || opt.peer_ip[i].empty() ||
            opt.peer_id[i] >= HM_RDMA_WORLD_SIZE ||
            opt.peer_id[i] == opt.node_id ||
            (i == 1 && opt.peer_id[1] == opt.peer_id[0])) {
            std::fprintf(stderr, "invalid link %d configuration\n", i);
            return 2;
        }
    }
    hm_rdma_config_t cfg;
    if (hm_rdma_config_default(&cfg, opt.node_id) != HM_TRANSPORT_OK) {
        return 2;
    }
    cfg.max_payload_bytes = opt.payload_bytes;
    cfg.slots = opt.slots;
    cfg.inline_bytes = HM_RDMA_INLINE_MAX_BYTES;
    cfg.one_round_threshold_bytes = opt.threshold_bytes;
    cfg.collective_timeout_ns = opt.timeout_ns;
    cfg.watchdog_period_ms = 5;
    cfg.qps_per_peer = opt.qps;
    cfg.stripe_min_bytes = opt.stripe_bytes;
    if (!opt.key_file.empty()) {
        std::snprintf(cfg.key_path, sizeof(cfg.key_path), "%s", opt.key_file.c_str());
    }
    for (int i = 0; i < 2; ++i) {
        std::snprintf(cfg.links[i].dev_name, sizeof(cfg.links[i].dev_name), "%s", opt.dev[i].c_str());
        std::snprintf(cfg.links[i].netdev, sizeof(cfg.links[i].netdev), "%s", opt.netdev[i].c_str());
        std::snprintf(cfg.links[i].local_ip, sizeof(cfg.links[i].local_ip), "%s", opt.local_ip[i].c_str());
        std::snprintf(cfg.links[i].peer_ip, sizeof(cfg.links[i].peer_ip), "%s", opt.peer_ip[i].c_str());
        cfg.links[i].port_num = 1;
        cfg.links[i].gid_index = static_cast<uint8_t>(opt.gid_index[i]);
        cfg.links[i].peer_id = opt.peer_id[i];
        cfg.links[i].fabric_prefix_len = 30;
    }

    hm_rdma_engine_t *engine = nullptr;
    hm_transport_status_t st = hm_rdma_engine_create(&cfg, &engine);
    if (st != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "engine create failed: %d\n", static_cast<int>(st));
        return 1;
    }
    hm_rdma_local_info_t local;
    st = hm_rdma_engine_local_info(engine, &local);
    if (st != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "local info failed: %d\n", static_cast<int>(st));
        hm_rdma_engine_destroy(engine);
        return 1;
    }
    hm_rdma_local_info_t peers[2];
    st = hm_rdma_engine_bootstrap(&cfg, &local, peers, 5000);
    if (st != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "authenticated bootstrap failed: %d\n", static_cast<int>(st));
        hm_rdma_engine_destroy(engine);
        return 1;
    }
    st = hm_rdma_engine_connect(engine, peers, 2);
    if (st != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "engine connect failed: %d\n", static_cast<int>(st));
        hm_rdma_engine_destroy(engine);
        return 1;
    }

    std::vector<uint64_t> total_ns;
    std::vector<uint64_t> acquire_ns;
    std::vector<uint64_t> fill_ns;
    std::vector<uint64_t> allreduce_ns;
    total_ns.reserve(opt.iters);
    acquire_ns.reserve(opt.iters);
    fill_ns.reserve(opt.iters);
    allreduce_ns.reserve(opt.iters);
    bool ok = true;
    uint32_t total_iters = opt.warmup + opt.iters;
    for (uint32_t iter = 0; iter < total_iters; ++iter) {
        hm_rdma_collective_t coll;
        std::memset(&coll, 0, sizeof(coll));
        struct timespec t0, t1, t2, t3;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (automatic) {
            st = hm_rdma_engine_acquire(engine, opt.payload_bytes, &coll);
        } else if (opt.chunks > 0) {
            st = hm_rdma_engine_acquire_chunked(
                engine, opt.payload_bytes, opt.mode->id, opt.chunks, &coll);
        } else {
            st = hm_rdma_engine_acquire_ex(
                engine, opt.payload_bytes, opt.mode->id, opt.rows, opt.cols,
                opt.tail_cols, &coll);
        }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        if (st == HM_TRANSPORT_OK &&
            (coll.mode != opt.mode->id || coll.protocol != opt.mode->two_round ||
             coll.input_dtype != opt.mode->input || coll.input_bytes != input_bytes)) {
            std::fprintf(stderr, "unexpected collective mode or input layout\n");
            ok = false;
            break;
        }
        if (st == HM_TRANSPORT_OK) {
            fill_tx(opt, coll, iter);
        }
        clock_gettime(CLOCK_MONOTONIC, &t2);
        if (st == HM_TRANSPORT_OK) {
            st = hm_rdma_engine_allreduce(engine, &coll);
        }
        clock_gettime(CLOCK_MONOTONIC, &t3);
        if (st != HM_TRANSPORT_OK) {
            std::fprintf(stderr, "collective failed at iter %u: %d\n", iter, static_cast<int>(st));
            ok = false;
            break;
        }
        if (opt.verify && !verify_result(opt, coll, iter)) {
            ok = false;
            break;
        }
        if (iter >= opt.warmup) {
            total_ns.push_back(elapsed_ns(t0, t3));
            acquire_ns.push_back(elapsed_ns(t0, t1));
            fill_ns.push_back(elapsed_ns(t1, t2));
            allreduce_ns.push_back(elapsed_ns(t2, t3));
        }
    }
    hm_transport_status_t health = hm_rdma_engine_health(engine);
    if (health != HM_TRANSPORT_OK) {
        std::fprintf(stderr, "engine unhealthy: %d\n", static_cast<int>(health));
        ok = false;
    }
    hm_rdma_engine_destroy(engine);
    if (!ok || total_ns.empty()) {
        return 1;
    }
    std::sort(total_ns.begin(), total_ns.end());
    std::sort(acquire_ns.begin(), acquire_ns.end());
    std::sort(fill_ns.begin(), fill_ns.end());
    std::sort(allreduce_ns.begin(), allreduce_ns.end());
    size_t n = total_ns.size();
    uint64_t p50 = percentile(total_ns, 50, 100);
    uint64_t p99 = percentile(total_ns, 99, 100);
    uint64_t min_ns = total_ns.front();
    double gbps = egress_bytes * 8.0 / static_cast<double>(p50);
    std::printf(
        "{\"node_id\":%u,\"payload_bytes\":%u,\"mode\":\"%s\",\"protocol\":\"%s\","
        "\"qps\":%u,\"chunks\":%u,\"rows\":%u,\"cols\":%u,\"iters\":%zu,"
        "\"min_us\":%.3f,\"p50_us\":%.3f,\"p99_us\":%.3f,"
        "\"acquire_p50_us\":%.3f,\"fill_p50_us\":%.3f,\"allreduce_p50_us\":%.3f,"
        "\"egress_bytes\":%llu,\"egress_gbps\":%.3f,\"verify\":%s}\n",
        opt.node_id,
        opt.payload_bytes,
        opt.mode->name,
        opt.mode->two_round ? "two-round" : "one-round",
        opt.qps,
        opt.chunks,
        opt.rows,
        opt.cols,
        n,
        static_cast<double>(min_ns) / 1000.0,
        static_cast<double>(p50) / 1000.0,
        static_cast<double>(p99) / 1000.0,
        static_cast<double>(percentile(acquire_ns, 50, 100)) / 1000.0,
        static_cast<double>(percentile(fill_ns, 50, 100)) / 1000.0,
        static_cast<double>(percentile(allreduce_ns, 50, 100)) / 1000.0,
        static_cast<unsigned long long>(egress_bytes), gbps,
        opt.verify ? "true" : "false");
    return 0;
}
