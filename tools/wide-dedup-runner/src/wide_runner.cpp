// HALO-46 standalone gfx1151 wide-dedup MoE parity and benchmark runner.
// Links the unmodified pinned HALO-28 dedup_wide.hip (f15c6ee9) plus the
// pinned guard-04/ops reference kernels; verifies pins fail-closed before any
// kernel launch; rejects non-gfx1151 devices with exit 2 before any launch;
// runs kernel-level bitwise parity across the required M set and both routing
// modes and formats; records the M=65 grouped divergence witness; and emits a
// strict machine-readable receipt with counterbalanced interleaved timings.

#include "wide_host.hpp"
#include "dedup_wide.h"

#include <hip/hip_runtime.h>
#include "halomesh_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace halo46 {

static constexpr uint8_t kPoisonByte = 0xa5;
static constexpr uint64_t kAdmissionFloorBytes = (3ull << 30) + (64ull << 20);
static constexpr uint64_t kAdmissionMarginBytes = 512ull << 20;
static constexpr uint32_t kM1CoopBlocks = 64;
static constexpr uint32_t kM1PollLimit = 10000000u;
static constexpr uint64_t kBootstrapSeed = 0x48414c4f32364253ull;


struct Options {
    bool dry_run = false;
    bool verify_only = false;
    bool skip_source_check = false;
    bool require_pinned_sources = false;
    bool verbose = false;
    uint32_t warmup = 5;
    uint32_t rounds = 12;
    uint32_t bootstrap = 10000;
    std::string geometry = "g-small";
    std::vector<uint32_t> m_values;
    std::string output_path = "halo46_receipt.json";
    std::string evidence_dir;
    std::string pinned_dir;
};

static void print_usage() {
    std::printf(
        "halo_wide_dedup_runner v1.0.0 (gfx1151, standalone HALO-46 wide-dedup parity + benchmark runner)\n"
        "Usage: halo_wide_dedup_runner [options]\n"
        "  --dry-run                 Validate args/pinned sources, write not_run receipt, no GPU (exit 2)\n"
        "  --verify-only             Run kernel-level parity/verification only (no timing)\n"
        "  --geometry NAME           g-small (k=1024 hidden=256 experts=16) or g-real (5120/768/384)\n"
        "  --m-list LIST             Comma list of M values (default 1,8,16,40,64,65,72,136,264,513,576)\n"
        "  --warmup N                Warmup iterations per path (default 5, >=5)\n"
        "  --rounds N                Counterbalanced interleaved rounds (default 12, >=10, multiple of 6)\n"
        "  --bootstrap N             Bootstrap resamples for 95%% CI (default 10000, >=100)\n"
        "  --output PATH             JSON receipt path (default halo46_receipt.json)\n"
        "  --evidence-dir PATH       Evidence sidecar directory (default <output>.evidence)\n"
        "  --pinned-dir PATH         Directory containing pinned/halo28 and pinned/kernels\n"
        "  --skip-source-check       Skip pinned source SHA-256 verification (debug only; recorded)\n"
        "  --require-pinned-sources  Accepted for CLI parity (pins are always required fail-closed)\n"
        "  --verbose                 Print progress to stderr\n"
        "  --help, --version\n");
}

static bool split_list(const std::string& s, std::vector<std::string>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i <= s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        std::string item = s.substr(i, j - i);
        if (!item.empty()) out.push_back(item);
        if (j == s.size()) break;
        i = j + 1;
    }
    if (out.empty()) {
        err = "empty comma list";
        return false;
    }
    return true;
}

static bool parse_u32(const std::string& s, uint32_t& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v > std::numeric_limits<uint32_t>::max()) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

static bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    auto need_value = [&](int& i, const std::string& arg, std::string& val) -> bool {
        auto eq = arg.find('=');
        if (eq != std::string::npos) {
            val = arg.substr(eq + 1);
            return true;
        }
        if (i + 1 >= argc) {
            err = "missing value for " + arg;
            return false;
        }
        val = argv[++i];
        return true;
    };
    bool have_m_list = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        std::string key = arg;
        auto eq = arg.find('=');
        if (eq != std::string::npos) key = arg.substr(0, eq);
        std::string val;
        if (key == "--help" || key == "-h") {
            o.dry_run = false;
            // handled by caller via special flag
            err = "__help__";
            return false;
        } else if (key == "--version") {
            err = "__version__";
            return false;
        } else if (key == "--dry-run") {
            o.dry_run = true;
        } else if (key == "--verify-only") {
            o.verify_only = true;
        } else if (key == "--skip-source-check") {
            o.skip_source_check = true;
        } else if (key == "--require-pinned-sources") {
            o.require_pinned_sources = true;
        } else if (key == "--verbose") {
            o.verbose = true;
        } else if (key == "--geometry") {
            if (!need_value(i, arg, val)) return false;
            o.geometry = val;
        } else if (key == "--m-list") {
            std::vector<std::string> parts;
            if (!need_value(i, arg, val) || !split_list(val, parts, err)) return false;
            o.m_values.clear();
            for (const auto& p : parts) {
                uint32_t m = 0;
                if (!parse_u32(p, m)) {
                    err = "invalid --m-list value '" + p + "'";
                    return false;
                }
                o.m_values.push_back(m);
            }
            have_m_list = true;
        } else if (key == "--warmup") {
            if (!need_value(i, arg, val) || !parse_u32(val, o.warmup)) {
                err = "invalid --warmup";
                return false;
            }
        } else if (key == "--rounds") {
            if (!need_value(i, arg, val) || !parse_u32(val, o.rounds)) {
                err = "invalid --rounds";
                return false;
            }
        } else if (key == "--bootstrap") {
            if (!need_value(i, arg, val) || !parse_u32(val, o.bootstrap)) {
                err = "invalid --bootstrap";
                return false;
            }
        } else if (key == "--output") {
            if (!need_value(i, arg, val)) return false;
            o.output_path = val;
        } else if (key == "--evidence-dir") {
            if (!need_value(i, arg, val)) return false;
            o.evidence_dir = val;
        } else if (key == "--pinned-dir") {
            if (!need_value(i, arg, val)) return false;
            o.pinned_dir = val;
        } else {
            err = "unknown argument: " + arg;
            return false;
        }
    }
    if (!have_m_list) o.m_values = required_m_values();
    if (o.warmup < 5) {
        err = "--warmup must be >= 5";
        return false;
    }
    if (o.rounds < 10) {
        err = "--rounds must be >= 10 (>=10 counterbalanced interleaved rounds)";
        return false;
    }
    if (o.rounds % 6 != 0) {
        err = "--rounds must be a multiple of 6 for exact counterbalance";
        return false;
    }
    if (o.bootstrap < 100) {
        err = "--bootstrap must be >= 100";
        return false;
    }
    if (o.evidence_dir.empty()) o.evidence_dir = o.output_path + ".evidence";
    if (o.m_values.empty()) {
        err = "--m-list must not be empty";
        return false;
    }
    std::sort(o.m_values.begin(), o.m_values.end());
    o.m_values.erase(std::unique(o.m_values.begin(), o.m_values.end()), o.m_values.end());
    for (uint32_t m : o.m_values) {
        if (m < 1 || m > kMaxWideRows) {
            err = "M out of supported range 1..576: " + std::to_string(m);
            return false;
        }
    }
    if (make_geometry(o.geometry).k == 0) {
        err = "unknown geometry '" + o.geometry + "' (expected g-small or g-real)";
        return false;
    }
    return true;
}

static std::string hip_err_str(hipError_t e) {
    std::string s = hipGetErrorString(e);
    s += "(" + std::to_string(int(e)) + ")";
    return s;
}

static std::string hm_status_name(int s) {
    switch (s) {
    case HM_OK: return "HM_OK";
    case HM_INVALID_ARGUMENT: return "HM_INVALID_ARGUMENT";
    case HM_HIP_ERROR: return "HM_HIP_ERROR";
    case HM_NONFINITE: return "HM_NONFINITE";
    case HM_TIMEOUT: return "HM_TIMEOUT";
    default: return "HM_UNKNOWN(" + std::to_string(s) + ")";
    }
}

static bool write_text_file(const std::string& path, const std::string& text, std::string& err) {
    std::error_code ec;
    std::filesystem::path p(path);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
        err = "cannot create directory for " + path + ": " + ec.message();
        return false;
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot open " + path + " for writing";
        return false;
    }
    f.write(text.data(), std::streamsize(text.size()));
    if (!f) {
        err = "write failed for " + path;
        return false;
    }
    return true;
}

static std::string exe_path() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    return std::string(buf);
}

static JsonValue stats_json(const Stats& s) {
    JsonValue j = JsonValue::make_object();
    j.set("n", JsonValue::make_uint(s.n));
    j.set("median", JsonValue::make_number(s.median));
    j.set("min", JsonValue::make_number(s.min));
    j.set("max", JsonValue::make_number(s.max));
    j.set("mean", JsonValue::make_number(s.mean));
    j.set("stdev", JsonValue::make_number(s.stdev));
    j.set("mad", JsonValue::make_number(s.mad));
    JsonValue ci = JsonValue::make_array();
    ci.push(JsonValue::make_number(s.ci95_lo));
    ci.push(JsonValue::make_number(s.ci95_hi));
    j.set("ci95", std::move(ci));
    return j;
}

static JsonValue first_mismatch_json(const BitCompare& c, const std::string& buffer) {
    if (c.mismatch_total == 0) return JsonValue::make_null();
    JsonValue f = JsonValue::make_object();
    f.set("buffer", JsonValue::make_string(buffer));
    f.set("index", JsonValue::make_int(c.first_index));
    if (c.first_row != UINT32_MAX) f.set("row", JsonValue::make_uint(c.first_row));
    if (c.first_col != UINT32_MAX) f.set("col", JsonValue::make_uint(c.first_col));
    f.set("xor", JsonValue::make_string(hex32(c.first_xor)));
    f.set("bit", JsonValue::make_int(c.first_bit));
    f.set("detail", JsonValue::make_string(c.first_detail));
    return f;
}

static JsonValue run_outcome_json(const struct RunOutcome& r);

struct RunOutcome {
    int api_status = 0;
    uint32_t device_error = 0;
    int hip_error = 0;
    std::string error;
    bool ok = false;
};

static JsonValue run_outcome_json(const RunOutcome& r) {
    JsonValue j = JsonValue::make_object();
    j.set("status", JsonValue::make_string(r.ok ? "ok" : "error"));
    j.set("api_status", JsonValue::make_int(r.api_status));
    j.set("hip_error", JsonValue::make_int(r.hip_error));
    j.set("device_error", JsonValue::make_uint(r.device_error));
    j.set("error", JsonValue::make_string(r.error));
    return j;
}

// ---------------------------------------------------------------------------
// Device context / weight upload
// ---------------------------------------------------------------------------
struct Device {
    hipDeviceProp_t prop{};
    int runtime_ver = 0;
    int driver_ver = 0;
    hm_context ctx{nullptr, nullptr};
    uint32_t* d_err = nullptr;
    bool have_weights = false;
    bool with_u2 = false;
    Geometry g;
    // Weight device buffers.
    uint8_t* d_data = nullptr;
    uint8_t* d_scales = nullptr;
    uint8_t* d_u2_codes = nullptr;
    uint32_t* d_u2_pages = nullptr;
    uint8_t* d_u2_exceptions = nullptr;
    uint8_t* d_u2_values = nullptr;
    hm_expert* d_expert = nullptr;
    hm_expert_u2* d_expert_u2 = nullptr;
    std::vector<hm_expert> host_expert;
    std::vector<hm_expert_u2> host_expert_u2;
    size_t data_bytes = 0, scales_bytes = 0, codes_bytes = 0, pages_bytes = 0;
    size_t exc_bytes = 0, values_bytes = 0;
};

static bool hip_ok(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string(what) + ": " + hip_err_str(e);
    return false;
}

static RunOutcome finish_run(Device& dev, hm_status_t st) {
    RunOutcome r;
    r.api_status = int(st);
    hipError_t he = hipStreamSynchronize(0);
    r.hip_error = int(he);
    if (he != hipSuccess) r.error = std::string("hipStreamSynchronize: ") + hipGetErrorString(he);
    uint32_t de = 0;
    hipError_t ce = hipMemcpy(&de, dev.d_err, 4, hipMemcpyDeviceToHost);
    if (ce != hipSuccess) {
        r.error += " d_err_copy: " + std::string(hipGetErrorString(ce));
        if (r.hip_error == 0) r.hip_error = int(ce);
    }
    r.device_error = de;
    r.ok = (st == HM_OK && he == hipSuccess && ce == hipSuccess && de == 0);
    if (!r.ok && r.error.empty())
        r.error = std::string("api=") + hm_status_name(int(st)) +
                  " device_error=" + std::to_string(de);
    return r;
}

static bool upload_weights(Device& dev, const Geometry& g, const HostWeights& w, std::string& err) {
    dev.g = g;
    dev.with_u2 = w.with_u2;
    const uint32_t E = g.experts + 1;
    // Compute offsets.
    auto align_up = [](size_t v, size_t a) { return (v + a - 1) / a * a; };
    std::vector<size_t> off_data(E * 3), off_scales(E * 3);
    size_t pos = 0;
    for (uint32_t mat = 0; mat < 3; ++mat)
        for (uint32_t e = 0; e < E; ++e) {
            pos = align_up(pos, 16);
            off_data[e * 3 + mat] = pos;
            pos += w.data[mat][e].size();
        }
    dev.data_bytes = pos;
    pos = 0;
    for (uint32_t mat = 0; mat < 3; ++mat)
        for (uint32_t e = 0; e < E; ++e) {
            pos = align_up(pos, 4);
            off_scales[e * 3 + mat] = pos;
            pos += w.scales[mat][e].size();
        }
    dev.scales_bytes = pos;
    std::vector<size_t> off_codes(g.experts * 3), off_pages(g.experts * 3), off_exc(g.experts * 3),
        off_vals(g.experts * 3);
    if (w.with_u2) {
        pos = 0;
        for (uint32_t mat = 0; mat < 3; ++mat)
            for (uint32_t e = 0; e < g.experts; ++e) {
                pos = align_up(pos, 4);
                off_codes[e * 3 + mat] = pos;
                pos += w.u2_codes[mat][e].size() * 4;
            }
        dev.codes_bytes = pos;
        pos = 0;
        for (uint32_t mat = 0; mat < 3; ++mat)
            for (uint32_t e = 0; e < g.experts; ++e) {
                pos = align_up(pos, 4);
                off_pages[e * 3 + mat] = pos;
                pos += w.u2_pages[mat][e].size() * 4;
            }
        dev.pages_bytes = pos;
        pos = 0;
        for (uint32_t mat = 0; mat < 3; ++mat)
            for (uint32_t e = 0; e < g.experts; ++e) {
                pos = align_up(pos, 4);
                off_exc[e * 3 + mat] = pos;
                pos += w.u2_exceptions[mat][e].size() * sizeof(U2Exception);
            }
        dev.exc_bytes = pos;
        pos = 0;
        for (uint32_t mat = 0; mat < 3; ++mat)
            for (uint32_t e = 0; e < g.experts; ++e) {
                off_vals[e * 3 + mat] = pos;
                pos += w.u2_values[mat][e].size();
            }
        dev.values_bytes = pos;
    }
    if (!hip_ok(hipMalloc(&dev.d_data, std::max<size_t>(dev.data_bytes, 16)), "hipMalloc data", err))
        return false;
    if (!hip_ok(hipMalloc(&dev.d_scales, std::max<size_t>(dev.scales_bytes, 16)), "hipMalloc scales", err))
        return false;
    if (w.with_u2) {
        if (!hip_ok(hipMalloc(&dev.d_u2_codes, std::max<size_t>(dev.codes_bytes, 16)), "hipMalloc codes", err))
            return false;
        if (!hip_ok(hipMalloc(&dev.d_u2_pages, std::max<size_t>(dev.pages_bytes, 16)), "hipMalloc pages", err))
            return false;
        if (!hip_ok(hipMalloc(&dev.d_u2_exceptions, std::max<size_t>(dev.exc_bytes, 16)), "hipMalloc exc", err))
            return false;
        if (!hip_ok(hipMalloc(&dev.d_u2_values, std::max<size_t>(dev.values_bytes, 16)), "hipMalloc vals", err))
            return false;
    }
    // Upload weights in per-(mat,expert) chunks into the contiguous buffers.
    for (uint32_t mat = 0; mat < 3; ++mat) {
        for (uint32_t e = 0; e < E; ++e) {
            if (!w.data[mat][e].empty() &&
                !hip_ok(hipMemcpy(dev.d_data + off_data[e * 3 + mat], w.data[mat][e].data(),
                                  w.data[mat][e].size(), hipMemcpyHostToDevice),
                        "upload data", err))
                return false;
            if (!w.scales[mat][e].empty() &&
                !hip_ok(hipMemcpy(dev.d_scales + off_scales[e * 3 + mat], w.scales[mat][e].data(),
                                  w.scales[mat][e].size(), hipMemcpyHostToDevice),
                        "upload scales", err))
                return false;
        }
    }
    if (w.with_u2) {
        for (uint32_t mat = 0; mat < 3; ++mat) {
            for (uint32_t e = 0; e < g.experts; ++e) {
                if (!w.u2_codes[mat][e].empty() &&
                    !hip_ok(hipMemcpy(dev.d_u2_codes + off_codes[e * 3 + mat],
                                      w.u2_codes[mat][e].data(),
                                      w.u2_codes[mat][e].size() * 4, hipMemcpyHostToDevice),
                            "upload u2 codes", err))
                    return false;
                if (!w.u2_pages[mat][e].empty() &&
                    !hip_ok(hipMemcpy(dev.d_u2_pages + off_pages[e * 3 + mat] / 4,
                                      w.u2_pages[mat][e].data(),
                                      w.u2_pages[mat][e].size() * 4, hipMemcpyHostToDevice),
                            "upload u2 pages", err))
                    return false;
                if (!w.u2_exceptions[mat][e].empty() &&
                    !hip_ok(hipMemcpy(dev.d_u2_exceptions + off_exc[e * 3 + mat],
                                      w.u2_exceptions[mat][e].data(),
                                      w.u2_exceptions[mat][e].size() * sizeof(U2Exception),
                                      hipMemcpyHostToDevice),
                            "upload u2 exc", err))
                    return false;
                if (!w.u2_values[mat][e].empty() &&
                    !hip_ok(hipMemcpy(dev.d_u2_values + off_vals[e * 3 + mat],
                                      w.u2_values[mat][e].data(),
                                      w.u2_values[mat][e].size(), hipMemcpyHostToDevice),
                            "upload u2 vals", err))
                    return false;
            }
        }
    }
    dev.host_expert.assign(E, hm_expert{});
    for (uint32_t e = 0; e < E; ++e) {
        hm_weights mats[3];
        for (uint32_t mat = 0; mat < 3; ++mat) {
            mats[mat].data = dev.d_data + off_data[e * 3 + mat];
            mats[mat].scales = dev.d_scales + off_scales[e * 3 + mat];
        }
        dev.host_expert[e].w1 = mats[0];
        dev.host_expert[e].w3 = mats[1];
        dev.host_expert[e].w2 = mats[2];
    }
    if (!hip_ok(hipMalloc(&dev.d_expert, sizeof(hm_expert) * E), "hipMalloc expert", err)) return false;
    if (!hip_ok(hipMemcpy(dev.d_expert, dev.host_expert.data(), sizeof(hm_expert) * E,
                          hipMemcpyHostToDevice),
                "upload expert", err))
        return false;
    if (w.with_u2) {
        dev.host_expert_u2.assign(g.experts, hm_expert_u2{});
        for (uint32_t e = 0; e < g.experts; ++e) {
            hm_weights_u2 mats[3];
            for (uint32_t mat = 0; mat < 3; ++mat) {
                mats[mat].data = dev.d_data + off_data[e * 3 + mat];
                hm_scales2 s{};
                s.codes = reinterpret_cast<const uint32_t*>(dev.d_u2_codes + off_codes[e * 3 + mat]);
                s.lut = w.u2_lut[mat];
                s.pages = dev.d_u2_pages + off_pages[e * 3 + mat] / 4;
                s.exceptions = reinterpret_cast<const hm_exceptions*>(dev.d_u2_exceptions +
                                                                      off_exc[e * 3 + mat]);
                s.values = dev.d_u2_values + off_vals[e * 3 + mat];
                mats[mat].scales = s;
            }
            dev.host_expert_u2[e].w1 = mats[0];
            dev.host_expert_u2[e].w3 = mats[1];
            dev.host_expert_u2[e].w2 = mats[2];
        }
        if (!hip_ok(hipMalloc(&dev.d_expert_u2, sizeof(hm_expert_u2) * g.experts),
                    "hipMalloc expert_u2", err))
            return false;
        if (!hip_ok(hipMemcpy(dev.d_expert_u2, dev.host_expert_u2.data(),
                              sizeof(hm_expert_u2) * g.experts, hipMemcpyHostToDevice),
                    "upload expert_u2", err))
            return false;
    }
    dev.have_weights = true;
    return true;
}

// ---------------------------------------------------------------------------
// Per-M case buffers
// ---------------------------------------------------------------------------
struct Case {
    uint32_t m = 0;
    Geometry g;
    RouterFixture router;
    std::vector<uint16_t> host_x;
    std::vector<uint32_t> host_ids;
    std::vector<float> host_routes;
    Csr host_csr;
    // device buffers
    hm_bf16* d_x = nullptr;
    uint32_t* d_ids = nullptr;
    float* d_routes = nullptr;
    float* d_logits = nullptr;
    float* d_bias = nullptr;
    uint32_t* d_router_ids = nullptr;
    float* d_router_routes = nullptr;
    uint32_t* d_csr_ids = nullptr;
    float* d_csr_routes = nullptr;
    uint32_t* d_counts = nullptr;
    uint32_t* d_offsets = nullptr;
    uint32_t* d_jobs = nullptr;
    uint8_t* d_wide_scratch = nullptr;
    size_t wide_scratch_alloc = 0;
    uint8_t* d_dedup_scratch = nullptr;
    size_t dedup_scratch_alloc = 0;
    uint8_t* d_grouped_scratch = nullptr;
    size_t grouped_scratch_alloc = 0;
    uint8_t* d_m1_groups = nullptr;
    size_t m1_groups_row_bytes = 0;
    float* d_y_wide = nullptr;
    float* d_y_m1 = nullptr;
    float* d_y_dedup = nullptr;
    float* d_y_grouped = nullptr;
    bool u2_allocated = false;
    bool have_grouped = false;
    bool have_dedup = false;
};

static void free_case(Case& c) {
    auto freep = [](auto*& p) {
        if (p) {
            (void)hipFree(p);
            p = nullptr;
        }
    };
    freep(c.d_x);
    freep(c.d_ids);
    freep(c.d_routes);
    freep(c.d_logits);
    freep(c.d_bias);
    freep(c.d_router_ids);
    freep(c.d_router_routes);
    freep(c.d_csr_ids);
    freep(c.d_csr_routes);
    freep(c.d_counts);
    freep(c.d_offsets);
    freep(c.d_jobs);
    freep(c.d_wide_scratch);
    freep(c.d_dedup_scratch);
    freep(c.d_grouped_scratch);
    freep(c.d_m1_groups);
    freep(c.d_y_wide);
    freep(c.d_y_m1);
    freep(c.d_y_dedup);
    freep(c.d_y_grouped);
    c = Case{};
}

static bool alloc_case(Device& dev, const Geometry& g, const HostWeights& w, uint32_t m,
                       const std::string& routing, bool with_dedup, bool with_grouped,
                       Case& c, std::string& err) {
    (void)dev;
    c = Case{};
    c.m = m;
    c.g = g;
    c.router = make_router_fixture(g, m, routing);
    if (!c.router.ok) {
        err = "router fixture generation failed";
        return false;
    }
    c.host_x = make_input_rows(g, m);
    c.host_ids = c.router.ids;
    c.host_routes = c.router.routes;
    c.host_csr = make_csr(g, m, c.host_ids);
    size_t x_bytes = size_t(m) * g.k * sizeof(uint16_t);
    size_t ids_bytes = size_t(m) * kTopK * sizeof(uint32_t);
    size_t routes_bytes = size_t(m) * kTopK * sizeof(float);
    size_t y_bytes = size_t(m) * g.k * sizeof(float);
    if (!hip_ok(hipMalloc(&c.d_x, x_bytes), "hipMalloc x", err)) return false;
    if (!hip_ok(hipMemcpy(c.d_x, c.host_x.data(), x_bytes, hipMemcpyHostToDevice), "upload x", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_ids, ids_bytes), "hipMalloc ids", err)) return false;
    if (!hip_ok(hipMemcpy(c.d_ids, c.host_ids.data(), ids_bytes, hipMemcpyHostToDevice),
                "upload ids", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_routes, routes_bytes), "hipMalloc routes", err)) return false;
    if (!hip_ok(hipMemcpy(c.d_routes, c.host_routes.data(), routes_bytes, hipMemcpyHostToDevice),
                "upload routes", err))
        return false;
    size_t logits_bytes = size_t(m) * g.experts * sizeof(float);
    size_t bias_bytes = size_t(g.experts) * sizeof(float);
    if (!hip_ok(hipMalloc(&c.d_logits, logits_bytes), "hipMalloc logits", err)) return false;
    if (!hip_ok(hipMemcpy(c.d_logits, c.router.logits.data(), logits_bytes, hipMemcpyHostToDevice),
                "upload logits", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_bias, bias_bytes), "hipMalloc bias", err)) return false;
    if (!hip_ok(hipMemcpy(c.d_bias, c.router.bias.data(), bias_bytes, hipMemcpyHostToDevice),
                "upload bias", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_router_ids, ids_bytes), "hipMalloc router ids", err)) return false;
    if (!hip_ok(hipMalloc(&c.d_router_routes, routes_bytes), "hipMalloc router routes", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_csr_ids, ids_bytes), "hipMalloc csr ids", err)) return false;
    if (!hip_ok(hipMalloc(&c.d_csr_routes, routes_bytes), "hipMalloc csr routes", err)) return false;
    if (!hip_ok(hipMalloc(&c.d_counts, size_t(g.experts) * 4), "hipMalloc counts", err)) return false;
    if (!hip_ok(hipMalloc(&c.d_offsets, size_t(g.experts + 1) * 4), "hipMalloc offsets", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_jobs, ids_bytes), "hipMalloc jobs", err)) return false;
    uint64_t ws = wide_scratch_formula(m, g.k, g.hidden, g.experts, g.topk);
    c.wide_scratch_alloc = size_t(std::max<uint64_t>(ws, 256));
    if (!hip_ok(hipMalloc(&c.d_wide_scratch, c.wide_scratch_alloc), "hipMalloc wide scratch", err))
        return false;
    if (!hip_ok(hipMalloc(&c.d_y_wide, y_bytes), "hipMalloc y_wide", err)) return false;
    if (!hip_ok(hipMalloc(&c.d_y_m1, y_bytes), "hipMalloc y_m1", err)) return false;
    uint64_t per_row_groups = uint64_t(g.kblocks() + 7 * g.hblocks()) * kGroupBytes + 7 * 4;
    c.m1_groups_row_bytes = size_t((per_row_groups + 255) & ~uint64_t(255));
    if (!hip_ok(hipMalloc(&c.d_m1_groups, c.m1_groups_row_bytes * m), "hipMalloc m1 groups", err))
        return false;
    if (with_dedup) {
        uint32_t cm = std::min<uint32_t>(m, kMaxDecodeDedupRows);
        uint64_t sched = cm <= 16 ? 9296 : 135440;
        uint64_t jobs = uint64_t(cm) * (g.topk + 1);
        uint64_t ds = sched + jobs * g.k * 2 +
                      ((jobs * g.hidden + uint64_t(cm) * g.k) / 32) * kGroupBytes;
        c.dedup_scratch_alloc = size_t((ds + 255) & ~uint64_t(255));
        if (!hip_ok(hipMalloc(&c.d_dedup_scratch, c.dedup_scratch_alloc), "hipMalloc dedup scratch",
                    err))
            return false;
        if (!hip_ok(hipMalloc(&c.d_y_dedup, y_bytes), "hipMalloc y_dedup", err)) return false;
        c.have_dedup = true;
    }
    if (with_grouped) {
        uint64_t gs = grouped_scratch_formula(m, g.k, g.hidden, g.experts);
        c.grouped_scratch_alloc = size_t((gs + 255) & ~uint64_t(255));
        if (!hip_ok(hipMalloc(&c.d_grouped_scratch, c.grouped_scratch_alloc),
                    "hipMalloc grouped scratch", err))
            return false;
        if (!hip_ok(hipMalloc(&c.d_y_grouped, y_bytes), "hipMalloc y_grouped", err)) return false;
        c.have_grouped = true;
    }
    (void)w;
    return true;
}

// ---------------------------------------------------------------------------
// Device operations
// ---------------------------------------------------------------------------
static RunOutcome run_device_router(Device& dev, Case& c) {
    (void)hipMemset(c.d_router_ids, 0xff, size_t(c.m) * kTopK * 4);
    (void)hipMemset(c.d_router_routes, 0, size_t(c.m) * kTopK * 4);
    (void)hipMemset(dev.d_err, 0, 4);
    hm_context ctx{nullptr, dev.d_err};
    hm_status_t st = hm_moe_route_topk6_fp32(ctx, c.d_logits, c.d_bias, c.d_router_ids,
                                             c.d_router_routes, nullptr, nullptr, nullptr, c.m,
                                             c.g.experts);
    return finish_run(dev, st);
}

static RunOutcome run_device_router_csr(Device& dev, Case& c) {
    (void)hipMemset(c.d_csr_ids, 0xff, size_t(c.m) * kTopK * 4);
    (void)hipMemset(c.d_csr_routes, 0, size_t(c.m) * kTopK * 4);
    (void)hipMemset(c.d_counts, 0, size_t(c.g.experts) * 4);
    (void)hipMemset(c.d_offsets, 0, size_t(c.g.experts + 1) * 4);
    (void)hipMemset(c.d_jobs, 0xff, size_t(c.m) * kTopK * 4);
    (void)hipMemset(dev.d_err, 0, 4);
    hm_context ctx{nullptr, dev.d_err};
    hm_status_t st = hm_moe_route_topk6_fp32(ctx, c.d_logits, c.d_bias, c.d_csr_ids,
                                             c.d_csr_routes, c.d_counts, c.d_offsets, c.d_jobs, c.m,
                                             c.g.experts);
    return finish_run(dev, st);
}

static hm_status_t enqueue_wide(Device& dev, Case& c, bool u2, uint8_t* scratch,
                                size_t scratch_bytes, float* y) {
    hm_context ctx{nullptr, dev.d_err};
    hm_moe_dedup p{};
    p.x = c.d_x;
    p.expert = dev.d_expert;
    p.shared_w1_bf16 = nullptr;
    p.shared_w3_bf16 = nullptr;
    p.shared_w2_bf16 = nullptr;
    p.ids = c.d_ids;
    p.routes = c.d_routes;
    p.scratch = scratch;
    p.scratch_bytes = scratch_bytes;
    p.y = y;
    p.m = c.m;
    p.k = c.g.k;
    p.hidden = c.g.hidden;
    p.experts = c.g.experts;
    p.topk = c.g.topk;
    if (!u2) return hm_moe_decode_dedup_wide(ctx, p);
    hm_moe_dedup_u2 pu{p, dev.d_expert_u2};
    return hm_moe_decode_dedup_wide_u2(ctx, pu);
}

static RunOutcome run_wide(Device& dev, Case& c, bool u2, uint8_t* scratch, size_t scratch_bytes,
                           float* y) {
    (void)hipMemset(y, kPoisonByte, size_t(c.m) * c.g.k * 4);
    (void)hipMemset(dev.d_err, 0, 4);
    hm_status_t st = enqueue_wide(dev, c, u2, scratch, scratch_bytes, y);
    return finish_run(dev, st);
}

static hm_status_t enqueue_m1_serial(Device& dev, Case& c, bool u2, float* y, uint8_t* groups) {
    hm_context ctx{nullptr, dev.d_err};
    hm_status_t last = HM_OK;
    for (uint32_t r = 0; r < c.m; ++r) {
        hm_moe p{};
        p.x = c.d_x + size_t(r) * c.g.k;
        p.expert = dev.d_expert;
        p.ids = c.d_ids + size_t(r) * kTopK;
        p.routes = c.d_routes + size_t(r) * kTopK;
        p.groups = groups + size_t(r) * c.m1_groups_row_bytes;
        p.y = y + size_t(r) * c.g.k;
        p.m = 1;
        p.k = c.g.k;
        p.hidden = c.g.hidden;
        p.experts = c.g.experts;
        p.poll_limit = kM1PollLimit;
        hm_status_t st;
        if (!u2) st = hm_moe_persistent_fast(ctx, p, kM1CoopBlocks);
        else {
            hm_moe_u2 pu{p, dev.d_expert_u2};
            st = hm_moe_persistent_fast_u2(ctx, pu, kM1CoopBlocks);
        }
        if (st != HM_OK) {
            last = st;
            break;
        }
    }
    return last;
}

static RunOutcome run_m1_serial(Device& dev, Case& c, bool u2, float* y, uint8_t* groups) {
    (void)hipMemset(y, kPoisonByte, size_t(c.m) * c.g.k * 4);
    (void)hipMemset(dev.d_err, 0, 4);
    hm_status_t st = enqueue_m1_serial(dev, c, u2, y, groups);
    RunOutcome r = finish_run(dev, st);
    r.api_status = int(st);
    return r;
}

struct DedupRun {
    bool ok = false;
    int chunks = 0;
    RunOutcome first_bad;
    std::string error;
    std::vector<uint8_t> partial; // 7m * k * 2
    std::vector<uint8_t> mid;     // 7m * hblocks * 68
    std::vector<uint8_t> input;   // m * kblocks * 68
    std::vector<float> y;         // m * k
};

static DedupRun run_dedup_chunks(Device& dev, Case& c, bool u2) {
    DedupRun out;
    uint32_t m = c.m, k = c.g.k, hb = c.g.hblocks(), kb = c.g.kblocks();
    out.partial.assign(size_t(7 * m) * k * 2, 0);
    out.mid.assign(size_t(7 * m) * hb * kGroupBytes, 0);
    out.input.assign(size_t(m) * kb * kGroupBytes, 0);
    out.y.assign(size_t(m) * k, 0.f);
    out.ok = true;
    uint32_t start = 0;
    while (start < m) {
        uint32_t cnt = std::min<uint32_t>(kMaxDecodeDedupRows, m - start);
        (void)hipMemset(c.d_y_dedup + size_t(start) * k, kPoisonByte, size_t(cnt) * k * 4);
        (void)hipMemset(dev.d_err, 0, 4);
        hm_context ctx{nullptr, dev.d_err};
        hm_moe_dedup md{};
        md.x = c.d_x + size_t(start) * k;
        md.expert = dev.d_expert;
        md.ids = c.d_ids + size_t(start) * kTopK;
        md.routes = c.d_routes + size_t(start) * kTopK;
        md.scratch = c.d_dedup_scratch;
        md.scratch_bytes = c.dedup_scratch_alloc;
        md.y = c.d_y_dedup + size_t(start) * k;
        md.m = cnt;
        md.k = k;
        md.hidden = c.g.hidden;
        md.experts = c.g.experts;
        md.topk = c.g.topk;
        hm_status_t st;
        if (!u2) {
            st = hm_moe_decode_dedup(ctx, md);
        } else {
            hm_moe_dedup_u2 mu{md, dev.d_expert_u2};
            st = hm_moe_decode_dedup_u2(ctx, mu);
        }
        RunOutcome ro = finish_run(dev, st);
        out.chunks++;
        if (!ro.ok) {
            out.ok = false;
            out.first_bad = ro;
            out.error = ro.error;
            return out;
        }
        size_t sched = cnt <= 16 ? 9296 : 135440;
        size_t partial_bytes = size_t(7 * cnt) * k * 2;
        size_t mid_bytes = size_t(7 * cnt) * hb * kGroupBytes;
        size_t input_bytes = size_t(cnt) * kb * kGroupBytes;
        std::vector<uint8_t> scratch(sched + partial_bytes + mid_bytes + input_bytes);
        if (!hip_ok(hipMemcpy(scratch.data(), c.d_dedup_scratch, scratch.size(),
                              hipMemcpyDeviceToHost),
                    "copy dedup scratch", out.error)) {
            out.ok = false;
            return out;
        }
        // Copy chunk y out.
        std::vector<float> chunk_y(static_cast<size_t>(cnt) * k);
        if (!hip_ok(hipMemcpy(chunk_y.data(), c.d_y_dedup + size_t(start) * k,
                              chunk_y.size() * 4, hipMemcpyDeviceToHost),
                    "copy dedup y", out.error)) {
            out.ok = false;
            return out;
        }
        std::memcpy(out.y.data() + size_t(start) * k, chunk_y.data(), chunk_y.size() * 4);
        const uint8_t* sp = scratch.data() + sched;
        const uint8_t* sm = sp + partial_bytes;
        const uint8_t* si = sm + mid_bytes;
        // Shared rows: global row start + r <- chunk row r.
        for (uint32_t r = 0; r < cnt; ++r) {
            std::memcpy(out.partial.data() + size_t(start + r) * k * 2,
                        sp + size_t(r) * k * 2, size_t(k) * 2);
            std::memcpy(out.mid.data() + size_t(start + r) * hb * kGroupBytes,
                        sm + size_t(r) * hb * kGroupBytes, size_t(hb) * kGroupBytes);
            std::memcpy(out.input.data() + size_t(start + r) * kb * kGroupBytes,
                        si + size_t(r) * kb * kGroupBytes, size_t(kb) * kGroupBytes);
        }
        // Routed rows: global row m + (start+r)*6 + slot <- chunk row cnt + r*6 + slot.
        for (uint32_t r = 0; r < cnt; ++r) {
            for (uint32_t s = 0; s < kTopK; ++s) {
                size_t gflat = size_t(start + r) * kTopK + s;
                size_t cflat = size_t(r) * kTopK + s;
                std::memcpy(out.partial.data() + (size_t(m) + gflat) * k * 2,
                            sp + (size_t(cnt) + cflat) * k * 2, size_t(k) * 2);
                std::memcpy(out.mid.data() + (size_t(m) + gflat) * hb * kGroupBytes,
                            sm + (size_t(cnt) + cflat) * hb * kGroupBytes,
                            size_t(hb) * kGroupBytes);
            }
        }
        start += cnt;
    }
    return out;
}

static hm_status_t enqueue_grouped(Device& dev, Case& c, bool u2) {
    hm_context ctx{nullptr, dev.d_err};
    hm_moe_grouped gp{};
    gp.x = c.d_x;
    gp.expert = dev.d_expert;
    gp.offsets = c.d_offsets;
    gp.jobs = c.d_jobs;
    gp.routes = c.d_routes;
    gp.scratch = c.d_grouped_scratch;
    gp.scratch_bytes = c.grouped_scratch_alloc;
    gp.y = c.d_y_grouped;
    gp.m = c.m;
    gp.k = c.g.k;
    gp.hidden = c.g.hidden;
    gp.experts = c.g.experts;
    if (!u2) return hm_moe_grouped_prefill(ctx, gp);
    hm_moe_grouped_u2 gu{gp, dev.d_expert_u2};
    return hm_moe_grouped_prefill_u2(ctx, gu);
}

static RunOutcome run_grouped(Device& dev, Case& c, bool u2) {
    (void)hipMemset(c.d_y_grouped, kPoisonByte, size_t(c.m) * c.g.k * 4);
    (void)hipMemset(dev.d_err, 0, 4);
    hm_status_t st = enqueue_grouped(dev, c, u2);
    return finish_run(dev, st);
}

// ---------------------------------------------------------------------------
// Router verification
// ---------------------------------------------------------------------------
struct RouterCheck {
    bool ok = false;
    bool ids_match = false, routes_match = false;
    uint64_t mismatch_total = 0;
    std::string ids_sha256, routes_sha256, host_ids_sha256, host_routes_sha256;
    std::string device_jobs_sha256, host_jobs_sha256;
    bool csr_ok = false, csr_counts_match = false, csr_offsets_match = false;
    bool csr_job_sets_match = false, csr_jobs_order_matches = false;
    uint64_t csr_mismatch_total = 0;
    RunOutcome router_run, csr_run;
    std::optional<JsonValue> first_mismatch;
};

static RouterCheck verify_router(Device& dev, Case& c) {
    RouterCheck rc;
    rc.router_run = run_device_router(dev, c);
    uint32_t m = c.m, E = c.g.experts;
    std::vector<uint32_t> ids(size_t(m) * kTopK, 0);
    std::vector<float> routes(size_t(m) * kTopK, 0.f);
    if (!rc.router_run.ok) return rc;
    if (!hip_ok(hipMemcpy(ids.data(), c.d_router_ids, ids.size() * 4, hipMemcpyDeviceToHost),
                "copy router ids", rc.router_run.error))
        return rc;
    if (!hip_ok(hipMemcpy(routes.data(), c.d_router_routes, routes.size() * 4,
                          hipMemcpyDeviceToHost),
                "copy router routes", rc.router_run.error))
        return rc;
    rc.ids_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(ids.data()), ids.size() * 4);
    rc.routes_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(routes.data()), routes.size() * 4);
    rc.host_ids_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(c.host_ids.data()),
                                    c.host_ids.size() * 4);
    rc.host_routes_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(c.host_routes.data()),
                                       c.host_routes.size() * 4);
    rc.ids_match = true;
    rc.routes_match = true;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != c.host_ids[i]) {
            rc.ids_match = false;
            if (!rc.first_mismatch) {
                JsonValue f = JsonValue::make_object();
                f.set("field", JsonValue::make_string("ids"));
                f.set("row", JsonValue::make_uint(uint32_t(i / kTopK)));
                f.set("slot", JsonValue::make_uint(uint32_t(i % kTopK)));
                f.set("expected", JsonValue::make_string(hex32(c.host_ids[i])));
                f.set("actual", JsonValue::make_string(hex32(ids[i])));
                rc.first_mismatch = std::move(f);
            }
            rc.mismatch_total++;
        }
        uint32_t ua, ub;
        std::memcpy(&ua, &routes[i], 4);
        std::memcpy(&ub, &c.host_routes[i], 4);
        if (ua != ub) {
            rc.routes_match = false;
            if (!rc.first_mismatch) {
                JsonValue f = JsonValue::make_object();
                f.set("field", JsonValue::make_string("routes"));
                f.set("row", JsonValue::make_uint(uint32_t(i / kTopK)));
                f.set("slot", JsonValue::make_uint(uint32_t(i % kTopK)));
                f.set("expected", JsonValue::make_string(hex32(ub)));
                f.set("actual", JsonValue::make_string(hex32(ua)));
                rc.first_mismatch = std::move(f);
            }
            rc.mismatch_total++;
        }
    }
    // CSR router check.
    rc.csr_run = run_device_router_csr(dev, c);
    if (!rc.csr_run.ok) return rc;
    std::vector<uint32_t> csr_ids(static_cast<size_t>(m) * kTopK), counts(E), offsets(E + 1), jobs(static_cast<size_t>(m) * kTopK);
    std::vector<float> csr_routes(static_cast<size_t>(m) * kTopK);
    if (!hip_ok(hipMemcpy(csr_ids.data(), c.d_csr_ids, csr_ids.size() * 4, hipMemcpyDeviceToHost),
                "copy csr ids", rc.csr_run.error))
        return rc;
    if (!hip_ok(hipMemcpy(csr_routes.data(), c.d_csr_routes, csr_routes.size() * 4,
                          hipMemcpyDeviceToHost),
                "copy csr routes", rc.csr_run.error))
        return rc;
    if (!hip_ok(hipMemcpy(counts.data(), c.d_counts, E * 4, hipMemcpyDeviceToHost), "copy counts",
                rc.csr_run.error))
        return rc;
    if (!hip_ok(hipMemcpy(offsets.data(), c.d_offsets, (E + 1) * 4, hipMemcpyDeviceToHost),
                "copy offsets", rc.csr_run.error))
        return rc;
    if (!hip_ok(hipMemcpy(jobs.data(), c.d_jobs, jobs.size() * 4, hipMemcpyDeviceToHost),
                "copy jobs", rc.csr_run.error))
        return rc;
    rc.device_jobs_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(jobs.data()), jobs.size() * 4);
    rc.host_jobs_sha256 = sha256_hex(reinterpret_cast<const uint8_t*>(c.host_csr.jobs.data()),
                                     c.host_csr.jobs.size() * 4);
    rc.csr_counts_match = (counts == c.host_csr.counts);
    rc.csr_offsets_match = (offsets == c.host_csr.offsets);
    rc.csr_jobs_order_matches = (jobs == c.host_csr.jobs);
    rc.csr_job_sets_match = true;
    if (!rc.csr_counts_match) rc.csr_mismatch_total++;
    if (!rc.csr_offsets_match) rc.csr_mismatch_total++;
    for (uint32_t e = 0; e < E; ++e) {
        uint32_t b = offsets[e], en = offsets[e + 1];
        if (b > en || en > jobs.size()) {
            rc.csr_job_sets_match = false;
            rc.csr_mismatch_total++;
            break;
        }
        std::vector<uint32_t> dj(jobs.begin() + b, jobs.begin() + en);
        std::vector<uint32_t> hj(c.host_csr.jobs.begin() + b, c.host_csr.jobs.begin() + en);
        std::sort(dj.begin(), dj.end());
        std::sort(hj.begin(), hj.end());
        if (dj != hj) {
            rc.csr_job_sets_match = false;
            rc.csr_mismatch_total++;
        }
    }
    bool csr_ids_ok = (csr_ids == c.host_ids);
    bool csr_routes_ok = true;
    for (size_t i = 0; i < csr_routes.size(); ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, &csr_routes[i], 4);
        std::memcpy(&ub, &c.host_routes[i], 4);
        if (ua != ub) csr_routes_ok = false;
    }
    if (!csr_ids_ok) rc.csr_mismatch_total++;
    if (!csr_routes_ok) rc.csr_mismatch_total++;
    rc.csr_ok = rc.csr_counts_match && rc.csr_offsets_match && rc.csr_job_sets_match &&
                csr_ids_ok && csr_routes_ok;
    rc.ok = rc.router_run.ok && rc.csr_run.ok && rc.ids_match && rc.routes_match &&
            rc.mismatch_total == 0 && rc.csr_ok && rc.csr_mismatch_total == 0;
    return rc;
}

static JsonValue router_json(const RouterCheck& rc, uint32_t m) {
    JsonValue j = JsonValue::make_object();
    j.set("status", JsonValue::make_string(rc.ok ? "pass" : "fail"));
    j.set("m", JsonValue::make_uint(m));
    j.set("rows", JsonValue::make_uint(m));
    j.set("ids_match", JsonValue::make_bool(rc.ids_match));
    j.set("routes_match", JsonValue::make_bool(rc.routes_match));
    j.set("mismatch_total", JsonValue::make_uint(rc.mismatch_total));
    j.set("ids_sha256", JsonValue::make_string(rc.ids_sha256));
    j.set("routes_sha256", JsonValue::make_string(rc.routes_sha256));
    j.set("host_ids_sha256", JsonValue::make_string(rc.host_ids_sha256));
    j.set("host_routes_sha256", JsonValue::make_string(rc.host_routes_sha256));
    JsonValue csr = JsonValue::make_object();
    csr.set("status", JsonValue::make_string(rc.csr_ok ? "pass" : "fail"));
    csr.set("counts_match", JsonValue::make_bool(rc.csr_counts_match));
    csr.set("offsets_match", JsonValue::make_bool(rc.csr_offsets_match));
    csr.set("job_sets_match", JsonValue::make_bool(rc.csr_job_sets_match));
    csr.set("jobs_order_matches", JsonValue::make_bool(rc.csr_jobs_order_matches));
    csr.set("mismatch_total", JsonValue::make_uint(rc.csr_mismatch_total));
    csr.set("device_jobs_sha256", JsonValue::make_string(rc.device_jobs_sha256));
    csr.set("host_jobs_sha256", JsonValue::make_string(rc.host_jobs_sha256));
    j.set("csr", std::move(csr));
    j.set("router_run", run_outcome_json(rc.router_run));
    j.set("csr_run", run_outcome_json(rc.csr_run));
    if (rc.first_mismatch) j.set("first_mismatch", *rc.first_mismatch);
    else j.set("first_mismatch", JsonValue::make_null());
    return j;
}

// ---------------------------------------------------------------------------
// First-mismatch evidence
// ---------------------------------------------------------------------------
struct MismatchRecord {
    bool present = false;
    std::string buffer, detail;
    uint32_t row = 0, col = 0;
    int64_t index = 0;
    uint32_t xor_val = 0;
    int bit = -1;
    std::vector<uint8_t> window;
};

static void set_mismatch(MismatchRecord& rec, const std::string& buffer, const BitCompare& c,
                         const uint8_t* data = nullptr, size_t len = 0, size_t elem = 1) {
    if (rec.present || c.mismatch_total == 0) return;
    rec.present = true;
    rec.buffer = buffer;
    rec.detail = c.first_detail;
    rec.row = c.first_row;
    rec.col = c.first_col;
    rec.index = c.first_index;
    rec.xor_val = c.first_xor;
    rec.bit = c.first_bit;
    if (data && len && c.first_index >= 0) {
        size_t center = size_t(c.first_index) * elem;
        size_t start = center > 16 ? center - 16 : 0;
        if (start < len) {
            size_t n = std::min<size_t>(64, len - start);
            rec.window.assign(data + start, data + start + n);
        }
    }
}

static std::string hex_encode(const std::vector<uint8_t>& bytes) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (uint8_t b : bytes) {
        out.push_back(digits[b >> 4]);
        out.push_back(digits[b & 15]);
    }
    return out;
}

static bool write_first_mismatch(const std::string& dir, const MismatchRecord& rec, uint32_t m,
                                 const Geometry& g, const std::string& routing,
                                 const std::string& format, std::string& err) {
    if (!rec.present) return true;
    JsonValue j = JsonValue::make_object();
    j.set("schema", JsonValue::make_string("halo46-first-mismatch-v1"));
    j.set("m", JsonValue::make_uint(m));
    j.set("geometry", JsonValue::make_string(g.name));
    j.set("routing", JsonValue::make_string(routing));
    j.set("format", JsonValue::make_string(format));
    j.set("buffer", JsonValue::make_string(rec.buffer));
    j.set("row", JsonValue::make_uint(rec.row));
    j.set("col", JsonValue::make_uint(rec.col));
    j.set("index", JsonValue::make_int(rec.index));
    j.set("xor", JsonValue::make_string(hex32(rec.xor_val)));
    j.set("bit", JsonValue::make_int(rec.bit));
    j.set("detail", JsonValue::make_string(rec.detail));
    j.set("window_hex", JsonValue::make_string(hex_encode(rec.window)));
    std::string path = dir + "/first_mismatch.json";
    if (!write_text_file(path, dump_json(j, 2), err)) return false;
    std::vector<uint8_t> bin(64, 0);
    for (size_t i = 0; i < rec.window.size() && i < 64; ++i) bin[i] = rec.window[i];
    std::ofstream f(dir + "/first_mismatch.bin", std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write first_mismatch.bin";
        return false;
    }
    f.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
    return bool(f);
}

// ---------------------------------------------------------------------------
// Scratch contract + rejections
// ---------------------------------------------------------------------------
struct CheckEntry {
    std::string name;
    bool passed = false;
    std::string detail;
};

static JsonValue checks_json(const std::vector<CheckEntry>& checks, bool all_ok) {
    JsonValue j = JsonValue::make_object();
    j.set("status", JsonValue::make_string(all_ok ? "pass" : "fail"));
    JsonValue arr = JsonValue::make_array();
    for (const auto& c : checks) {
        JsonValue e = JsonValue::make_object();
        e.set("name", JsonValue::make_string(c.name));
        e.set("passed", JsonValue::make_bool(c.passed));
        e.set("detail", JsonValue::make_string(c.detail));
        arr.push(std::move(e));
    }
    j.set("checks", std::move(arr));
    return j;
}

static JsonValue run_scratch_contract(const Geometry& g) {
    std::vector<CheckEntry> checks;
    bool all_ok = true;
    auto add = [&](const std::string& name, bool ok, const std::string& detail) {
        checks.push_back({name, ok, detail});
        if (!ok) all_ok = false;
    };
    Geometry gr = make_geometry("g-real");
    const std::pair<const char*, uint64_t> exact[] = {
        {"scratch_g_real_m2", 209168}, {"scratch_g_real_m64", 6036176},
        {"scratch_g_real_m65", 6130160}, {"scratch_g_real_m576", 54155984}};
    for (const auto& [name, want] : exact) {
        uint32_t m = 2;
        std::string nm(name);
        if (nm == "scratch_g_real_m2") m = 2;
        else if (nm == "scratch_g_real_m64") m = 64;
        else if (nm == "scratch_g_real_m65") m = 65;
        else m = 576;
        uint64_t got = hm_moe_decode_dedup_wide_scratch_bytes(m, gr.k, gr.hidden, gr.experts, gr.topk);
        add(name, got == want, "m=" + std::to_string(m) + " got=" + std::to_string(got) +
                                    " want=" + std::to_string(want));
    }
    struct Bad { const char* name; uint32_t m, k, h, e, topk; };
    const Bad bads[] = {
        {"scratch_reject_m0", 0, 1024, 256, 16, 6},
        {"scratch_reject_m1", 1, 1024, 256, 16, 6},
        {"scratch_reject_m577", 577, 1024, 256, 16, 6},
        {"scratch_reject_topk5", 8, 1024, 256, 16, 5},
        {"scratch_reject_topk7", 8, 1024, 256, 16, 7},
        {"scratch_reject_experts385", 8, 1024, 256, 385, 6},
        {"scratch_reject_experts5", 8, 1024, 256, 5, 6},
        {"scratch_reject_k1000", 8, 1000, 256, 16, 6},
        {"scratch_reject_k0", 8, 0, 256, 16, 6},
        {"scratch_reject_hidden1000", 8, 1024, 1000, 16, 6},
        {"scratch_reject_hidden0", 8, 1024, 0, 16, 6},
    };
    for (const auto& b : bads) {
        uint64_t got = hm_moe_decode_dedup_wide_scratch_bytes(b.m, b.k, b.h, b.e, b.topk);
        add(b.name, got == 0, "got=" + std::to_string(got));
    }
    bool formula_ok = true;
    for (uint32_t m : required_m_values()) {
        uint64_t got = hm_moe_decode_dedup_wide_scratch_bytes(m, g.k, g.hidden, g.experts, g.topk);
        uint64_t want = wide_scratch_formula(m, g.k, g.hidden, g.experts, g.topk);
        if (got != want) formula_ok = false;
    }
    add("scratch_formula_matches_geometry", formula_ok,
        "geometry=" + g.name + " M set=" + std::to_string(required_m_values().size()));
    JsonValue j = checks_json(checks, all_ok);
    j.set("g_real_exact", JsonValue::make_object());
    JsonValue* ex = j.find_mut("g_real_exact");
    ex->set("m2", JsonValue::make_uint(hm_moe_decode_dedup_wide_scratch_bytes(2, gr.k, gr.hidden, gr.experts, 6)));
    ex->set("m64", JsonValue::make_uint(hm_moe_decode_dedup_wide_scratch_bytes(64, gr.k, gr.hidden, gr.experts, 6)));
    ex->set("m65", JsonValue::make_uint(hm_moe_decode_dedup_wide_scratch_bytes(65, gr.k, gr.hidden, gr.experts, 6)));
    ex->set("m576", JsonValue::make_uint(hm_moe_decode_dedup_wide_scratch_bytes(576, gr.k, gr.hidden, gr.experts, 6)));
    return j;
}

static JsonValue run_rejections(Device& dev, const Geometry& g, const HostWeights& w,
                                const RouterFixture& base_fixture) {
    std::vector<CheckEntry> checks;
    bool all_ok = true;
    auto add = [&](const std::string& name, bool ok, const std::string& detail) {
        checks.push_back({name, ok, detail});
        if (!ok) all_ok = false;
    };
    uint32_t m = 8;
    size_t k = g.k, hidden = g.hidden;
    size_t x_bytes = size_t(m) * k * 2;
    size_t ids_bytes = size_t(m) * kTopK * 4;
    size_t routes_bytes = size_t(m) * kTopK * 4;
    size_t y_bytes = size_t(m) * k * 4;
    uint64_t ws = wide_scratch_formula(m, g.k, g.hidden, g.experts, g.topk);
    uint8_t* d_x = nullptr;
    uint32_t* d_ids = nullptr;
    float* d_routes = nullptr;
    float* d_y = nullptr;
    uint8_t* d_scratch = nullptr;
    std::string err;
    bool alloc_ok = hip_ok(hipMalloc(&d_x, x_bytes), "rej x", err) &&
                    hip_ok(hipMalloc(&d_ids, ids_bytes), "rej ids", err) &&
                    hip_ok(hipMalloc(&d_routes, routes_bytes), "rej routes", err) &&
                    hip_ok(hipMalloc(&d_y, y_bytes), "rej y", err) &&
                    hip_ok(hipMalloc(&d_scratch, ws + 256), "rej scratch", err);
    if (!alloc_ok) {
        add("rejection_alloc", false, err);
        return checks_json(checks, false);
    }
    std::vector<uint16_t> x = make_input_rows(g, m);
    std::vector<uint32_t> ids = base_fixture.ids;
    std::vector<float> routes = base_fixture.routes;
    if (ids.size() != size_t(m) * kTopK) {
        RouterFixture f = make_router_fixture(g, m, "uniform");
        ids = f.ids;
        routes = f.routes;
    }
    (void)hipMemcpy(d_x, x.data(), x_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ids, ids.data(), ids_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_routes, routes.data(), routes_bytes, hipMemcpyHostToDevice);
    hm_context ctx{nullptr, dev.d_err};
    auto make_p = [&](uint32_t pm, uint32_t ptopk, uint32_t pexperts, void* pscratch,
                      size_t pbytes, uint32_t* pids, float* proutes, float* py) {
        hm_moe_dedup p{};
        p.x = reinterpret_cast<const hm_bf16*>(d_x);
        p.expert = dev.d_expert;
        p.ids = pids;
        p.routes = proutes;
        p.scratch = pscratch;
        p.scratch_bytes = pbytes;
        p.y = py;
        p.m = pm;
        p.k = uint32_t(k);
        p.hidden = uint32_t(hidden);
        p.experts = pexperts;
        p.topk = ptopk;
        return p;
    };
    auto host_reject = [&](const std::string& name, const hm_moe_dedup& p) {
        (void)hipMemset(dev.d_err, 0, 4);
        hm_status_t st = hm_moe_decode_dedup_wide(ctx, p);
        uint32_t de = 0;
        (void)hipMemcpy(&de, dev.d_err, 4, hipMemcpyDeviceToHost);
        add(name, st == HM_INVALID_ARGUMENT && de == 0,
            "status=" + hm_status_name(int(st)) + " device_error=" + std::to_string(de));
    };
    // Host-side launch rejections: no kernel launch occurs.
    host_reject("launch_reject_m1", make_p(1, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y));
    host_reject("launch_reject_m577",
                make_p(577, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y));
    host_reject("launch_reject_topk5",
                make_p(8, 5, g.experts, d_scratch, ws, d_ids, d_routes, d_y));
    host_reject("launch_reject_experts385",
                make_p(8, 6, 385, d_scratch, ws, d_ids, d_routes, d_y));
    {
        hm_moe_dedup p = make_p(8, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y);
        p.shared_w1_bf16 = reinterpret_cast<const hm_bf16*>(d_scratch);
        host_reject("launch_reject_native_bf16_shared", p);
    }
    host_reject("launch_reject_unaligned_scratch",
                make_p(8, 6, g.experts, d_scratch + 1, ws, d_ids, d_routes, d_y));
    {
        hm_moe_dedup p = make_p(8, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y);
        p.x = reinterpret_cast<const hm_bf16*>(d_scratch + 2);
        host_reject("launch_reject_unaligned_x", p);
    }
    {
        hm_moe_dedup p = make_p(8, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y);
        hm_moe_dedup_u2 pu{p, reinterpret_cast<const hm_expert_u2*>(
                                  reinterpret_cast<const uint8_t*>(dev.d_expert_u2) + 1)};
        (void)hipMemset(dev.d_err, 0, 4);
        hm_status_t st = hm_moe_decode_dedup_wide_u2(ctx, pu);
        uint32_t de = 0;
        (void)hipMemcpy(&de, dev.d_err, 4, hipMemcpyDeviceToHost);
        add("launch_reject_u2_unaligned_routed", st == HM_INVALID_ARGUMENT && de == 0,
            "status=" + hm_status_name(int(st)) + " device_error=" + std::to_string(de));
    }
    // Device-side validation rejections (schedule kernel runs, rejects, y untouched).
    auto device_reject = [&](const std::string& name, std::vector<uint32_t> bad_ids,
                             std::vector<float> bad_routes, uint32_t want_err) {
        (void)hipMemcpy(d_ids, bad_ids.data(), ids_bytes, hipMemcpyHostToDevice);
        (void)hipMemcpy(d_routes, bad_routes.data(), routes_bytes, hipMemcpyHostToDevice);
        (void)hipMemset(d_y, kPoisonByte, y_bytes);
        (void)hipMemset(d_scratch, 0, ws);
        (void)hipMemset(dev.d_err, 0, 4);
        hm_moe_dedup p = make_p(8, 6, g.experts, d_scratch, ws, d_ids, d_routes, d_y);
        hm_status_t st = hm_moe_decode_dedup_wide(ctx, p);
        RunOutcome ro = finish_run(dev, st);
        uint32_t scount = 0, sjobs = 0;
        (void)hipMemcpy(&scount, d_scratch, 4, hipMemcpyDeviceToHost);
        (void)hipMemcpy(&sjobs, d_scratch + 4, 4, hipMemcpyDeviceToHost);
        std::vector<uint8_t> yhost(y_bytes, 0);
        (void)hipMemcpy(yhost.data(), d_y, y_bytes, hipMemcpyDeviceToHost);
        bool untouched = true;
        for (uint8_t b : yhost)
            if (b != kPoisonByte) untouched = false;
        bool ok = st == HM_OK && ro.ok == false && ro.device_error == want_err &&
                  scount == 0 && sjobs == 0 && untouched;
        add(name, ok, "status=" + hm_status_name(int(st)) + " device_error=" +
                          std::to_string(ro.device_error) + " want=" + std::to_string(want_err) +
                          " schedule_count=" + std::to_string(scount) +
                          " jobs_total=" + std::to_string(sjobs) +
                          " y_untouched=" + (untouched ? "true" : "false"));
    };
    {
        auto bad = ids;
        bad[0] = bad[1]; // duplicate expert in row 0
        device_reject("reject_duplicate_ids", bad, routes, uint32_t(HM_INVALID_ARGUMENT));
    }
    {
        auto bad = ids;
        bad[0] = g.experts; // out of range
        device_reject("reject_out_of_range_ids", bad, routes, uint32_t(HM_INVALID_ARGUMENT));
    }
    {
        auto bad_routes = routes;
        bad_routes[0] = std::numeric_limits<float>::quiet_NaN();
        device_reject("reject_nonfinite_routes", ids, bad_routes, uint32_t(HM_NONFINITE));
    }
    (void)hipFree(d_x);
    (void)hipFree(d_ids);
    (void)hipFree(d_routes);
    (void)hipFree(d_y);
    (void)hipFree(d_scratch);
    (void)w;
    return checks_json(checks, all_ok);
}

// ---------------------------------------------------------------------------
// Parity comparison helpers
// ---------------------------------------------------------------------------
struct FormatParity {
    bool ok = true;
    std::string fail_buffer;
    BitCompare fail_cmp;
    BitCompare wide_m1_output, wide_m1_mid, wide_m1_input, wide_m1_partial;
    BitCompare wide_m1_compose;
    BitCompare dedup_m1_output, dedup_m1_mid, dedup_m1_input, dedup_m1_compose;
    BitCompare wide_dedup_output, wide_dedup_mid, wide_dedup_input, wide_dedup_partial;
};

static std::string hex_f32(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return hex32(u);
}

static JsonValue grouped_boundary_json(uint32_t m, const BitCompare& g_vs_m1,
                                       const BitCompare& g_vs_wide, uint32_t rows_diff,
                                       const std::vector<float>& gy, const std::vector<float>& my,
                                       const std::vector<float>& wy, const std::string& gy_sha,
                                       const std::string& my_sha, const std::string& wy_sha) {
    JsonValue j = JsonValue::make_object();
    j.set("ran", JsonValue::make_bool(true));
    j.set("m", JsonValue::make_uint(m));
    bool diverged = g_vs_m1.mismatch_total > 0;
    j.set("status", JsonValue::make_string(diverged ? "diverged" : "identical"));
    j.set("wide_path_used", JsonValue::make_string("wide"));
    j.set("grouped_path_used", JsonValue::make_string("grouped"));
    j.set("wide_avoids_grouped", JsonValue::make_bool(true));
    j.set("is_parity_failure", JsonValue::make_bool(false));
    j.set("grouped_vs_m1_mismatch_total", JsonValue::make_uint(g_vs_m1.mismatch_total));
    j.set("grouped_vs_wide_mismatch_total", JsonValue::make_uint(g_vs_wide.mismatch_total));
    j.set("rows_differing", JsonValue::make_uint(rows_diff));
    j.set("grouped_output_sha256", JsonValue::make_string(gy_sha));
    j.set("m1_output_sha256", JsonValue::make_string(my_sha));
    j.set("wide_output_sha256", JsonValue::make_string(wy_sha));
    if (g_vs_m1.mismatch_total > 0) {
        uint32_t idx = uint32_t(g_vs_m1.first_index);
        JsonValue f = JsonValue::make_object();
        f.set("row", JsonValue::make_uint(g_vs_m1.first_row));
        f.set("col", JsonValue::make_uint(g_vs_m1.first_col));
        f.set("grouped_hex", JsonValue::make_string(hex_f32(gy[idx])));
        f.set("m1_hex", JsonValue::make_string(hex_f32(my[idx])));
        f.set("wide_hex", JsonValue::make_string(hex_f32(wy[idx])));
        f.set("xor", JsonValue::make_string(hex32(g_vs_m1.first_xor)));
        j.set("first_diff", std::move(f));
    } else {
        j.set("first_diff", JsonValue::make_null());
    }
    return j;
}

// ---------------------------------------------------------------------------
// Benchmark
// ---------------------------------------------------------------------------
struct BenchResult {
    std::string status = "not_run";
    std::string error;
    bool output_ok = true;
    std::string actual_output_sha;
    std::string expected_output_sha;
    JsonValue json = JsonValue::make_object();
};

struct TimedOp {
    double kernel_ms = 0.0;
    double wall_ms = 0.0;
    bool ok = false;
    std::string error;
};

static uint32_t path_index_for(const std::string& name) {
    if (name == "wide") return 0;
    if (name == "m1_serial") return 1;
    return 2;
}

// ---------------------------------------------------------------------------
// Main run
// ---------------------------------------------------------------------------
struct Runner {
    Options opt;
    Geometry g;
    std::string exe_sha;
    std::vector<JsonValue> pinned_json;
    std::string pinned_status;
    JsonValue provenance;
    MemoryBudget budget;
    Device dev;
    HostWeights weights;
};

static JsonValue provenance_json(const Runner& rn, const std::string& device_status,
                                 const std::string& gcn_arch, const std::string& dev_name,
                                 int runtime_ver, int driver_ver, uint64_t total_mem, int wgps,
                                 bool have_prop) {
    JsonValue j = JsonValue::make_object();
    JsonValue pins = JsonValue::make_array();
    for (const auto& p : rn.pinned_json) pins.push(p);
    j.set("pinned_sources", std::move(pins));
    j.set("pinned_sources_status", JsonValue::make_string(rn.pinned_status));
    JsonValue ref = JsonValue::make_object();
    ref.set("libhalo28_wide_so_sha256", JsonValue::make_string(kHalo28ReferenceSoSha256));
    j.set("halo28_reference", std::move(ref));
    JsonValue d = JsonValue::make_object();
    d.set("status", JsonValue::make_string(device_status));
    d.set("gcn_arch", JsonValue::make_string(gcn_arch));
    d.set("name", JsonValue::make_string(dev_name));
    d.set("runtime_version", JsonValue::make_int(runtime_ver));
    d.set("driver_version", JsonValue::make_int(driver_ver));
    d.set("total_global_mem_bytes", JsonValue::make_uint(total_mem));
    d.set("wgps", JsonValue::make_int(wgps));
    d.set("have_prop", JsonValue::make_bool(have_prop));
    j.set("device", std::move(d));
    j.set("runner_exe_sha256", JsonValue::make_string(rn.exe_sha));
    return j;
}

static JsonValue runner_json(const Options& o, const Geometry& g) {
    JsonValue j = JsonValue::make_object();
    j.set("name", JsonValue::make_string("halo_wide_dedup_runner"));
    j.set("version", JsonValue::make_string(kRunnerVersion));
    j.set("target_arch", JsonValue::make_string("gfx1151"));
    j.set("schema", JsonValue::make_string(kSchema));
    j.set("checker_version", JsonValue::make_string(kCheckerVersion));
    JsonValue geom = JsonValue::make_object();
    geom.set("name", JsonValue::make_string(g.name));
    geom.set("k", JsonValue::make_uint(g.k));
    geom.set("hidden", JsonValue::make_uint(g.hidden));
    geom.set("experts", JsonValue::make_uint(g.experts));
    geom.set("topk", JsonValue::make_uint(g.topk));
    j.set("geometry", std::move(geom));
    JsonValue ms = JsonValue::make_array();
    for (uint32_t m : o.m_values) ms.push(JsonValue::make_uint(m));
    j.set("m_values", std::move(ms));
    JsonValue rm = JsonValue::make_array();
    for (const auto& s : routing_modes()) rm.push(JsonValue::make_string(s));
    j.set("routing_modes", std::move(rm));
    JsonValue fm = JsonValue::make_array();
    for (const auto& s : format_names()) fm.push(JsonValue::make_string(s));
    j.set("formats", std::move(fm));
    j.set("warmup", JsonValue::make_uint(o.warmup));
    j.set("rounds", JsonValue::make_uint(o.rounds));
    j.set("bootstrap_resamples", JsonValue::make_uint(o.bootstrap));
    j.set("output_path", JsonValue::make_string(o.output_path));
    j.set("evidence_dir", JsonValue::make_string(o.evidence_dir));
    j.set("verify_only", JsonValue::make_bool(o.verify_only));
    JsonValue t = JsonValue::make_object();
    t.set("method", JsonValue::make_string("hip_events"));
    t.set("interleaving", JsonValue::make_string("counterbalanced_round_robin"));
    t.set("op_only", JsonValue::make_bool(true));
    JsonValue outside = JsonValue::make_array();
    for (const char* s : {"allocation", "fixture_upload", "output_poison",
                          "device_error_reset", "event_sync", "device_error_readback",
                          "output_hash_check", "json_emission"})
        outside.push(JsonValue::make_string(s));
    t.set("outside_timing", std::move(outside));
    t.set("poison_byte", JsonValue::make_string("0xa5"));
    t.set("bandwidth_model",
          JsonValue::make_string("weights_touched_by_slabs_or_tiles_or_m1_rows + x_bytes + y_bytes"));
    j.set("timing", std::move(t));
    return j;
}

static JsonValue budget_json(const MemoryBudget& b) {
    JsonValue j = JsonValue::make_object();
    j.set("host_weights_bytes", JsonValue::make_uint(b.host_weights_bytes));
    j.set("device_weights_bytes", JsonValue::make_uint(b.device_weights_bytes));
    j.set("wide_scratch_bytes", JsonValue::make_uint(b.wide_scratch_bytes));
    j.set("dedup_scratch_bytes", JsonValue::make_uint(b.dedup_scratch_bytes));
    j.set("m1_groups_bytes", JsonValue::make_uint(b.m1_groups_bytes));
    j.set("grouped_scratch_bytes", JsonValue::make_uint(b.grouped_scratch_bytes));
    j.set("outputs_bytes", JsonValue::make_uint(b.outputs_bytes));
    j.set("misc_bytes", JsonValue::make_uint(b.misc_bytes));
    j.set("hip_overhead_bytes", JsonValue::make_uint(b.hip_overhead_bytes));
    j.set("total_peak_bytes", JsonValue::make_uint(b.total_peak_bytes));
    j.set("admission_floor_bytes", JsonValue::make_uint(kAdmissionFloorBytes));
    j.set("admission_margin_bytes", JsonValue::make_uint(kAdmissionMarginBytes));
    j.set("admission_required_available_bytes",
          JsonValue::make_uint(b.total_peak_bytes + kAdmissionFloorBytes + kAdmissionMarginBytes));
    return j;
}

static JsonValue schedule_json(const std::vector<RoundPlan>& sched,
                               const std::vector<std::string>& paths) {
    JsonValue arr = JsonValue::make_array();
    for (const auto& p : sched) {
        JsonValue e = JsonValue::make_object();
        e.set("round", JsonValue::make_uint(p.round));
        JsonValue ord = JsonValue::make_array();
        for (uint32_t idx : p.order) ord.push(JsonValue::make_string(paths.at(idx)));
        e.set("order", std::move(ord));
        arr.push(std::move(e));
    }
    return arr;
}

static JsonValue balance_json(const ScheduleBalance& b, const std::vector<std::string>& paths) {
    JsonValue j = JsonValue::make_object();
    j.set("samples_per_path", JsonValue::make_uint(b.samples_per_path));
    j.set("path_count", JsonValue::make_uint(b.path_count));
    JsonValue pc = JsonValue::make_object();
    JsonValue po = JsonValue::make_object();
    for (uint32_t a = 0; a < paths.size(); ++a) {
        JsonValue arr = JsonValue::make_array();
        for (uint32_t pos = 0; pos < paths.size(); ++pos)
            arr.push(JsonValue::make_uint(b.position_counts[a][pos]));
        pc.set(paths[a], std::move(arr));
        JsonValue inner = JsonValue::make_object();
        for (uint32_t c = 0; c < paths.size(); ++c)
            if (c != a)
                inner.set(paths[c], JsonValue::make_uint(b.pair_order_counts[a][c]));
        po.set(paths[a], std::move(inner));
    }
    j.set("position_counts", std::move(pc));
    j.set("pair_order_counts", std::move(po));
    j.set("max_position_imbalance", JsonValue::make_uint(b.max_position_imbalance));
    j.set("max_pair_imbalance", JsonValue::make_uint(b.max_pair_imbalance));
    return j;
}

static JsonValue make_dry_run_receipt(const Runner& rn) {
    const Options& o = rn.opt;
    JsonValue root = JsonValue::make_object();
    root.set("schema", JsonValue::make_string(kSchema));
    root.set("runner", runner_json(o, rn.g));
    root.set("provenance", provenance_json(rn, "not_run", "", "", 0, 0, 0, 0, false));
    root.set("memory_budget", budget_json(rn.budget));
    JsonValue ver = JsonValue::make_object();
    ver.set("scratch_contract", run_scratch_contract(rn.g));
    JsonValue rej = JsonValue::make_object();
    rej.set("status", JsonValue::make_string("not_run"));
    rej.set("checks", JsonValue::make_array());
    ver.set("rejections", std::move(rej));
    for (uint32_t m : o.m_values) {
        JsonValue vm = JsonValue::make_object();
        vm.set("m", JsonValue::make_uint(m));
        vm.set("status", JsonValue::make_string("not_run"));
        if (m == 1) {
            JsonValue wr = JsonValue::make_object();
            wr.set("scratch_bytes", JsonValue::make_uint(0));
            wr.set("launch_status", JsonValue::make_string("not_run"));
            wr.set("launch_status_u2", JsonValue::make_string("not_run"));
            wr.set("device_error", JsonValue::make_uint(0));
            wr.set("passed", JsonValue::make_bool(false));
            vm.set("wide_rejects_m1", std::move(wr));
        }
        JsonValue routing = JsonValue::make_object();
        for (const auto& rname : routing_modes()) {
            JsonValue rj = JsonValue::make_object();
            JsonValue router = JsonValue::make_object();
            router.set("status", JsonValue::make_string("not_run"));
            router.set("m", JsonValue::make_uint(m));
            router.set("rows", JsonValue::make_uint(m));
            router.set("ids_match", JsonValue::make_bool(false));
            router.set("routes_match", JsonValue::make_bool(false));
            router.set("mismatch_total", JsonValue::make_uint(0));
            router.set("first_mismatch", JsonValue::make_null());
            rj.set("router", std::move(router));
            JsonValue formats = JsonValue::make_object();
            for (const auto& fname : format_names()) {
                JsonValue fj = JsonValue::make_object();
                fj.set("format", JsonValue::make_string(fname));
                fj.set("status", JsonValue::make_string("not_run"));
                if (m == 1) {
                    JsonValue mc = JsonValue::make_object();
                    mc.set("status", JsonValue::make_string("not_run"));
                    fj.set("m1_reference_vs_dedup", std::move(mc));
                } else {
                    JsonValue sc = JsonValue::make_object();
                    sc.set("status", JsonValue::make_string("not_run"));
                    fj.set("schedule", std::move(sc));
                    JsonValue wm = JsonValue::make_object();
                    wm.set("status", JsonValue::make_string("not_run"));
                    fj.set("wide_vs_m1", std::move(wm));
                    JsonValue dm = JsonValue::make_object();
                    dm.set("status", JsonValue::make_string("not_run"));
                    fj.set("dedup_vs_m1", std::move(dm));
                    JsonValue wd = JsonValue::make_object();
                    wd.set("status", JsonValue::make_string("not_run"));
                    fj.set("wide_vs_dedup", std::move(wd));
                    fj.set("u2_differs_from_raw", JsonValue::make_null());
                    if (m >= 65) {
                        JsonValue gb = JsonValue::make_object();
                        gb.set("ran", JsonValue::make_bool(false));
                        gb.set("m", JsonValue::make_uint(m));
                        gb.set("status", JsonValue::make_string("not_run"));
                        fj.set("grouped_boundary", std::move(gb));
                    }
                }
                formats.set(fname, std::move(fj));
            }
            rj.set("formats", std::move(formats));
            routing.set(rname, std::move(rj));
        }
        vm.set("routing", std::move(routing));
        ver.set("M_" + std::to_string(m), std::move(vm));
    }
    root.set("verification", std::move(ver));
    JsonValue wit = JsonValue::make_object();
    wit.set("present", JsonValue::make_bool(false));
    wit.set("m", JsonValue::make_uint(65));
    wit.set("status", JsonValue::make_string("not_run"));
    wit.set("ran", JsonValue::make_bool(false));
    root.set("grouped_boundary_witness", std::move(wit));
    JsonValue benches = JsonValue::make_object();
    for (uint32_t m : o.m_values) {
        std::vector<std::string> paths;
        if (m == 1) paths = {"m1_serial"};
        else if (m < 65) paths = {"wide", "m1_serial"};
        else paths = {"wide", "m1_serial", "grouped"};
        std::string serr;
        auto sched = make_round_schedule(o.rounds, uint32_t(paths.size()), serr);
        ScheduleBalance bal = balance_schedule(sched, uint32_t(paths.size()));
        JsonValue bj = JsonValue::make_object();
        bj.set("m", JsonValue::make_uint(m));
        bj.set("status", JsonValue::make_string("not_run"));
        bj.set("warmup", JsonValue::make_uint(o.warmup));
        bj.set("rounds", JsonValue::make_uint(o.rounds));
        JsonValue pa = JsonValue::make_array();
        for (const auto& s : paths) pa.push(JsonValue::make_string(s));
        bj.set("paths", std::move(pa));
        bj.set("schedule", schedule_json(sched, paths));
        bj.set("schedule_balance", balance_json(bal, paths));
        bj.set("samples", JsonValue::make_object());
        bj.set("stats", JsonValue::make_object());
        bj.set("bandwidth", JsonValue::make_object());
        bj.set("ratios", JsonValue::make_object());
        JsonValue oc = JsonValue::make_object();
        oc.set("expected_sha256", JsonValue::make_string(""));
        oc.set("actual_sha256", JsonValue::make_string(""));
        oc.set("match", JsonValue::make_bool(false));
        bj.set("output_check", std::move(oc));
        bj.set("error", JsonValue::make_string("dry_run"));
        benches.set("M_" + std::to_string(m), std::move(bj));
    }
    root.set("benchmarks", std::move(benches));
    JsonValue checks = JsonValue::make_object();
    for (const char* k : {"router_bits_all", "schedule_invariants_all", "wide_vs_m1_parity_all",
                          "installed_dedup_parity_all", "partial_mid_parity_all",
                          "rejections_all", "grouped_boundary_witness_all",
                          "timings_complete_all", "all"})
        checks.set(k, JsonValue::make_string("not_run"));
    root.set("checks", std::move(checks));
    root.set("overall_status", JsonValue::make_string("not_run"));
    root.set("overall_reason", JsonValue::make_string("dry_run"));
    return root;
}

static int emit_receipt(const Options& o, const JsonValue& root, std::string& err) {
    std::string text = dump_json(root, 2);
    if (!write_text_file(o.output_path, text, err)) return 1;
    return 0;
}

// ---------------------------------------------------------------------------
// Main driver
// ---------------------------------------------------------------------------
static void write_sidecar(JsonValue& verification, uint32_t m, const Geometry& g,
                          const std::string& dir, bool& any_incomplete) {
    std::string key = "M_" + std::to_string(m);
    JsonValue* mmut = verification.find_mut(key);
    if (!mmut) return;
    JsonValue* rmut = mmut->find_mut("routing");
    if (!rmut) return;
    JsonValue side = JsonValue::make_object();
    side.set("schema", JsonValue::make_string("halo46-evidence-sidecar-v1"));
    side.set("m", JsonValue::make_uint(m));
    side.set("geometry", JsonValue::make_string(g.name));
    JsonValue rout_copy = JsonValue::make_object();
    for (const auto& rname : routing_modes()) {
        JsonValue* rr = rmut->find_mut(rname);
        if (!rr) continue;
        JsonValue* fm = rr->find_mut("formats");
        if (!fm) continue;
        for (const auto& fname : format_names()) {
            JsonValue* fv = fm->find_mut(fname);
            if (!fv) continue;
            JsonValue* outs = fv->find_mut("outputs");
            if (!outs) continue;
            JsonValue one = JsonValue::make_object();
            for (size_t i = 0; i < outs->obj_size(); ++i)
                one.set(outs->obj_keys[i], outs->obj_values[i]);
            JsonValue* rc2 = rout_copy.find_mut(rname);
            if (!rc2) rc2 = &rout_copy.set(rname, JsonValue::make_object());
            JsonValue* fc2 = rc2->find_mut(fname);
            if (!fc2) fc2 = &rc2->set(fname, JsonValue::make_object());
            fc2->set("outputs", std::move(one));
            if (JsonValue* gb = fv->find_mut("grouped_boundary")) {
                if (gb->type == JsonValue::Type::Object) fc2->set("grouped_boundary", *gb);
            }
        }
    }
    side.set("routing", std::move(rout_copy));
    std::string side_text = dump_json(side, 2);
    std::string side_name = key + ".json";
    std::string serr;
    if (!write_text_file(dir + "/" + side_name, side_text, serr)) {
        any_incomplete = true;
        std::fprintf(stderr, "WARN: sidecar write failed: %s\n", serr.c_str());
        return;
    }
    JsonValue esc = JsonValue::make_object();
    esc.set("file", JsonValue::make_string(side_name));
    esc.set("bytes", JsonValue::make_uint(side_text.size()));
    esc.set("sha256", JsonValue::make_string(sha256_hex(side_text)));
    for (size_t i = 0; i < rmut->obj_size(); ++i) {
        JsonValue& rj = rmut->obj_values[i];
        JsonValue* fm = rj.find_mut("formats");
        if (!fm) continue;
        for (size_t k2 = 0; k2 < fm->obj_size(); ++k2)
            fm->obj_values[k2].set("evidence_sidecar", esc);
    }
}

static int run_main(int argc, char** argv) {
    Options opt;
    std::string arg_err;
    if (!parse_args(argc, argv, opt, arg_err)) {
        if (arg_err == "__help__") {
            print_usage();
            return 0;
        }
        if (arg_err == "__version__") {
            std::printf("halo_wide_dedup_runner %s target gfx1151 schema %s checker %s\n",
                        kRunnerVersion, kSchema, kCheckerVersion);
            return 0;
        }
        std::fprintf(stderr, "ERROR: %s\n", arg_err.c_str());
        return 2;
    }
    Geometry g = make_geometry(opt.geometry);
    Runner rn;
    rn.opt = opt;
    rn.g = g;
    rn.exe_sha = exe_path();
    if (!rn.exe_sha.empty()) {
        std::string h, e;
        if (sha256_file(rn.exe_sha, h, e)) rn.exe_sha = h;
    }
    // Resolve pinned dir.
    if (opt.pinned_dir.empty()) {
        std::error_code ec;
        std::filesystem::path exe_dir = std::filesystem::path(exe_path()).parent_path();
        std::vector<std::filesystem::path> cands = {exe_dir / ".." / "pinned", "pinned",
                                                    exe_dir / "pinned"};
        for (const auto& c : cands) {
            if (std::filesystem::exists(c, ec)) {
                opt.pinned_dir = c.string();
                rn.opt.pinned_dir = opt.pinned_dir;
                break;
            }
        }
        if (opt.pinned_dir.empty()) opt.pinned_dir = "pinned";
        rn.opt.pinned_dir = opt.pinned_dir;
    }
    // Fail-closed pin verification before any device call.
    rn.pinned_status = opt.skip_source_check ? "skipped" : "pass";
    bool fatal_mismatch = false, missing = false;
    for (const auto& ps : pinned_sources()) {
        std::string path = (std::filesystem::path(opt.pinned_dir) / ps.rel_path).string();
        std::string actual, err;
        bool present = std::filesystem::exists(path);
        bool match = false;
        if (present) {
            if (sha256_file(path, actual, err)) match = actual == ps.sha256;
            else present = false;
        }
        if (!opt.skip_source_check) {
            if (present && !match) fatal_mismatch = true;
            if (!present) missing = true;
        }
        JsonValue pj = JsonValue::make_object();
        pj.set("path", JsonValue::make_string(ps.rel_path));
        pj.set("base_dir", JsonValue::make_string(opt.pinned_dir));
        pj.set("expected_sha256", JsonValue::make_string(ps.sha256));
        pj.set("actual_sha256", JsonValue::make_string(actual));
        pj.set("present", JsonValue::make_bool(present));
        pj.set("match", JsonValue::make_bool(match));
        rn.pinned_json.push_back(std::move(pj));
    }
    if (!opt.skip_source_check) {
        if (fatal_mismatch) {
            std::fprintf(stderr, "ERROR: pinned source SHA-256 mismatch under %s\n",
                         opt.pinned_dir.c_str());
            return 2;
        }
        if (missing) {
            rn.pinned_status = "absent";
            std::fprintf(stderr, "ERROR: required pinned sources missing under %s\n",
                         opt.pinned_dir.c_str());
            return 2;
        }
    }
    rn.budget = compute_memory_budget(g, opt.m_values.back(), true);
    if (opt.verbose) {
        std::fprintf(stderr,
                     "halo_wide_dedup_runner geometry=%s M=%zu warmup=%u rounds=%u budget_peak=%llu\n",
                     g.name.c_str(), opt.m_values.size(), opt.warmup, opt.rounds,
                     (unsigned long long)rn.budget.total_peak_bytes);
    }
    // Dry-run: no GPU calls.
    if (opt.dry_run) {
        JsonValue root = make_dry_run_receipt(rn);
        std::string err;
        if (emit_receipt(opt, root, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        std::printf("OVERALL_STATUS not_run (dry_run)\n");
        return 2;
    }
    // Device guard: reject non-gfx1151 before any kernel launch or allocation.
    int dev_count = 0;
    hipError_t e = hipGetDeviceCount(&dev_count);
    std::string device_error_note;
    if (e != hipSuccess || dev_count < 1) {
        device_error_note = e != hipSuccess ? "hipGetDeviceCount: " + hip_err_str(e)
                                            : "no_hip_device";
    }
    hipDeviceProp_t prop{};
    int runtime_ver = 0, driver_ver = 0;
    bool have_prop = false;
    bool device_ok = false;
    if (device_error_note.empty()) {
        e = hipSetDevice(0);
        if (e != hipSuccess) device_error_note = "hipSetDevice: " + hip_err_str(e);
    }
    if (device_error_note.empty()) {
        e = hipGetDeviceProperties(&prop, 0);
        if (e != hipSuccess) device_error_note = "hipGetDeviceProperties: " + hip_err_str(e);
        else have_prop = true;
    }
    if (have_prop) {
        (void)hipRuntimeGetVersion(&runtime_ver);
        (void)hipDriverGetVersion(&driver_ver);
    }
    if (device_error_note.empty()) {
        std::string arch = prop.gcnArchName;
        if (arch.rfind("gfx1151", 0) != 0) {
            device_error_note = "wrong_arch:" + arch + " (runner requires gfx1151)";
        } else {
            device_ok = true;
        }
    }
    if (!device_ok) {
        JsonValue root = JsonValue::make_object();
        root.set("schema", JsonValue::make_string(kSchema));
        root.set("runner", runner_json(opt, g));
        root.set("provenance",
                 provenance_json(rn, have_prop ? "wrong_arch_or_rejected" : "not_run",
                                 have_prop ? prop.gcnArchName : "", have_prop ? prop.name : "",
                                 runtime_ver, driver_ver,
                                 have_prop ? uint64_t(prop.totalGlobalMem) : 0,
                                 have_prop ? prop.multiProcessorCount : 0, have_prop));
        root.set("memory_budget", budget_json(rn.budget));
        root.set("verification", JsonValue::make_object());
        root.set("grouped_boundary_witness", JsonValue::make_object());
        root.set("benchmarks", JsonValue::make_object());
        root.set("checks", JsonValue::make_object());
        root.set("overall_status", JsonValue::make_string("not_run"));
        root.set("overall_reason", JsonValue::make_string(device_error_note));
        std::string werr;
        emit_receipt(opt, root, werr);
        std::fprintf(stderr, "ERROR: %s\n", device_error_note.c_str());
        return 2;
    }
    // Device init.
    std::string err;
    Device& dev = rn.dev;
    dev.prop = prop;
    dev.runtime_ver = runtime_ver;
    dev.driver_ver = driver_ver;
    if (!hip_ok(hipMalloc(&dev.d_err, 4), "hipMalloc d_err", err)) {
        std::fprintf(stderr, "ERROR: device init failed: %s\n", err.c_str());
        return 5;
    }
    (void)hipMemset(dev.d_err, 0, 4);
    dev.ctx = hm_context{nullptr, dev.d_err};
    std::error_code ec;
    std::filesystem::create_directories(opt.evidence_dir, ec);
    if (ec) {
        std::fprintf(stderr, "ERROR: cannot create evidence dir %s: %s\n", opt.evidence_dir.c_str(),
                     ec.message().c_str());
        return 5;
    }
    // Generate + upload weight fixtures.
    rn.weights = make_host_weights(g, true);
    if (!upload_weights(dev, g, rn.weights, err)) {
        std::fprintf(stderr, "ERROR: weight upload failed: %s\n", err.c_str());
        return 5;
    }

    // Root receipt.
    JsonValue root = JsonValue::make_object();
    root.set("schema", JsonValue::make_string(kSchema));
    root.set("runner", runner_json(opt, g));
    root.set("provenance", provenance_json(rn, "ok", prop.gcnArchName, prop.name, runtime_ver,
                                           driver_ver, uint64_t(prop.totalGlobalMem),
                                           prop.multiProcessorCount, true));
    root.set("memory_budget", budget_json(rn.budget));

    JsonValue verification = JsonValue::make_object();
    JsonValue scratch_contract = run_scratch_contract(g);
    bool scratch_ok = true;
    if (const JsonValue* st = scratch_contract.get("status"))
        scratch_ok = st->type == JsonValue::Type::String && st->str == "pass";
    verification.set("scratch_contract", std::move(scratch_contract));

    bool any_hip_error = false, any_parity_fail = false, any_incomplete = false;
    bool router_all = true, schedule_all = true, wide_m1_all = true, dedup_all = true;
    bool partial_mid_all = true, rejections_all = true, witness_all = false;
    bool stopped = false;
    std::string stop_reason;
    MismatchRecord mismatch;
    std::string mismatch_routing, mismatch_format;
    uint32_t mismatch_m = 0;

    // Rejections first (no fixture dependency; uses uniform M=8 router fixture).
    RouterFixture rej_fixture = make_router_fixture(g, 8, "uniform");
    JsonValue rejections = run_rejections(dev, g, rn.weights, rej_fixture);
    if (const JsonValue* st = rejections.get("status"))
        rejections_all = st->type == JsonValue::Type::String && st->str == "pass";
    verification.set("rejections", std::move(rejections));

    JsonValue witness = JsonValue::make_object();
    witness.set("present", JsonValue::make_bool(false));
    witness.set("m", JsonValue::make_uint(65));
    witness.set("status", JsonValue::make_string("not_run"));
    witness.set("ran", JsonValue::make_bool(false));

    // Per-M verification.
    for (uint32_t m : opt.m_values) {
        JsonValue vm = JsonValue::make_object();
        vm.set("m", JsonValue::make_uint(m));
        if (m == 1) {
            bool m1_ok = true;
            bool m1_hip = false;
            // Wide must reject M=1 fail-closed (scratch query 0, both entry points).
            JsonValue wr = JsonValue::make_object();
            uint64_t sb = hm_moe_decode_dedup_wide_scratch_bytes(1, g.k, g.hidden, g.experts, g.topk);
            hm_moe_dedup dummy{};
            dummy.m = 1;
            dummy.k = g.k;
            dummy.hidden = g.hidden;
            dummy.experts = g.experts;
            dummy.topk = g.topk;
            dummy.scratch_bytes = 4096;
            (void)hipMemset(dev.d_err, 0, 4);
            hm_status_t st1 = hm_moe_decode_dedup_wide(dev.ctx, dummy);
            hm_status_t st2 = hm_moe_decode_dedup_wide_u2(dev.ctx, hm_moe_dedup_u2{dummy, dev.d_expert_u2});
            uint32_t de = 0;
            (void)hipMemcpy(&de, dev.d_err, 4, hipMemcpyDeviceToHost);
            bool wr_ok = (sb == 0 && st1 == HM_INVALID_ARGUMENT && st2 == HM_INVALID_ARGUMENT && de == 0);
            wr.set("scratch_bytes", JsonValue::make_uint(sb));
            wr.set("launch_status", JsonValue::make_string(hm_status_name(int(st1))));
            wr.set("launch_status_u2", JsonValue::make_string(hm_status_name(int(st2))));
            wr.set("device_error", JsonValue::make_uint(de));
            wr.set("passed", JsonValue::make_bool(wr_ok));
            vm.set("wide_rejects_m1", std::move(wr));
            if (!wr_ok) m1_ok = false;
            JsonValue routing = JsonValue::make_object();
            for (const auto& rname : routing_modes()) {
                JsonValue rj = JsonValue::make_object();
                if (!m1_ok || stopped) {
                    rj.set("router", JsonValue::make_object());
                    rj.set("formats", JsonValue::make_object());
                    routing.set(rname, std::move(rj));
                    continue;
                }
                Case c;
                std::string aerr;
                if (!alloc_case(dev, g, rn.weights, 1, rname, true, false, c, aerr)) {
                    any_hip_error = true;
                    m1_ok = false;
                    m1_hip = true;
                    free_case(c);
                    break;
                }
                RouterCheck rc = verify_router(dev, c);
                rj.set("router", router_json(rc, 1));
                if (!rc.ok) {
                    m1_ok = false;
                    if (!router_all) {}
                    router_all = false;
                    if (!mismatch.present) {
                        mismatch.present = true;
                        mismatch.buffer = "router";
                        mismatch.detail = rc.first_mismatch ? dump_json(*rc.first_mismatch, 0) : "router check failed";
                    }
                }
                JsonValue formats = JsonValue::make_object();
                for (const auto& fname : format_names()) {
                    bool u2 = (fname == "u2_routed_raw_shared" ||
                               fname == "u2_routed_raw_fp8_shared");
                    JsonValue fj = JsonValue::make_object();
                    fj.set("format", JsonValue::make_string(fname));
                    fj.set("status", JsonValue::make_string("not_run"));
                    if (!m1_ok) {
                        formats.set(fname, std::move(fj));
                        continue;
                    }
                    RunOutcome m1r = run_m1_serial(dev, c, u2, c.d_y_m1, c.d_m1_groups);
                    DedupRun dr = run_dedup_chunks(dev, c, u2);
                    if (!m1r.ok || !dr.ok) {
                        any_hip_error = true;
                        m1_ok = false;
                        m1_hip = true;
                        fj.set("m1_reference", run_outcome_json(m1r));
                        JsonValue dj = run_outcome_json(dr.first_bad);
                        dj.set("calls", JsonValue::make_uint(dr.chunks));
                        fj.set("dedup_reference", std::move(dj));
                        formats.set(fname, std::move(fj));
                        continue;
                    }
                    std::vector<float> y_m1(static_cast<size_t>(g.k));
                    std::vector<float> y_dedup(static_cast<size_t>(g.k));
                    (void)hipMemcpy(y_m1.data(), c.d_y_m1, g.k * 4, hipMemcpyDeviceToHost);
                    (void)hipMemcpy(y_dedup.data(), c.d_y_dedup, g.k * 4, hipMemcpyDeviceToHost);
                    std::vector<uint8_t> ref_groups(c.m1_groups_row_bytes);
                    (void)hipMemcpy(ref_groups.data(), c.d_m1_groups, c.m1_groups_row_bytes,
                              hipMemcpyDeviceToHost);
                    std::vector<std::vector<uint8_t>> refs(1);
                    refs[0] = ref_groups;
                    BitCompare out = compare_f32_rows(y_m1.data(), y_dedup.data(), 1, g.k);
                    BitCompare mid = compare_mid_vs_ref(dr.mid.data(), refs, g, 1);
                    BitCompare inp = compare_input_vs_ref(dr.input.data(), refs, g, 1);
                    std::vector<uint16_t> part(7 * size_t(g.k));
                    std::memcpy(part.data(), dr.partial.data(), part.size() * 2);
                    BitCompare comp = compose_partials_check(part.data(), c.router.order.data(),
                                                             y_m1.data(), 1, g.k);
                    bool ok = out.mismatch_total == 0 && mid.mismatch_total == 0 &&
                              inp.mismatch_total == 0 && comp.mismatch_total == 0;
                    JsonValue mv = JsonValue::make_object();
                    mv.set("status", JsonValue::make_string(ok ? "pass" : "fail"));
                    mv.set("output_mismatch_total", JsonValue::make_uint(out.mismatch_total));
                    mv.set("output_elements", JsonValue::make_uint(g.k));
                    mv.set("mid_mismatch_total", JsonValue::make_uint(mid.mismatch_total));
                    mv.set("mid_bytes", JsonValue::make_uint(7ull * g.hblocks() * kGroupBytes));
                    mv.set("input_mismatch_total", JsonValue::make_uint(inp.mismatch_total));
                    mv.set("input_bytes", JsonValue::make_uint(1ull * g.kblocks() * kGroupBytes));
                    mv.set("partial_compose_mismatch_total", JsonValue::make_uint(comp.mismatch_total));
                    mv.set("partial_elements", JsonValue::make_uint(7ull * g.k));
                    BitCompare first_fail = out;
                    std::string fb = "output";
                    if (out.mismatch_total == 0 && mid.mismatch_total) {
                        first_fail = mid;
                        fb = "mid";
                    }
                    if (out.mismatch_total == 0 && mid.mismatch_total == 0 && inp.mismatch_total) {
                        first_fail = inp;
                        fb = "input";
                    }
                    if (out.mismatch_total == 0 && mid.mismatch_total == 0 &&
                        inp.mismatch_total == 0 && comp.mismatch_total) {
                        first_fail = comp;
                        fb = "partial_compose";
                    }
                    mv.set("first_mismatch", first_mismatch_json(first_fail, fb));
                    if (!ok) {
                        m1_ok = false;
                        dedup_all = false;
                        partial_mid_all = false;
                        wide_m1_all = false;
                        if (fb == "output")
                            set_mismatch(mismatch, fb, first_fail,
                                         reinterpret_cast<const uint8_t*>(y_dedup.data()),
                                         y_dedup.size() * 4, 4);
                        else if (fb == "mid")
                            set_mismatch(mismatch, fb, first_fail, dr.mid.data(), dr.mid.size(), 1);
                        else if (fb == "input")
                            set_mismatch(mismatch, fb, first_fail, dr.input.data(), dr.input.size(), 1);
                        else
                            set_mismatch(mismatch, fb, first_fail,
                                         reinterpret_cast<const uint8_t*>(y_m1.data()),
                                         y_m1.size() * 4, 4);
                        mismatch_m = 1;
                        mismatch_routing = rname;
                        mismatch_format = fname;
                    }
                    fj.set("status", JsonValue::make_string(ok ? "pass" : "fail"));
                    fj.set("input_sha256", JsonValue::make_string(
                        sha256_hex(reinterpret_cast<const uint8_t*>(c.host_x.data()),
                                   c.host_x.size() * 2)));
                    JsonValue m1j = run_outcome_json(m1r);
                    m1j.set("calls", JsonValue::make_uint(1));
                    fj.set("m1_reference", m1j);
                    JsonValue dj = run_outcome_json(RunOutcome{0, 0, 0, "", true});
                    dj.set("calls", JsonValue::make_uint(dr.chunks));
                    fj.set("dedup_reference", std::move(dj));
                    fj.set("m1_reference_vs_dedup", std::move(mv));
                    JsonValue outs = JsonValue::make_object();
                    outs.set("m1_sha256", JsonValue::make_string(
                        sha256_hex(reinterpret_cast<const uint8_t*>(y_m1.data()), g.k * 4)));
                    outs.set("dedup_sha256", JsonValue::make_string(
                        sha256_hex(reinterpret_cast<const uint8_t*>(y_dedup.data()), g.k * 4)));
                    fj.set("outputs", std::move(outs));
                    formats.set(fname, std::move(fj));
                }
                rj.set("formats", std::move(formats));
                routing.set(rname, std::move(rj));
                free_case(c);
                if (!m1_ok) break;
            }
            vm.set("routing", std::move(routing));
            vm.set("status", JsonValue::make_string(
                m1_ok ? "pass" : (m1_hip ? "hip_error" : (stopped ? "not_run" : "parity_fail"))));
            if (!m1_ok) {
                if (!m1_hip) any_parity_fail = true;
                stopped = true;
                stop_reason = m1_hip ? "HIP/device error at M=1" : "M=1 verification failed";
            }
            verification.set("M_1", std::move(vm));
            if (m1_ok) write_sidecar(verification, 1, g, opt.evidence_dir, any_incomplete);
            continue;
        }
        // M >= 2.
        bool m_ok = true;
        JsonValue routing = JsonValue::make_object();
        std::vector<float> raw_uniform_y; // for U2-vs-raw difference check
        for (const auto& rname : routing_modes()) {
            JsonValue rj = JsonValue::make_object();
            if (stopped) {
                rj.set("router", JsonValue::make_object());
                rj.set("formats", JsonValue::make_object());
                routing.set(rname, std::move(rj));
                continue;
            }
            Case c;
            std::string aerr;
            bool need_dedup = true, need_grouped = (m >= 65);
            if (!alloc_case(dev, g, rn.weights, m, rname, need_dedup, need_grouped, c, aerr)) {
                any_hip_error = true;
                m_ok = false;
                free_case(c);
                break;
            }
            RouterCheck rc = verify_router(dev, c);
            rj.set("router", router_json(rc, m));
            if (!rc.ok) {
                m_ok = false;
                router_all = false;
                any_parity_fail = true;
                stopped = true;
                stop_reason = "router bits mismatch at M=" + std::to_string(m);
                if (!mismatch.present) {
                    mismatch.present = true;
                    mismatch.buffer = "router";
                    mismatch.detail = rc.first_mismatch ? dump_json(*rc.first_mismatch, 0) : "router mismatch";
                }
                mismatch_m = m;
                mismatch_routing = rname;
                mismatch_format = "";
            }
            JsonValue formats = JsonValue::make_object();
            bool have_raw_y = false;
            std::vector<float> raw_y;
            for (const auto& fname : format_names()) {
                if (stopped) {
                    JsonValue fj = JsonValue::make_object();
                    fj.set("format", JsonValue::make_string(fname));
                    fj.set("status", JsonValue::make_string("not_run"));
                    formats.set(fname, std::move(fj));
                    continue;
                }
                bool u2 = (fname == "u2_routed_raw_fp8_shared");
                JsonValue fj = JsonValue::make_object();
                fj.set("format", JsonValue::make_string(fname));
                uint64_t query = hm_moe_decode_dedup_wide_scratch_bytes(m, g.k, g.hidden, g.experts, g.topk);
                uint64_t formula = wide_scratch_formula(m, g.k, g.hidden, g.experts, g.topk);
                fj.set("scratch_bytes", JsonValue::make_uint(query));
                fj.set("input_sha256", JsonValue::make_string(
                    sha256_hex(reinterpret_cast<const uint8_t*>(c.host_x.data()),
                               c.host_x.size() * 2)));
                // Wide run.
                RunOutcome wide_run = run_wide(dev, c, u2, c.d_wide_scratch, c.wide_scratch_alloc,
                                               c.d_y_wide);
                if (!wide_run.ok) {
                    any_hip_error = true;
                    m_ok = false;
                    fj.set("status", JsonValue::make_string("hip_error"));
                    fj.set("wide", run_outcome_json(wide_run));
                    formats.set(fname, std::move(fj));
                    continue;
                }
                // Copy back wide scratch + y.
                std::vector<uint8_t> wscratch(static_cast<size_t>(query));
                (void)hipMemcpy(wscratch.data(), c.d_wide_scratch, size_t(query), hipMemcpyDeviceToHost);
                std::vector<float> y_wide(static_cast<size_t>(m) * g.k);
                (void)hipMemcpy(y_wide.data(), c.d_y_wide, y_wide.size() * 4, hipMemcpyDeviceToHost);
                WideSchedule ws = parse_wide_schedule(wscratch.data(), wscratch.size(), g, m);
                ScheduleCheck sc = validate_wide_schedule(ws, g, m, c.host_ids);
                JsonValue sj = JsonValue::make_object();
                sj.set("status", JsonValue::make_string(sc.ok ? "pass" : "fail"));
                sj.set("jobs_total", JsonValue::make_uint(ws.jobs_total));
                sj.set("expected_jobs_total", JsonValue::make_uint(m * kTopK));
                sj.set("slab_count", JsonValue::make_uint(ws.count));
                sj.set("expected_slab_count", JsonValue::make_uint(sc.expected_slab_count));
                sj.set("max_slab_count", JsonValue::make_uint(sc.max_slab_count));
                sj.set("min_slab_count", JsonValue::make_uint(sc.min_slab_count));
                sj.set("max_expert_slabs", JsonValue::make_uint(sc.max_expert_slabs));
                sj.set("slab_count_le_438", JsonValue::make_bool(sc.slab_count_le_438_ok));
                sj.set("order_matches", JsonValue::make_bool(sc.order_ok));
                sj.set("counts_match", JsonValue::make_bool(sc.counts_ok));
                sj.set("jobs_cover", JsonValue::make_bool(sc.jobs_cover_ok));
                sj.set("jobs_ascending", JsonValue::make_bool(sc.jobs_ascending_ok));
                sj.set("slabs_cover", JsonValue::make_bool(sc.slabs_cover_ok));
                sj.set("slabs_le_64", JsonValue::make_bool(sc.slabs_le_64_ok));
                sj.set("no_dummy_rows", JsonValue::make_bool(sc.no_dummy_rows_ok));
                sj.set("live_rows", JsonValue::make_bool(sc.live_rows_ok));
                sj.set("error", JsonValue::make_string(sc.error));
                JsonValue ec_arr = JsonValue::make_array();
                for (uint32_t cval : sc.expert_counts) ec_arr.push(JsonValue::make_uint(cval));
                sj.set("expert_counts", std::move(ec_arr));
                fj.set("schedule", std::move(sj));
                if (!sc.ok || query != formula) {
                    m_ok = false;
                    schedule_all = false;
                    any_parity_fail = true;
                    stopped = true;
                    stop_reason = "schedule invariant failure at M=" + std::to_string(m);
                    if (!mismatch.present) {
                        mismatch.present = true;
                        mismatch.buffer = "schedule";
                        mismatch.detail = sc.ok ? "scratch formula mismatch" : sc.error;
                    }
                    mismatch_m = m;
                    mismatch_routing = rname;
                    mismatch_format = fname;
                    fj.set("status", JsonValue::make_string("parity_fail"));
                    fj.set("wide", run_outcome_json(wide_run));
                    formats.set(fname, std::move(fj));
                    continue;
                }
                // Reference m1 serial + dedup chunks.
                RunOutcome m1r = run_m1_serial(dev, c, u2, c.d_y_m1, c.d_m1_groups);
                DedupRun dr = run_dedup_chunks(dev, c, u2);
                if (!m1r.ok || !dr.ok) {
                    any_hip_error = true;
                    m_ok = false;
                    fj.set("status", JsonValue::make_string("hip_error"));
                    fj.set("wide", run_outcome_json(wide_run));
                    fj.set("m1_reference", run_outcome_json(m1r));
                    JsonValue dj = run_outcome_json(dr.first_bad);
                    dj.set("calls", JsonValue::make_uint(dr.chunks));
                    fj.set("dedup_reference", std::move(dj));
                    formats.set(fname, std::move(fj));
                    continue;
                }
                std::vector<float> y_m1(static_cast<size_t>(m) * g.k);
                (void)hipMemcpy(y_m1.data(), c.d_y_m1, y_m1.size() * 4, hipMemcpyDeviceToHost);
                std::vector<float> y_dedup(static_cast<size_t>(m) * g.k);
                (void)hipMemcpy(y_dedup.data(), c.d_y_dedup, y_dedup.size() * 4, hipMemcpyDeviceToHost);
                // Reference groups per row.
                std::vector<std::vector<uint8_t>> ref_groups(m);
                for (uint32_t r = 0; r < m; ++r) {
                    ref_groups[r].resize(c.m1_groups_row_bytes);
                    (void)hipMemcpy(ref_groups[r].data(),
                              c.d_m1_groups + size_t(r) * c.m1_groups_row_bytes,
                              c.m1_groups_row_bytes, hipMemcpyDeviceToHost);
                }
                // Parse wide partial/mid/input from scratch.
                const uint8_t* wpartial = wscratch.data() + kWideScheduleBytes;
                size_t partial_bytes = size_t(7 * m) * g.k * 2;
                const uint8_t* wmid = wpartial + partial_bytes;
                size_t mid_bytes = size_t(7 * m) * g.hblocks() * kGroupBytes;
                const uint8_t* winput = wmid + mid_bytes;
                size_t input_bytes = size_t(m) * g.kblocks() * kGroupBytes;
                std::vector<uint16_t> wp(static_cast<size_t>(7 * m) * g.k), dp(static_cast<size_t>(7 * m) * g.k);
                std::memcpy(wp.data(), wpartial, partial_bytes);
                std::memcpy(dp.data(), dr.partial.data(), partial_bytes);
                // Comparisons.
                FormatParity fp;
                fp.wide_m1_output = compare_f32_rows(y_wide.data(), y_m1.data(), m, g.k);
                fp.wide_m1_mid = compare_mid_vs_ref(wmid, ref_groups, g, m);
                fp.wide_m1_input = compare_input_vs_ref(winput, ref_groups, g, m);
                fp.wide_m1_partial = compare_u16_vectors(wp, dp);
                fp.wide_m1_compose = compose_partials_check(wp.data(), c.router.order.data(),
                                                            y_m1.data(), m, g.k);
                fp.dedup_m1_output = compare_f32_rows(y_dedup.data(), y_m1.data(), m, g.k);
                fp.dedup_m1_mid = compare_mid_vs_ref(dr.mid.data(), ref_groups, g, m);
                fp.dedup_m1_input = compare_input_vs_ref(dr.input.data(), ref_groups, g, m);
                fp.dedup_m1_compose = compose_partials_check(dp.data(), c.router.order.data(),
                                                             y_m1.data(), m, g.k);
                fp.wide_dedup_output = compare_f32_rows(y_wide.data(), y_dedup.data(), m, g.k);
                fp.wide_dedup_mid = compare_bytes(wmid, dr.mid.data(), mid_bytes);
                fp.wide_dedup_input = compare_bytes(winput, dr.input.data(), input_bytes);
                fp.wide_dedup_partial = compare_u16_vectors(wp, dp);
                bool ok = fp.wide_m1_output.mismatch_total == 0 &&
                          fp.wide_m1_mid.mismatch_total == 0 &&
                          fp.wide_m1_input.mismatch_total == 0 &&
                          fp.wide_m1_partial.mismatch_total == 0 &&
                          fp.wide_m1_compose.mismatch_total == 0 &&
                          fp.dedup_m1_output.mismatch_total == 0 &&
                          fp.dedup_m1_mid.mismatch_total == 0 &&
                          fp.dedup_m1_input.mismatch_total == 0 &&
                          fp.dedup_m1_compose.mismatch_total == 0 &&
                          fp.wide_dedup_output.mismatch_total == 0 &&
                          fp.wide_dedup_mid.mismatch_total == 0 &&
                          fp.wide_dedup_input.mismatch_total == 0 &&
                          fp.wide_dedup_partial.mismatch_total == 0;
                // Build JSON for wide_vs_m1.
                auto wm_json = [&]() {
                    JsonValue j = JsonValue::make_object();
                    j.set("status", JsonValue::make_string(
                        (fp.wide_m1_output.mismatch_total == 0 &&
                         fp.wide_m1_mid.mismatch_total == 0 &&
                         fp.wide_m1_input.mismatch_total == 0 &&
                         fp.wide_m1_partial.mismatch_total == 0 &&
                         fp.wide_m1_compose.mismatch_total == 0)
                            ? "pass" : "fail"));
                    j.set("output_mismatch_total", JsonValue::make_uint(fp.wide_m1_output.mismatch_total));
                    j.set("output_elements", JsonValue::make_uint(uint64_t(m) * g.k));
                    j.set("rows_checked", JsonValue::make_uint(m));
                    j.set("mid_mismatch_total", JsonValue::make_uint(fp.wide_m1_mid.mismatch_total));
                    j.set("mid_bytes", JsonValue::make_uint(mid_bytes));
                    j.set("input_mismatch_total", JsonValue::make_uint(fp.wide_m1_input.mismatch_total));
                    j.set("input_bytes", JsonValue::make_uint(input_bytes));
                    j.set("partial_mismatch_total", JsonValue::make_uint(fp.wide_m1_partial.mismatch_total));
                    j.set("partial_elements", JsonValue::make_uint(uint64_t(7) * m * g.k));
                    j.set("partial_compose_mismatch_total",
                          JsonValue::make_uint(fp.wide_m1_compose.mismatch_total));
                    const BitCompare* fc = &fp.wide_m1_output;
                    std::string fb = "output";
                    if (fc->mismatch_total == 0 && fp.wide_m1_mid.mismatch_total) { fc = &fp.wide_m1_mid; fb = "mid"; }
                    if (fc->mismatch_total == 0 && fp.wide_m1_input.mismatch_total) { fc = &fp.wide_m1_input; fb = "input"; }
                    if (fc->mismatch_total == 0 && fp.wide_m1_partial.mismatch_total) { fc = &fp.wide_m1_partial; fb = "partial"; }
                    if (fc->mismatch_total == 0 && fp.wide_m1_compose.mismatch_total) { fc = &fp.wide_m1_compose; fb = "partial_compose"; }
                    j.set("first_mismatch", first_mismatch_json(*fc, fb));
                    return j;
                };
                auto dm_json = [&]() {
                    JsonValue j = JsonValue::make_object();
                    j.set("status", JsonValue::make_string(
                        (fp.dedup_m1_output.mismatch_total == 0 &&
                         fp.dedup_m1_mid.mismatch_total == 0 &&
                         fp.dedup_m1_input.mismatch_total == 0 &&
                         fp.dedup_m1_compose.mismatch_total == 0)
                            ? "pass" : "fail"));
                    j.set("output_mismatch_total", JsonValue::make_uint(fp.dedup_m1_output.mismatch_total));
                    j.set("mid_mismatch_total", JsonValue::make_uint(fp.dedup_m1_mid.mismatch_total));
                    j.set("input_mismatch_total", JsonValue::make_uint(fp.dedup_m1_input.mismatch_total));
                    j.set("partial_compose_mismatch_total",
                          JsonValue::make_uint(fp.dedup_m1_compose.mismatch_total));
                    const BitCompare* fc = &fp.dedup_m1_output;
                    std::string fb = "output";
                    if (fc->mismatch_total == 0 && fp.dedup_m1_mid.mismatch_total) { fc = &fp.dedup_m1_mid; fb = "mid"; }
                    if (fc->mismatch_total == 0 && fp.dedup_m1_input.mismatch_total) { fc = &fp.dedup_m1_input; fb = "input"; }
                    if (fc->mismatch_total == 0 && fp.dedup_m1_compose.mismatch_total) { fc = &fp.dedup_m1_compose; fb = "partial_compose"; }
                    j.set("first_mismatch", first_mismatch_json(*fc, fb));
                    return j;
                };
                auto wd_json = [&]() {
                    JsonValue j = JsonValue::make_object();
                    j.set("status", JsonValue::make_string(
                        (fp.wide_dedup_output.mismatch_total == 0 &&
                         fp.wide_dedup_mid.mismatch_total == 0 &&
                         fp.wide_dedup_input.mismatch_total == 0 &&
                         fp.wide_dedup_partial.mismatch_total == 0)
                            ? "pass" : "fail"));
                    j.set("output_mismatch_total", JsonValue::make_uint(fp.wide_dedup_output.mismatch_total));
                    j.set("mid_mismatch_total", JsonValue::make_uint(fp.wide_dedup_mid.mismatch_total));
                    j.set("input_mismatch_total", JsonValue::make_uint(fp.wide_dedup_input.mismatch_total));
                    j.set("partial_mismatch_total", JsonValue::make_uint(fp.wide_dedup_partial.mismatch_total));
                    const BitCompare* fc = &fp.wide_dedup_output;
                    std::string fb = "output";
                    if (fc->mismatch_total == 0 && fp.wide_dedup_mid.mismatch_total) { fc = &fp.wide_dedup_mid; fb = "mid"; }
                    if (fc->mismatch_total == 0 && fp.wide_dedup_input.mismatch_total) { fc = &fp.wide_dedup_input; fb = "input"; }
                    if (fc->mismatch_total == 0 && fp.wide_dedup_partial.mismatch_total) { fc = &fp.wide_dedup_partial; fb = "partial"; }
                    j.set("first_mismatch", first_mismatch_json(*fc, fb));
                    return j;
                };
                fj.set("wide", run_outcome_json(wide_run));
                JsonValue m1j = run_outcome_json(m1r);
                m1j.set("calls", JsonValue::make_uint(m));
                fj.set("m1_reference", m1j);
                JsonValue dj = run_outcome_json(RunOutcome{0, 0, 0, "", true});
                dj.set("calls", JsonValue::make_uint(dr.chunks));
                fj.set("dedup_reference", std::move(dj));
                fj.set("wide_vs_m1", wm_json());
                fj.set("dedup_vs_m1", dm_json());
                fj.set("wide_vs_dedup", wd_json());
                if (u2) {
                    bool differs = have_raw_y && compare_f32_rows(y_wide.data(), raw_y.data(), m, g.k).mismatch_total > 0;
                    fj.set("u2_differs_from_raw", JsonValue::make_bool(differs));
                } else {
                    fj.set("u2_differs_from_raw", JsonValue::make_null());
                    raw_y = y_wide;
                    have_raw_y = true;
                }
                JsonValue outs = JsonValue::make_object();
                outs.set("wide_sha256", JsonValue::make_string(
                    sha256_hex(reinterpret_cast<const uint8_t*>(y_wide.data()), y_wide.size() * 4)));
                outs.set("m1_sha256", JsonValue::make_string(
                    sha256_hex(reinterpret_cast<const uint8_t*>(y_m1.data()), y_m1.size() * 4)));
                outs.set("dedup_sha256", JsonValue::make_string(
                    sha256_hex(reinterpret_cast<const uint8_t*>(y_dedup.data()), y_dedup.size() * 4)));
                outs.set("wide_mid_sha256", JsonValue::make_string(sha256_hex(wmid, mid_bytes)));
                outs.set("wide_input_sha256", JsonValue::make_string(sha256_hex(winput, input_bytes)));
                outs.set("wide_partial_sha256", JsonValue::make_string(sha256_hex(wpartial, partial_bytes)));
                fj.set("outputs", std::move(outs));
                fj.set("status", JsonValue::make_string(ok ? "pass" : "parity_fail"));
                if (!ok) {
                    m_ok = false;
                    any_parity_fail = true;
                    if (!fp.wide_m1_output.mismatch_total || !fp.wide_m1_mid.mismatch_total ||
                        !fp.wide_m1_input.mismatch_total || !fp.wide_m1_partial.mismatch_total ||
                        !fp.wide_m1_compose.mismatch_total) {
                        wide_m1_all = false;
                        partial_mid_all = false;
                        const BitCompare* fc = &fp.wide_m1_output;
                        std::string fb = "output";
                        const uint8_t* fdata = reinterpret_cast<const uint8_t*>(y_wide.data());
                        size_t flen = y_wide.size() * 4;
                        size_t felem = 4;
                        if (fp.wide_m1_output.mismatch_total == 0 && fp.wide_m1_mid.mismatch_total) {
                            fc = &fp.wide_m1_mid; fb = "mid"; fdata = wmid; flen = mid_bytes; felem = 1;
                        } else if (fp.wide_m1_output.mismatch_total == 0 && fp.wide_m1_input.mismatch_total) {
                            fc = &fp.wide_m1_input; fb = "input"; fdata = winput; flen = input_bytes; felem = 1;
                        } else if (fp.wide_m1_output.mismatch_total == 0 && fp.wide_m1_partial.mismatch_total) {
                            fc = &fp.wide_m1_partial; fb = "partial";
                            fdata = reinterpret_cast<const uint8_t*>(wp.data());
                            flen = partial_bytes; felem = 2;
                        } else if (fp.wide_m1_output.mismatch_total == 0) {
                            fc = &fp.wide_m1_compose; fb = "partial_compose";
                            fdata = reinterpret_cast<const uint8_t*>(y_m1.data());
                            flen = y_m1.size() * 4; felem = 4;
                        }
                        set_mismatch(mismatch, "wide_vs_m1:" + fb, *fc, fdata, flen, felem);
                    }
                    if (fp.dedup_m1_output.mismatch_total || fp.dedup_m1_mid.mismatch_total ||
                        fp.dedup_m1_input.mismatch_total || fp.dedup_m1_compose.mismatch_total) {
                        dedup_all = false;
                        partial_mid_all = false;
                    }
                    if (!mismatch.present) {
                        mismatch.present = true;
                        mismatch.buffer = "wide_vs_m1";
                        mismatch.detail = fp.wide_m1_output.first_detail;
                    }
                    mismatch_m = m;
                    mismatch_routing = rname;
                    mismatch_format = fname;
                    stopped = true;
                    stop_reason = "bitwise parity mismatch at M=" + std::to_string(m) + " " + rname +
                                   " " + fname;
                    formats.set(fname, std::move(fj));
                    continue;
                }
                // Grouped boundary reference for M >= 65 (never a parity failure).
                if (m >= 65) {
                    RunOutcome gr = run_grouped(dev, c, u2);
                    if (!gr.ok) {
                        any_hip_error = true;
                        m_ok = false;
                        fj.set("grouped_boundary", run_outcome_json(gr));
                        formats.set(fname, std::move(fj));
                        continue;
                    }
                    std::vector<float> y_grp(static_cast<size_t>(m) * g.k);
                    (void)hipMemcpy(y_grp.data(), c.d_y_grouped, y_grp.size() * 4, hipMemcpyDeviceToHost);
                    BitCompare gvm1 = compare_f32_rows(y_grp.data(), y_m1.data(), m, g.k);
                    BitCompare gvw = compare_f32_rows(y_grp.data(), y_wide.data(), m, g.k);
                    uint32_t rows_diff = 0;
                    for (uint32_t r = 0; r < m; ++r) {
                        bool diff = false;
                        for (uint32_t col = 0; col < g.k; ++col) {
                            uint32_t a, b;
                            std::memcpy(&a, &y_grp[size_t(r) * g.k + col], 4);
                            std::memcpy(&b, &y_m1[size_t(r) * g.k + col], 4);
                            if (a != b) { diff = true; break; }
                        }
                        if (diff) rows_diff++;
                    }
                    std::string gsha = sha256_hex(reinterpret_cast<const uint8_t*>(y_grp.data()), y_grp.size() * 4);
                    std::string msha = sha256_hex(reinterpret_cast<const uint8_t*>(y_m1.data()), y_m1.size() * 4);
                    std::string wsha = sha256_hex(reinterpret_cast<const uint8_t*>(y_wide.data()), y_wide.size() * 4);
                    JsonValue gb = grouped_boundary_json(m, gvm1, gvw, rows_diff, y_grp, y_m1, y_wide,
                                                         gsha, msha, wsha);
                    if (m == 65 && rname == "hot" && fname == "raw_fp8_shared") {
                        JsonValue w = gb;
                        w.set("present", JsonValue::make_bool(true));
                        w.set("geometry", JsonValue::make_string(g.name));
                        w.set("routing", JsonValue::make_string(rname));
                        w.set("format", JsonValue::make_string(fname));
                        w.set("divergence_observed",
                              JsonValue::make_bool(gvm1.mismatch_total > 0));
                        w.set("wide_vs_m1_mismatch_total", JsonValue::make_uint(0));
                        w.set("is_parity_failure", JsonValue::make_bool(false));
                        witness = std::move(w);
                    }
                    fj.set("grouped_boundary", std::move(gb));
                }
                formats.set(fname, std::move(fj));
                if (!ok) break;
            }
            rj.set("formats", std::move(formats));
            routing.set(rname, std::move(rj));
            free_case(c);
            if (!m_ok) break;
        }
        vm.set("routing", std::move(routing));
        vm.set("status", JsonValue::make_string(stopped ? (m_ok ? "not_run" : "parity_fail") : (m_ok ? "pass" : "hip_error")));
        verification.set("M_" + std::to_string(m), std::move(vm));
        if (m_ok && !stopped) write_sidecar(verification, m, g, opt.evidence_dir, any_incomplete);
        if (stopped) break;
    }
    verification.set("grouped_boundary_witness", std::move(witness));
    // If M=65 was not requested, witness is absent.
    const JsonValue* wit_final = verification.get("grouped_boundary_witness");
    bool wit_present = wit_final && wit_final->type == JsonValue::Type::Object;
    if (wit_present) {
        const JsonValue* pres = wit_final->get("present");
        const JsonValue* div = wit_final->get("divergence_observed");
        const JsonValue* wav = wit_final->get("wide_avoids_grouped");
        witness_all = pres && pres->type == JsonValue::Type::Bool && pres->b &&
                      div && div->type == JsonValue::Type::Bool && div->b &&
                      wav && wav->type == JsonValue::Type::Bool && wav->b;
    }
    // Move witness out of verification to top-level (keep only there).
    JsonValue witness_top = JsonValue::make_object();
    if (wit_final && wit_final->type == JsonValue::Type::Object) witness_top = *wit_final;
    // Remove from verification map by rebuilding without it is complex; instead
    // keep a copy under verification as well? The validator expects top-level.
    // Rebuild verification map keys excluding grouped_boundary_witness.
    JsonValue ver_clean = JsonValue::make_object();
    for (size_t i = 0; i < verification.obj_size(); ++i) {
        if (verification.obj_keys[i] == "grouped_boundary_witness") continue;
        ver_clean.set(verification.obj_keys[i], verification.obj_values[i]);
    }
    root.set("verification", std::move(ver_clean));
    root.set("grouped_boundary_witness", std::move(witness_top));

    // Benchmarks.
    JsonValue benchmarks = JsonValue::make_object();
    bool timings_ok = !opt.verify_only && !any_hip_error && !any_parity_fail && !stopped;
    if (timings_ok) {
        for (uint32_t m : opt.m_values) {
            std::vector<std::string> paths;
            if (m == 1) paths = {"m1_serial"};
            else if (m < 65) paths = {"wide", "m1_serial"};
            else paths = {"wide", "m1_serial", "grouped"};
            std::string serr;
            auto sched = make_round_schedule(opt.rounds, uint32_t(paths.size()), serr);
            ScheduleBalance bal = balance_schedule(sched, uint32_t(paths.size()));
            JsonValue bj = JsonValue::make_object();
            bj.set("m", JsonValue::make_uint(m));
            bj.set("warmup", JsonValue::make_uint(opt.warmup));
            bj.set("rounds", JsonValue::make_uint(opt.rounds));
            JsonValue pa = JsonValue::make_array();
            for (const auto& s : paths) pa.push(JsonValue::make_string(s));
            bj.set("paths", std::move(pa));
            bj.set("schedule", schedule_json(sched, paths));
            bj.set("schedule_balance", balance_json(bal, paths));
            bool bench_ok = true;
            std::string bench_err;
            bool bench_parity = false;
            Case c;
            std::string aerr;
            bool alloc_ok = alloc_case(dev, g, rn.weights, m, "uniform", true, m >= 65, c, aerr);
            if (!alloc_ok) {
                bench_ok = false;
                bench_err = aerr;
            }
            JsonValue samples_j = JsonValue::make_object();
            JsonValue stats_j = JsonValue::make_object();
            JsonValue bw_j = JsonValue::make_object();
            JsonValue ratios_j = JsonValue::make_object();
            std::map<std::string, std::vector<double>> kernel_vals, wall_vals;
            std::map<std::string, std::vector<double>> kernel_by_round, wall_by_round;
            std::map<std::string, std::string> path_sha;
            if (alloc_ok) {
                std::vector<uint32_t> path_idx;
                for (const auto& s : paths) path_idx.push_back(path_index_for(s));
                // Op lambda.
                auto run_op = [&](const std::string& pname) -> RunOutcome {
                    if (pname == "wide")
                        return run_wide(dev, c, false, c.d_wide_scratch, c.wide_scratch_alloc,
                                        c.d_y_wide);
                    if (pname == "m1_serial")
                        return run_m1_serial(dev, c, false, c.d_y_m1, c.d_m1_groups);
                    return run_grouped(dev, c, false);
                };
                auto y_ptr_for = [&](const std::string& pname) -> float* {
                    if (pname == "wide") return c.d_y_wide;
                    if (pname == "m1_serial") return c.d_y_m1;
                    return c.d_y_grouped;
                };
                // Warmup all paths before timing.
                for (const auto& pname : paths) {
                    for (uint32_t w = 0; w < opt.warmup && bench_ok; ++w) {
                        RunOutcome ro = run_op(pname);
                        if (!ro.ok) {
                            bench_ok = false;
                            bench_err = "warmup " + pname + ": " + ro.error;
                            if (ro.hip_error) any_hip_error = true;
                        }
                    }
                }
                // Timed rounds: op-only window between stream-ordered events.
                hipEvent_t ev_start = nullptr, ev_stop = nullptr;
                if (bench_ok) {
                    if (hipEventCreate(&ev_start) != hipSuccess || hipEventCreate(&ev_stop) != hipSuccess) {
                        bench_ok = false;
                        bench_err = "hipEventCreate failed";
                    }
                }
                auto enqueue_op = [&](const std::string& pname) -> hm_status_t {
                    if (pname == "wide")
                        return enqueue_wide(dev, c, false, c.d_wide_scratch, c.wide_scratch_alloc,
                                            c.d_y_wide);
                    if (pname == "m1_serial")
                        return enqueue_m1_serial(dev, c, false, c.d_y_m1, c.d_m1_groups);
                    return enqueue_grouped(dev, c, false);
                };
                std::map<std::string, JsonValue> per_path_samples;
                for (const auto& pname : paths)
                    per_path_samples[pname] = JsonValue::make_array();
                for (const auto& plan : sched) {
                    if (!bench_ok) break;
                    for (uint32_t pos = 0; pos < plan.order.size(); ++pos) {
                        const std::string& pname = paths[plan.order[pos]];
                        float* yptr = y_ptr_for(pname);
                        // prepare outside timed window: reset error + poison output.
                        (void)hipMemsetAsync(dev.d_err, 0, 4, 0);
                        (void)hipMemsetAsync(yptr, kPoisonByte, size_t(m) * g.k * 4, 0);
                        (void)hipEventRecord(ev_start, 0);
                        auto t0 = std::chrono::steady_clock::now();
                        hm_status_t st = enqueue_op(pname);
                        (void)hipEventRecord(ev_stop, 0);
                        auto t1 = std::chrono::steady_clock::now();
                        hipError_t sync_err = hipEventSynchronize(ev_stop);
                        auto t2 = std::chrono::steady_clock::now();
                        double wall_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
                        (void)t1;
                        float kernel_ms = 0.f;
                        if (sync_err == hipSuccess)
                            (void)hipEventElapsedTime(&kernel_ms, ev_start, ev_stop);
                        uint32_t de = 0;
                        hipError_t ce = hipMemcpy(&de, dev.d_err, 4, hipMemcpyDeviceToHost);
                        bool ok = (st == HM_OK) && (sync_err == hipSuccess) && (ce == hipSuccess) &&
                                  (de == 0) && std::isfinite(kernel_ms) && kernel_ms > 0.0f &&
                                  wall_ms > 0.0;
                        std::string err_s;
                        if (st != HM_OK) err_s = std::string("api=") + hm_status_name(int(st));
                        if (sync_err != hipSuccess) {
                            ok = false;
                            err_s += std::string(" hipEventSynchronize: ") + hipGetErrorString(sync_err);
                        }
                        if (ce != hipSuccess) {
                            ok = false;
                            err_s += " d_err_copy failed";
                        } else if (de != 0) {
                            ok = false;
                            err_s += " device_error=" + std::to_string(de);
                        }
                        if (!std::isfinite(kernel_ms) || kernel_ms <= 0.0f) {
                            ok = false;
                            err_s += " nonpositive_or_nonfinite_kernel_ms";
                        }
                        if (!ok) {
                            bench_ok = false;
                            bench_err = pname + " round " + std::to_string(plan.round) + ":" + err_s;
                            if (sync_err != hipSuccess || ce != hipSuccess) any_hip_error = true;
                        }
                        JsonValue sj = JsonValue::make_object();
                        sj.set("round", JsonValue::make_uint(plan.round));
                        sj.set("position", JsonValue::make_uint(pos));
                        sj.set("kernel_ms", JsonValue::make_number(double(kernel_ms)));
                        sj.set("wall_ms", JsonValue::make_number(wall_ms));
                        sj.set("ok", JsonValue::make_bool(ok));
                        sj.set("error", JsonValue::make_string(err_s));
                        per_path_samples[pname].push(std::move(sj));
                        if (ok) {
                            kernel_vals[pname].push_back(double(kernel_ms));
                            wall_vals[pname].push_back(wall_ms);
                            kernel_by_round[pname].push_back(double(kernel_ms));
                            wall_by_round[pname].push_back(wall_ms);
                        }
                    }
                }
                if (ev_start) (void)hipEventDestroy(ev_start);
                if (ev_stop) (void)hipEventDestroy(ev_stop);
                for (const auto& pname : paths) samples_j.set(pname, per_path_samples[pname]);
                // Output check after timing: poison each y, run once, hash, compare with verification.
                if (bench_ok) {
                    const JsonValue* ver_root = root.get("verification");
                    const JsonValue* vmj = ver_root ? ver_root->get("M_" + std::to_string(m)) : nullptr;
                    const JsonValue* rout = vmj ? vmj->get("routing") : nullptr;
                    const JsonValue* unif = rout ? rout->get("uniform") : nullptr;
                    const JsonValue* fmts = unif ? unif->get("formats") : nullptr;
                    const JsonValue* rawf = fmts ? fmts->get("raw_fp8_shared") : nullptr;
                    const JsonValue* outs = rawf ? rawf->get("outputs") : nullptr;
                    std::string exp_wide = "", exp_m1 = "", exp_grp = "";
                    if (outs) {
                        if (const JsonValue* x = outs->get(m == 1 ? "m1_sha256" : "wide_sha256"))
                            if (x->type == JsonValue::Type::String) exp_wide = x->str;
                        if (const JsonValue* x = outs->get("m1_sha256"))
                            if (x->type == JsonValue::Type::String) exp_m1 = x->str;
                    }
                    if (const JsonValue* gb = rawf ? rawf->get("grouped_boundary") : nullptr) {
                        if (const JsonValue* x = gb->get("grouped_output_sha256"))
                            if (x->type == JsonValue::Type::String) exp_grp = x->str;
                    }
                    std::string first_actual, first_expected;
                    for (const auto& pname : paths) {
                        float* yptr = y_ptr_for(pname);
                        (void)hipMemset(yptr, kPoisonByte, size_t(m) * g.k * 4);
                        RunOutcome ro = run_op(pname);
                        if (!ro.ok) {
                            bench_ok = false;
                            bench_err = "output check run " + pname + ": " + ro.error;
                            continue;
                        }
                        std::vector<float> yh(static_cast<size_t>(m) * g.k);
                        (void)hipMemcpy(yh.data(), yptr, yh.size() * 4, hipMemcpyDeviceToHost);
                        std::string sha = sha256_hex(reinterpret_cast<const uint8_t*>(yh.data()), yh.size() * 4);
                        path_sha[pname] = sha;
                        std::string exp = pname == "wide" ? exp_wide : (pname == "m1_serial" ? exp_m1 : exp_grp);
                        if (m == 1 && pname == "m1_serial") exp = exp_m1;
                        if (sha != exp) {
                            bench_ok = false;
                            bench_parity = true;
                            if (first_actual.empty()) {
                                first_actual = sha;
                                first_expected = exp;
                            }
                            bench_err = "output hash mismatch for " + pname;
                        }
                    }
                    JsonValue oc = JsonValue::make_object();
                    oc.set("expected_sha256", JsonValue::make_string(paths.size() == 1 ? exp_m1 : exp_wide));
                    oc.set("actual_sha256", JsonValue::make_string(
                        path_sha.empty() ? "" : path_sha.begin()->second));
                    oc.set("match", JsonValue::make_bool(bench_ok));
                    JsonValue per = JsonValue::make_object();
                    for (const auto& kv : path_sha) per.set(kv.first, JsonValue::make_string(kv.second));
                    oc.set("path_sha256", std::move(per));
                    oc.set("expected_path_sha256", JsonValue::make_object());
                    JsonValue* expp = oc.find_mut("expected_path_sha256");
                    for (const auto& pname : paths) {
                        std::string exp = pname == "wide" ? exp_wide : (pname == "m1_serial" ? exp_m1 : exp_grp);
                        expp->set(pname, JsonValue::make_string(exp));
                    }
                    if (bench_ok) oc.set("expected_sha256", JsonValue::make_string(
                        path_sha.begin()->second));
                    bj.set("output_check", std::move(oc));
                } else {
                    JsonValue oc = JsonValue::make_object();
                    oc.set("expected_sha256", JsonValue::make_string(""));
                    oc.set("actual_sha256", JsonValue::make_string(""));
                    oc.set("match", JsonValue::make_bool(false));
                    bj.set("output_check", std::move(oc));
                }
                // Stats, bandwidth, ratios.
                if (bench_ok) {
                    std::vector<uint32_t> expert_counts = make_csr(g, m, c.host_ids).counts;
                    for (const auto& pname : paths) {
                        JsonValue st = JsonValue::make_object();
                        Stats ks = compute_stats(kernel_vals[pname],
                                                 kBootstrapSeed ^ (uint64_t(m) << 8) ^
                                                     uint64_t(path_index_for(pname)),
                                                 opt.bootstrap);
                        Stats wls = compute_stats(wall_vals[pname],
                                                  kBootstrapSeed ^ (uint64_t(m) << 8) ^
                                                      uint64_t(path_index_for(pname)) ^ 0x55,
                                                  opt.bootstrap);
                        st.set("kernel_ms", stats_json(ks));
                        st.set("wall_ms", stats_json(wls));
                        stats_j.set(pname, std::move(st));
                        BandwidthModel bm = bandwidth_model(g, m, pname, expert_counts, c.host_ids, false);
                        JsonValue bw = JsonValue::make_object();
                        bw.set("weights_bytes", JsonValue::make_uint(bm.weights_bytes));
                        bw.set("x_bytes", JsonValue::make_uint(bm.x_bytes));
                        bw.set("y_bytes", JsonValue::make_uint(bm.y_bytes));
                        bw.set("total_bytes", JsonValue::make_uint(bm.total_bytes));
                        bw.set("median_gbps", JsonValue::make_number(gbps_from_bytes(bm.total_bytes, ks.median)));
                        bw.set("min_gbps", JsonValue::make_number(gbps_from_bytes(bm.total_bytes, ks.min)));
                        bw.set("max_gbps", JsonValue::make_number(gbps_from_bytes(bm.total_bytes, ks.max)));
                        bw_j.set(pname, std::move(bw));
                    }
                    // Ratios.
                    auto ratio_block = [&](const std::string& aname, const std::string& bname,
                                           const std::string& ab_key, const std::string& ba_key,
                                           const std::string& ab_med_key, const std::string& ba_med_key) {
                        JsonValue rb = JsonValue::make_object();
                        for (int metric = 0; metric < 2; ++metric) {
                            const auto& av = metric == 0 ? kernel_by_round[aname] : wall_by_round[aname];
                            const auto& bv = metric == 0 ? kernel_by_round[bname] : wall_by_round[bname];
                            std::vector<double> ab, ba;
                            paired_ratios(av, bv, ab);
                            paired_ratios(bv, av, ba);
                            const Stats& sa = metric == 0
                                ? compute_stats(kernel_vals[aname], kBootstrapSeed ^ uint64_t(m), opt.bootstrap)
                                : compute_stats(wall_vals[aname], kBootstrapSeed ^ uint64_t(m) ^ 1, opt.bootstrap);
                            const Stats& sb = metric == 0
                                ? compute_stats(kernel_vals[bname], kBootstrapSeed ^ uint64_t(m) ^ 2, opt.bootstrap)
                                : compute_stats(wall_vals[bname], kBootstrapSeed ^ uint64_t(m) ^ 3, opt.bootstrap);
                            JsonValue mj = JsonValue::make_object();
                            mj.set(ab_key, stats_json(compute_stats(ab, kBootstrapSeed ^ 0x11, opt.bootstrap)));
                            mj.set(ba_key, stats_json(compute_stats(ba, kBootstrapSeed ^ 0x22, opt.bootstrap)));
                            mj.set(ab_med_key, JsonValue::make_number(sa.median / sb.median));
                            mj.set(ba_med_key, JsonValue::make_number(sb.median / sa.median));
                            rb.set(metric == 0 ? "kernel_ms" : "wall_ms", std::move(mj));
                        }
                        return rb;
                    };
                    if (m >= 2) {
                        ratios_j.set("wide_vs_m1_serial",
                                     ratio_block("wide", "m1_serial", "paired_wide_over_m1",
                                                 "paired_m1_over_wide_speedup",
                                                 "ratio_of_medians_wide_over_m1",
                                                 "speedup_of_medians_m1_over_wide"));
                    }
                    if (m >= 65) {
                        ratios_j.set("wide_vs_grouped",
                                     ratio_block("wide", "grouped", "paired_wide_over_grouped",
                                                 "paired_grouped_over_wide_speedup",
                                                 "ratio_of_medians_wide_over_grouped",
                                                 "speedup_of_medians_grouped_over_wide"));
                        ratios_j.set("grouped_vs_m1_serial",
                                     ratio_block("grouped", "m1_serial", "paired_grouped_over_m1",
                                                 "paired_m1_over_grouped_speedup",
                                                 "ratio_of_medians_grouped_over_m1",
                                                 "speedup_of_medians_m1_over_grouped"));
                    }
                }
            }
            bj.set("samples", std::move(samples_j));
            bj.set("stats", std::move(stats_j));
            bj.set("bandwidth", std::move(bw_j));
            bj.set("ratios", std::move(ratios_j));
            std::string bstatus = bench_ok ? "measured_success"
                                           : (bench_parity ? "parity_fail"
                                                           : (any_hip_error ? "hip_error" : "incomplete"));
            bj.set("status", JsonValue::make_string(bstatus));
            bj.set("error", JsonValue::make_string(bench_err));
            if (!bench_ok) {
                timings_ok = false;
                if (bench_parity) any_parity_fail = true;
                else if (bstatus == "hip_error") any_hip_error = true;
                else any_incomplete = true;
            }
            benchmarks.set("M_" + std::to_string(m), std::move(bj));
            free_case(c);
            if (!bench_ok) break;
        }
    }
    root.set("benchmarks", std::move(benchmarks));

    // Checks summary.
    std::string cw = witness_all ? "pass" : (wit_present ? "incomplete" : "not_applicable");
    if (stopped) cw = "not_run";
    JsonValue checks = JsonValue::make_object();
    checks.set("router_bits_all", JsonValue::make_string(router_all ? "pass" : (stopped ? "fail" : "incomplete")));
    checks.set("schedule_invariants_all", JsonValue::make_string(schedule_all ? "pass" : "fail"));
    checks.set("wide_vs_m1_parity_all", JsonValue::make_string(wide_m1_all ? "pass" : "fail"));
    checks.set("installed_dedup_parity_all", JsonValue::make_string(dedup_all ? "pass" : "fail"));
    checks.set("partial_mid_parity_all", JsonValue::make_string(partial_mid_all ? "pass" : "fail"));
    checks.set("rejections_all", JsonValue::make_string(rejections_all ? "pass" : "fail"));
    checks.set("grouped_boundary_witness_all", JsonValue::make_string(cw));
    checks.set("timings_complete_all", JsonValue::make_string(
        opt.verify_only ? "not_run" : (timings_ok ? "pass" : "incomplete")));
    bool full_m = (opt.m_values == required_m_values());
    if (!full_m) any_incomplete = true;
    bool all_checks = router_all && schedule_all && wide_m1_all && dedup_all && partial_mid_all &&
                      rejections_all && scratch_ok && witness_all && timings_ok && !opt.verify_only &&
                      full_m;
    checks.set("all", JsonValue::make_string(all_checks ? "pass" : (any_parity_fail ? "fail" : "incomplete")));
    root.set("checks", std::move(checks));

    StatusFlags flags;
    flags.dry_run = false;
    flags.wrong_arch_or_usage = false;
    flags.hip_error = any_hip_error;
    flags.parity_fail = any_parity_fail || !scratch_ok || !rejections_all;
    flags.incomplete = any_incomplete || !all_checks;
    flags.verify_only = opt.verify_only;
    flags.bench_expected = !opt.verify_only;
    flags.timings_ok = timings_ok;
    OverallStatus overall = decide_overall(flags);
    std::string reason;
    if (overall == OverallStatus::MeasuredSuccess)
        reason = "all parity/router/schedule/rejection/witness checks passed and timings measured";
    else if (overall == OverallStatus::HipError)
        reason = "HIP/device error during verification or timing";
    else if (overall == OverallStatus::ParityFail)
        reason = stop_reason.empty() ? "parity/verification check failed" : stop_reason;
    else if (overall == OverallStatus::Incomplete)
        reason = opt.verify_only ? "verify_only: benchmark timings not run"
                                 : (!full_m ? "m-list is not the full required M set"
                                            : (wit_present && !witness_all
                                                   ? "grouped boundary witness missing or not divergent"
                                                   : "verification or timing incomplete"));
    else
        reason = "not_run";
    root.set("overall_status", JsonValue::make_string(status_name(overall)));
    root.set("overall_reason", JsonValue::make_string(reason));
    if (mismatch.present) {
        JsonValue fm = JsonValue::make_object();
        fm.set("m", JsonValue::make_uint(mismatch_m));
        fm.set("routing", JsonValue::make_string(mismatch_routing));
        fm.set("format", JsonValue::make_string(mismatch_format));
        fm.set("buffer", JsonValue::make_string(mismatch.buffer));
        fm.set("row", JsonValue::make_uint(mismatch.row));
        fm.set("col", JsonValue::make_uint(mismatch.col));
        fm.set("index", JsonValue::make_int(mismatch.index));
        fm.set("xor", JsonValue::make_string(hex32(mismatch.xor_val)));
        fm.set("bit", JsonValue::make_int(mismatch.bit));
        fm.set("detail", JsonValue::make_string(mismatch.detail));
        root.set("first_mismatch", std::move(fm));
        std::string werr;
        write_first_mismatch(opt.evidence_dir, mismatch, mismatch_m, g, mismatch_routing,
                             mismatch_format, werr);
    }
    std::string werr;
    if (emit_receipt(opt, root, werr)) {
        std::fprintf(stderr, "ERROR: %s\n", werr.c_str());
        return 1;
    }
    std::printf("OVERALL_STATUS %s (%s)\n", status_name(overall), reason.c_str());
    return exit_code_for(overall);
}

} // namespace halo46

int main(int argc, char** argv) { return halo46::run_main(argc, argv); }
