// Standalone gfx1151 dense persistent differential diagnostic.
//
// Links the same production device object (dense.o) and gates the actual
// dispatch against the fixed legacy prefill baseline bit-for-bit before
// timing. Modes: parity-only and interleaved ABBA/BAAB (>= 3 cycles) raw
// timings. Covers K=5120, actual/tail N and M (m=3975 and 4096), raw BF16 and
// HMZ3 compressed weight modes, contiguous row-major stride support, guards,
// and a strict <2.75 GiB device allocation cap.

#include <hip/hip_runtime.h>
#include "dense_persistent_model.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace dpd;

struct AllocStats {
    size_t live = 0;
    size_t peak = 0;
} g_alloc;

[[noreturn]] void die(const std::string &msg) {
    std::fprintf(stderr, "dense_persistent_diag: %s\n", msg.c_str());
    std::fputs("{\"correct\":false}\n", stdout);
    std::fflush(stdout);
    std::exit(1);
}

void require(bool cond, const std::string &msg) {
    if (!cond) die(msg);
}

void check_hip(hipError_t st, const char *where) {
    if (st == hipSuccess) return;
    die(std::string("HIP error at ") + where + ": " + hipGetErrorString(st));
}

void *tracked_alloc(size_t bytes) {
    if (!bytes) die("zero-size device allocation");
    if (g_alloc.live >= kMaxDeviceBytes || bytes >= kMaxDeviceBytes - g_alloc.live)
        die("device allocation would reach/exceed 2.75 GiB cap");
    void *p = nullptr;
    check_hip(hipMalloc(&p, bytes), "hipMalloc");
    g_alloc.live += bytes;
    g_alloc.peak = std::max(g_alloc.peak, g_alloc.live);
    return p;
}

void tracked_free(void *p, size_t bytes) {
    if (!p) return;
    check_hip(hipFree(p), "hipFree");
    g_alloc.live -= bytes;
}

template <class T> struct GuardedBuf {
    T *base = nullptr;
    T *ptr = nullptr;
    size_t cap_elems = 0;
    size_t alloc_bytes = 0;

    GuardedBuf() = default;
    GuardedBuf(const GuardedBuf &) = delete;
    GuardedBuf &operator=(const GuardedBuf &) = delete;
    ~GuardedBuf() { release(); }

    void allocate(size_t elems) {
        release();
        require(elems > 0u, "zero guarded allocation");
        require(elems <= (SIZE_MAX - 2u * kGuardElems), "guarded allocation overflow");
        cap_elems = elems;
        const size_t total = elems + 2u * kGuardElems;
        require(total <= SIZE_MAX / sizeof(T), "guarded allocation byte overflow");
        alloc_bytes = total * sizeof(T);
        base = static_cast<T *>(tracked_alloc(alloc_bytes));
        ptr = base + kGuardElems;
    }

    void release() {
        if (base) {
            tracked_free(base, alloc_bytes);
            base = nullptr;
            ptr = nullptr;
            cap_elems = 0;
            alloc_bytes = 0;
        }
    }

    void poison_guards(size_t used, hipStream_t stream) {
        require(used <= cap_elems, "guard range exceeds allocation");
        const size_t gbytes = kGuardElems * sizeof(T);
        check_hip(hipMemsetAsync(base, kGuardByte, gbytes, stream), "poison head guard");
        check_hip(hipMemsetAsync(ptr + used, kGuardByte, gbytes, stream), "poison tail guard");
    }

    void poison_valid(size_t used, hipStream_t stream) {
        require(used <= cap_elems, "valid poison exceeds allocation");
        const size_t bytes = (used + 2u * kGuardElems) * sizeof(T);
        check_hip(hipMemsetAsync(base, kGuardByte, bytes, stream), "poison output+guards");
    }

    void upload(const void *host, size_t elems) {
        require(elems <= cap_elems, "upload exceeds allocation");
        check_hip(hipMemcpy(ptr, host, elems * sizeof(T), hipMemcpyHostToDevice), "upload H2D");
    }

    void download(void *host, size_t elems) {
        require(elems <= cap_elems, "download exceeds allocation");
        check_hip(hipMemcpy(host, ptr, elems * sizeof(T), hipMemcpyDeviceToHost), "download D2H");
    }

    bool guards_ok(size_t used, hipStream_t stream) {
        require(used <= cap_elems, "guard check exceeds allocation");
        check_hip(hipStreamSynchronize(stream), "stream sync for guard check");
        const size_t gbytes = kGuardElems * sizeof(T);
        std::vector<uint8_t> head(gbytes), tail(gbytes);
        check_hip(hipMemcpy(head.data(), base, gbytes, hipMemcpyDeviceToHost), "guard head copy");
        check_hip(hipMemcpy(tail.data(), ptr + used, gbytes, hipMemcpyDeviceToHost),
                  "guard tail copy");
        return check_guard_region(head.data(), gbytes) &&
               check_guard_region(tail.data(), gbytes);
    }
};

struct Workspace {
    GuardedBuf<hm_bf16> x, raw_w;
    GuardedBuf<float> y32;
    GuardedBuf<hm_bf16> y16;
    GuardedBuf<uint8_t> z_sm, z_escape;
    GuardedBuf<uint32_t> z_planes, z_prefix;
    GuardedBuf<uint32_t> dev_err;

    Workspace(uint32_t max_m, uint32_t max_n, bool need_zip) {
        x.allocate(size_t(max_m) * kK);
        raw_w.allocate(size_t(max_n) * kK);
        y32.allocate(size_t(max_m) * max_n);
        y16.allocate(size_t(max_m) * max_n);
        if (need_zip) {
            const size_t blocks = (size_t(max_n) * kK) / 32u;
            z_sm.allocate(size_t(max_n) * kK);
            z_escape.allocate(size_t(max_n) * kK + 1u);
            z_planes.allocate(3u * blocks);
            z_prefix.allocate(blocks);
        }
        dev_err.allocate(1u);
    }
};

struct ZipUsed {
    size_t sm = 0, escape = 0, planes = 0, prefix = 0;
};

struct ActiveShape {
    uint32_t m = 0, n = 0;
    bool zip = false;
    ZipUsed zu{};
};

void check_all_guards(Workspace &ws, hipStream_t stream, const ActiveShape &s) {
    require(ws.x.guards_ok(size_t(s.m) * kK, stream), "input guard corruption");
    require(ws.raw_w.guards_ok(size_t(s.n) * kK, stream), "raw weight guard corruption");
    require(ws.y32.guards_ok(size_t(s.m) * s.n, stream), "float output guard corruption");
    require(ws.y16.guards_ok(size_t(s.m) * s.n, stream), "bf16 output guard corruption");
    require(ws.dev_err.guards_ok(1u, stream), "device error guard corruption");
    if (s.zip) {
        require(ws.z_sm.guards_ok(s.zu.sm, stream), "zip3 sign_mantissa guard corruption");
        require(ws.z_escape.guards_ok(s.zu.escape, stream), "zip3 escape guard corruption");
        require(ws.z_planes.guards_ok(s.zu.planes, stream), "zip3 planes guard corruption");
        require(ws.z_prefix.guards_ok(s.zu.prefix, stream), "zip3 prefix guard corruption");
    }
}

template <class F>
void launch_checked(Workspace &ws, hipStream_t stream, const ActiveShape &shape, const char *where,
                    F &&fn) {
    check_hip(hipMemsetAsync(ws.dev_err.ptr, 0, sizeof(uint32_t), stream), "clear device error");
    const hm_status_t st = fn();
    if (st != HM_OK) die(std::string("status ") + std::to_string(int(st)) + " at " + where);
    check_hip(hipStreamSynchronize(stream), "stream sync after launch");
    check_hip(hipGetLastError(), "hipGetLastError");
    uint32_t err = 0;
    check_hip(hipMemcpy(&err, ws.dev_err.ptr, sizeof(err), hipMemcpyDeviceToHost),
              "read device error");
    if (err != 0u) die(std::string("device error ") + std::to_string(err) + " at " + where);
    check_all_guards(ws, stream, shape);
}

void upload_inputs(Workspace &ws, hipStream_t stream, const vector<hm_bf16> &xh,
                   uint32_t m, uint32_t n, const vector<hm_bf16> &wh, const ZipHost *zh,
                   ActiveShape &shape) {
    check_hip(hipStreamSynchronize(stream), "sync before upload");
    ws.x.upload(xh.data(), size_t(m) * kK);
    ws.x.poison_guards(size_t(m) * kK, stream);
    ws.raw_w.upload(wh.data(), size_t(n) * kK);
    ws.raw_w.poison_guards(size_t(n) * kK, stream);
    if (zh) {
        ws.z_sm.upload(zh->sm.data(), zh->sm.size());
        ws.z_sm.poison_guards(zh->sm.size(), stream);
        ws.z_escape.upload(zh->escape.data(), zh->escape.size());
        ws.z_escape.poison_guards(zh->escape.size(), stream);
        ws.z_planes.upload(zh->planes.data(), zh->planes.size());
        ws.z_planes.poison_guards(zh->planes.size(), stream);
        ws.z_prefix.upload(zh->prefix.data(), zh->prefix.size());
        ws.z_prefix.poison_guards(zh->prefix.size(), stream);
        shape.zip = true;
        shape.zu = {zh->sm.size(), zh->escape.size(), zh->planes.size(), zh->prefix.size()};
    } else {
        shape.zip = false;
        shape.zu = {};
    }
    shape.m = m;
    shape.n = n;
    check_hip(hipStreamSynchronize(stream), "sync after upload");
}

hm_zip3 make_zip3(Workspace &ws, const ZipHost &zh) {
    return hm_zip3{ws.z_sm.ptr, ws.z_planes.ptr, ws.z_prefix.ptr, ws.z_escape.ptr, zh.first};
}

void compare_bf16_gate(Workspace &ws, hipStream_t stream, const vector<float> &ref_y,
                       uint32_t m, uint32_t n, const char *mode) {
    const size_t count = size_t(m) * n;
    vector<hm_bf16> got16(count);
    ws.y16.download(got16.data(), count);
    for (size_t i = 0; i < count; ++i) {
        const hm_bf16 want = expected_bf16(ref_y[i]);
        if (got16[i] != want) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                          "%s bf16 mismatch at %zu (row %zu col %zu): got 0x%04x want 0x%04x",
                          mode, i, i / n, i % n, unsigned(got16[i]), unsigned(want));
            die(buf);
        }
    }
    (void)stream;
}

void compare_f32_gate(Workspace &ws, hipStream_t stream, const vector<float> &ref_y,
                      uint32_t m, uint32_t n, const char *mode) {
    const size_t count = size_t(m) * n;
    vector<float> got(count);
    ws.y32.download(got.data(), count);
    const size_t bad = first_bit_mismatch_f32(got.data(), ref_y.data(), count);
    if (bad != SIZE_MAX) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "%s f32 bit mismatch at %zu (row %zu col %zu)", mode,
                      bad, bad / n, bad % n);
        die(buf);
    }
    (void)stream;
}

void poison_outputs(Workspace &ws, hipStream_t stream, uint32_t m, uint32_t n) {
    ws.y32.poison_valid(size_t(m) * n, stream);
    ws.y16.poison_valid(size_t(m) * n, stream);
}

struct GateOutcome {
    vector<float> ref_y;
    bool gated_raw = false;
    bool gated_zip = false;
};

// Runs the baseline once, then the selected actual arm(s), gating raw element
// equality and guard regions before any timing.
GateOutcome gate_shape(Workspace &ws, hipStream_t stream, hm_context ctx,
                       const ActiveShape &shape, const ZipHost *zh, bool need_raw, bool need_zip) {
    const uint32_t m = shape.m, n = shape.n;
    const size_t count = size_t(m) * n;
    GateOutcome out;

    poison_outputs(ws, stream, m, n);
    launch_checked(ws, stream, shape, "fixed_prefill", [&] {
        return hm::bench::fixed_prefill(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
    });
    out.ref_y.resize(count);
    ws.y32.download(out.ref_y.data(), count);
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(out.ref_y[i])) die("baseline produced nonfinite output");

    if (need_raw) {
        poison_outputs(ws, stream, m, n);
        launch_checked(ws, stream, shape, "raw_actual_f32", [&] {
            return hm_bf16_gemm(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
        });
        compare_f32_gate(ws, stream, out.ref_y, m, n, "raw_actual_f32");
        poison_outputs(ws, stream, m, n);
        launch_checked(ws, stream, shape, "raw_actual_bf16", [&] {
            return hm_bf16_gemm_bf16(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y16.ptr, m, n, kK);
        });
        compare_bf16_gate(ws, stream, out.ref_y, m, n, "raw_actual_bf16");
        out.gated_raw = true;
    }

    if (need_zip) {
        require(zh != nullptr, "zip3 mode without encoded weights");
        const hm_zip3 z = make_zip3(ws, *zh);
        poison_outputs(ws, stream, m, n);
        launch_checked(ws, stream, shape, "zip3_actual_f32", [&] {
            return hm_zip3_gemm(ctx, ws.x.ptr, z, ws.y32.ptr, m, n, kK);
        });
        compare_f32_gate(ws, stream, out.ref_y, m, n, "zip3_actual_f32");
        poison_outputs(ws, stream, m, n);
        launch_checked(ws, stream, shape, "zip3_actual_bf16", [&] {
            return hm_zip3_gemm_bf16(ctx, ws.x.ptr, z, ws.y16.ptr, m, n, kK);
        });
        compare_bf16_gate(ws, stream, out.ref_y, m, n, "zip3_actual_bf16");
        out.gated_zip = true;
    }
    return out;
}

void emit_line(string &out_buf, const string &line) {
    require(out_buf.size() + line.size() < kMaxStdoutBytes,
            "stdout JSONL would reach/exceed 16 KiB cap");
    out_buf += line;
}

// Runs arm A/B with the same guards and event timing. arm_b selects the B arm
// from the ABBA/BAAB schedule. Returns elapsed ms.
template <class A, class B>
float timed_launch(Workspace &ws, hipStream_t stream, const ActiveShape &shape, const char *where,
                   hipEvent_t ev_start, hipEvent_t ev_stop, A &&arm_a, B &&arm_b, bool use_b) {
    check_hip(hipMemsetAsync(ws.dev_err.ptr, 0, sizeof(uint32_t), stream), "clear device error");
    check_hip(hipEventRecord(ev_start, stream), "event record start");
    const hm_status_t st = use_b ? arm_b() : arm_a();
    if (st != HM_OK) die(std::string("timed status ") + std::to_string(int(st)) + " at " + where);
    check_hip(hipEventRecord(ev_stop, stream), "event record stop");
    check_hip(hipEventSynchronize(ev_stop), "event sync");
    check_hip(hipGetLastError(), "hipGetLastError timed");
    uint32_t err = 0;
    check_hip(hipMemcpy(&err, ws.dev_err.ptr, sizeof(err), hipMemcpyDeviceToHost),
              "read timed device error");
    if (err != 0u) die(std::string("timed device error ") + std::to_string(err) + " at " + where);
    check_all_guards(ws, stream, shape);
    float ms = 0.f;
    check_hip(hipEventElapsedTime(&ms, ev_start, ev_stop), "event elapsed");
    if (!(ms > 0.f && std::isfinite(ms))) die("nonpositive/nonfinite timing sample");
    return ms;
}

}  // namespace

int main(int argc, char **argv) {
    const auto wall_start = std::chrono::steady_clock::now();
    Options opt;
    string err;
    if (!parse_args(argc, argv, opt, err)) {
        std::fprintf(stderr, "dense_persistent_diag: %s\n", err.c_str());
        std::fprintf(stderr,
                     "usage: %s --run-gfx1151 [--mode parity|abba] [--weights raw|zip3|all] "
                     "[--m all|512|1024|2048|3584|3975|4096] "
                     "[--n all|160|192|416|448|512|768|1280|5120] "
                     "[--stride contig] [--cycles 3..16] [--warmups 1..8]\n",
                     argv[0]);
        std::fputs("{\"correct\":false}\n", stdout);
        return 2;
    }
    if (!validate_full(opt, err)) {
        std::fprintf(stderr, "dense_persistent_diag: %s\n", err.c_str());
        std::fputs("{\"correct\":false}\n", stdout);
        return 2;
    }

    require(!std::getenv("HSA_OVERRIDE_GFX_VERSION"), "unset HSA_OVERRIDE_GFX_VERSION");
    int dev_count = 0;
    check_hip(hipGetDeviceCount(&dev_count), "hipGetDeviceCount");
    require(dev_count == 1, "expose exactly one isolated gfx1151 device");
    check_hip(hipSetDevice(0), "hipSetDevice");
    hipDeviceProp_t prop{};
    check_hip(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    string_view arch(prop.gcnArchName);
    require(arch.substr(0, arch.find(':')) == "gfx1151" &&
                prop.warpSize == 32 && prop.maxThreadsPerBlock >= 512 &&
                prop.sharedMemPerBlock >= 49152,
            "device must be gfx1151 wave32 with >=512 threads and >=48 KiB LDS");

    vector<uint32_t> ms, ns;
    selected_m(opt, ms);
    selected_n(opt, ns);
    const uint32_t max_m = *std::max_element(ms.begin(), ms.end());
    const uint32_t max_n = *std::max_element(ns.begin(), ns.end());
    const bool need_zip_ws = weights_has_zip(opt.weights);

    Workspace ws(max_m, max_n, need_zip_ws);
    hipStream_t stream = nullptr;
    check_hip(hipStreamCreate(&stream), "hipStreamCreate");
    ws.dev_err.poison_guards(1u, stream);
    check_hip(hipStreamSynchronize(stream), "sync workspace init guards");
    hm_context ctx{static_cast<void *>(stream), ws.dev_err.ptr};

    string out_buf;
    auto header = [&] {
        char hb[512];
        std::snprintf(hb, sizeof(hb),
                      "{\"t\":\"hdr\",\"v\":1,\"arch\":\"gfx1151\",\"mode\":\"%s\","
                      "\"k\":%u,\"weights\":\"%s\",\"stride\":\"%s\",\"seed\":%u,"
                      "\"cycles\":%u,\"warmups\":%u,\"cap_b\":%zu,\"ws_b\":%zu}\n",
                      mode_name(opt.mode), kK, weights_name(opt.weights), opt.stride.c_str(),
                      kSeed, opt.mode == Mode::Abba ? opt.cycles : 0u,
                      opt.mode == Mode::Abba ? opt.warmups : 0u, kMaxDeviceBytes,
                      g_alloc.live);
        return string(hb);
    };

    // Workspace must fit before any header/shape work (fail closed preflight).
    require(g_alloc.live < kMaxDeviceBytes, "workspace exceeds 2.75 GiB cap");
    emit_line(out_buf, header());

    hipEvent_t ev_start = nullptr, ev_stop = nullptr;
    check_hip(hipEventCreate(&ev_start), "hipEventCreate start");
    check_hip(hipEventCreate(&ev_stop), "hipEventCreate stop");

    size_t checks = 0, pairs = 0;

    for (uint32_t m : ms) {
        const vector<hm_bf16> xh = generate_x(kSeed, m);
        for (uint32_t n : ns) {
            const NCase *nc = find_n(n);
            require(nc != nullptr, "internal N table mismatch");
            const vector<hm_bf16> wh = generate_w(kSeed, n);
            std::optional<ZipHost> zh;
            const bool shape_zip = opt.weights == Weights::Zip3 ||
                                   (opt.weights == Weights::All);
            if (shape_zip) {
                zh.emplace();
                require(encode_zip3(wh, *zh), "zip3 encode failed");
            }
            ActiveShape shape{};
            upload_inputs(ws, stream, xh, m, n, wh, zh ? &*zh : nullptr, shape);

            const unsigned cols = raw_persistent_cols(m, n);
            const bool fr = is_full_raw(m, n);
            const bool fz = is_full_zip3(m, n);

            if (opt.mode == Mode::Parity) {
                const bool need_raw = weights_has_raw(opt.weights);
                const bool need_zip = weights_has_zip(opt.weights);
                GateOutcome g = gate_shape(ws, stream, ctx, shape, zh ? &*zh : nullptr,
                                           need_raw, need_zip);
                (void)g;
                if (need_raw) {
                    ParityRecord rec{};
                    rec.weight = "raw";
                    rec.m = m;
                    rec.n = n;
                    rec.cols = cols;
                    rec.ntag = nc->tag;
                    rec.raw_full = fr;
                    rec.zip_full = fz;
                    string line;
                    if (!format_parity_jsonl(rec, line)) die("parity JSONL format failed");
                    emit_line(out_buf, line);
                    ++checks;
                }
                if (need_zip) {
                    ParityRecord rec{};
                    rec.weight = "zip3";
                    rec.m = m;
                    rec.n = n;
                    rec.cols = cols;
                    rec.ntag = nc->tag;
                    rec.raw_full = fr;
                    rec.zip_full = fz;
                    string line;
                    if (!format_parity_jsonl(rec, line)) die("parity JSONL format failed");
                    emit_line(out_buf, line);
                    ++checks;
                }
                continue;
            }

            // ABBA timing: always gate the baseline and both actual arms that
            // can participate in any timing pair before any timed launch.
            const bool need_raw_gate = weights_has_raw(opt.weights) || weights_has_zip(opt.weights);
            const bool need_zip_gate = weights_has_zip(opt.weights);
            GateOutcome g = gate_shape(ws, stream, ctx, shape, zh ? &*zh : nullptr,
                                       need_raw_gate, need_zip_gate);
            require(g.gated_raw, "raw arm not gated before timing");
            if (need_zip_gate) require(g.gated_zip, "zip arm not gated before timing");
            const hm_zip3 z = zh ? make_zip3(ws, *zh) : hm_zip3{};

            const uint64_t flops = 2ull * uint64_t(m) * uint64_t(n) * uint64_t(kK);
            auto run_mode = [&](bool zip_mode) {
                auto arm_a = [&]() -> hm_status_t {
                    if (zip_mode)
                        return hm_bf16_gemm(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
                    return hm::bench::fixed_prefill(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr,
                                                    m, n, kK);
                };
                auto arm_b = [&]() -> hm_status_t {
                    if (zip_mode)
                        return hm_zip3_gemm(ctx, ws.x.ptr, z, ws.y32.ptr, m, n, kK);
                    return hm_bf16_gemm(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
                };

                // Interleaved warmup cycles (same ABBA/BAAB schedule).
                for (uint32_t c = 0; c < opt.warmups; ++c) {
                    for (uint32_t slot = 0; slot < 4u; ++slot) {
                        const bool use_b = abba_is_arm_b(c, slot);
                        (void)timed_launch(ws, stream, shape,
                                           zip_mode ? "zip3_warm" : "raw_warm", ev_start,
                                           ev_stop, arm_a, arm_b, use_b);
                    }
                }

                vector<float> a_ms(opt.cycles * 2u), b_ms(opt.cycles * 2u);
                for (uint32_t c = 0; c < opt.cycles; ++c) {
                    for (uint32_t slot = 0; slot < 4u; ++slot) {
                        const bool use_b = abba_is_arm_b(c, slot);
                        const uint32_t pidx = c * 2u + slot / 2u;
                        const float ms = timed_launch(
                            ws, stream, shape, zip_mode ? "zip3_abba" : "raw_abba", ev_start,
                            ev_stop, arm_a, arm_b, use_b);
                        if (use_b) b_ms[pidx] = ms;
                        else a_ms[pidx] = ms;
                    }
                }
                TimingStats st = compute_abba_stats(a_ms, b_ms, flops);
                if (!st.valid) die("invalid ABBA timing statistics");

                // Post-timing full-element and guard verification for both arms.
                auto verify_call = [&](const char *label, auto &&fn) {
                    poison_outputs(ws, stream, m, n);
                    launch_checked(ws, stream, shape, label, [&] { return fn(); });
                    compare_f32_gate(ws, stream, g.ref_y, m, n, label);
                };
                if (zip_mode) {
                    verify_call("post_zip_arm_a_raw", [&] {
                        return hm_bf16_gemm(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
                    });
                    verify_call("post_zip_arm_b_zip3", [&] {
                        return hm_zip3_gemm(ctx, ws.x.ptr, z, ws.y32.ptr, m, n, kK);
                    });
                } else {
                    verify_call("post_raw_arm_a_fixed", [&] {
                        return hm::bench::fixed_prefill(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr,
                                                        m, n, kK);
                    });
                    verify_call("post_raw_arm_b_raw", [&] {
                        return hm_bf16_gemm(ctx, ws.x.ptr, ws.raw_w.ptr, ws.y32.ptr, m, n, kK);
                    });
                }

                AbbaRecord rec{};
                rec.weight = zip_mode ? "zip3" : "raw";
                rec.arm_a = zip_mode ? "raw_actual" : "fixed_prefill";
                rec.arm_b = zip_mode ? "zip3_actual" : "raw_actual";
                rec.m = m;
                rec.n = n;
                rec.cols = cols;
                rec.ntag = nc->tag;
                rec.raw_full = fr;
                rec.zip_full = fz;
                rec.include_samples = true;
                rec.timing = std::move(st);
                string line;
                if (!format_abba_jsonl(rec, line)) die("abba JSONL format failed");
                emit_line(out_buf, line);
                ++pairs;
            };

            if (need_zip_gate) run_mode(true);
            if (weights_has_raw(opt.weights)) run_mode(false);
        }
    }

    const double wall_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
    if (!(wall_s >= 0.0 && std::isfinite(wall_s)) || wall_s >= kMaxWallSeconds)
        die("wall clock outside accepted bounds");

    string tail_line;
    size_t final_size = 0;
    for (int pass = 0; pass < 3; ++pass) {
        char tail[256];
        std::snprintf(tail, sizeof(tail),
                      "{\"t\":\"end\",\"correct\":true,\"checks\":%zu,\"pairs\":%zu,"
                      "\"wall_s\":%.4g,\"peak_b\":%zu,\"out_b\":%zu}\n",
                      checks, pairs, wall_s, g_alloc.peak, final_size);
        tail_line.assign(tail);
        const size_t next = out_buf.size() + tail_line.size();
        if (next == final_size) break;
        final_size = next;
    }
    require(final_size < kMaxStdoutBytes, "stdout JSONL would reach/exceed 16 KiB cap at footer");
    out_buf += tail_line;

    check_hip(hipEventDestroy(ev_start), "hipEventDestroy start");
    check_hip(hipEventDestroy(ev_stop), "hipEventDestroy stop");
    check_hip(hipStreamDestroy(stream), "hipStreamDestroy");
    ws.x.release();
    ws.raw_w.release();
    ws.y32.release();
    ws.y16.release();
    ws.z_sm.release();
    ws.z_escape.release();
    ws.z_planes.release();
    ws.z_prefix.release();
    ws.dev_err.release();
    require(g_alloc.live == 0u, "device allocation leak");

    std::fwrite(out_buf.data(), 1u, out_buf.size(), stdout);
    std::fflush(stdout);
    return 0;
}
