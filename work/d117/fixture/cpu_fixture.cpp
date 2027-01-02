// Bounded native CPU fixture for the Engram operand differential test.
// It extracts the real test body from test_runtime.cpp, provides host stubs
// for HIP/device operations, and supports the no-write and wrong-width mutants.
// It does not build or execute any HIP kernel and is not a GPU test run.
#include "halomesh_kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "formats.hpp"
#include "engram_operand.hpp"

#define HM_ENGRAM_ROW_SLOT_BYTES 272u
#define HM_RDMA_SIGNAL_ERROR UINT64_MAX

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

using hipStream_t = void *;
enum { hipSuccess = 0, hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

static void *fixture_alloc(size_t bytes) {
    if (!bytes) bytes = 1;
    size_t rounded = (bytes + 63u) & ~size_t(63u);
    void *p = std::aligned_alloc(64u, rounded);
    CHECK(p != nullptr);
    return p;
}
static int hipStreamCreate(hipStream_t *stream) {
    *stream = reinterpret_cast<hipStream_t>(uintptr_t(1));
    return hipSuccess;
}
static int hipStreamDestroy(hipStream_t) { return hipSuccess; }
static int hipMalloc(void **p, size_t bytes) {
    *p = fixture_alloc(bytes);
    return hipSuccess;
}
static int hipFree(void *p) {
    std::free(p);
    return hipSuccess;
}
static int hipMemcpy(void *dst, const void *src, size_t bytes, int) {
    if (bytes) std::memcpy(dst, src, bytes);
    return hipSuccess;
}
static int hipMemsetAsync(void *dst, int value, size_t bytes, hipStream_t) {
    if (bytes) std::memset(dst, value, bytes);
    return hipSuccess;
}

namespace hmrt {
constexpr unsigned kEngramChunkRows = 256;
static bool gpu_tests() { return true; }
struct DecodeState {
    unsigned p0 = 0, rows = 0;
    const uint8_t *engram[2]{};
    DecodeState(unsigned p = 0, unsigned m = 0) : p0(p), rows(m) {}
};
struct Engine {
    void *stream = nullptr;
    uint32_t *device_error = nullptr;
};
enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_HIP = 2 };

static uint32_t *g_err = nullptr;
static void *g_stream = nullptr;
static bool g_ctx_set = false;

static bool valid_ctx(hm_context c) {
    return c.device_error && (reinterpret_cast<uintptr_t>(c.device_error) & 3u) == 0u;
}
static bool aligned_ptr(const void *p, size_t n) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1u)) == 0u;
}
static void dev_reject(uint32_t *err) {
    if (err && *err == 0u) *err = HM_NONFINITE;
}
static bool valid_signal_local(uint64_t value, uint64_t expected) {
    return expected && expected != HM_RDMA_SIGNAL_ERROR && value == expected;
}
hm_engine_status_t check_device_error(Engine &e);
void clear_device_error(Engine &e);

namespace ops {
void set_ctx(void *stream, uint32_t *device_error);
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows,
                         const DecodeState *decode = nullptr, unsigned layer = 0,
                         const uint64_t *guard = nullptr);
void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *operand,
                                 uint8_t *operand_scale, uint32_t rows,
                                 const DecodeState *decode = nullptr, unsigned layer = 0,
                                 const uint64_t *guard = nullptr);
} // namespace ops
} // namespace hmrt

namespace oracle {
struct DeviceOracle {
    hmrt::Engine e;
    std::vector<void *> buffers;
    ~DeviceOracle() {
        hmrt::ops::set_ctx(nullptr, nullptr);
        for (void *p : buffers) CHECK(hipFree(p) == hipSuccess);
    }
    template <class T> T *alloc(size_t count) {
        void *p = nullptr;
        CHECK(hipMalloc(&p, count * sizeof(T)) == hipSuccess);
        buffers.push_back(p);
        return static_cast<T *>(p);
    }
    template <class T> T *upload(const std::vector<T> &data) {
        auto *p = alloc<T>(data.size() ? data.size() : 1);
        if (!data.empty())
            CHECK(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice) ==
                  hipSuccess);
        return p;
    }
    template <class T> std::vector<T> download(const T *p, size_t count) {
        std::vector<T> out(count);
        if (count)
            CHECK(hipMemcpy(out.data(), p, count * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess);
        return out;
    }
};
} // namespace oracle

namespace hmrt {
hm_engine_status_t check_device_error(Engine &e) {
    if (!e.device_error) return HM_ENGINE_OK;
    return *e.device_error == 0u ? HM_ENGINE_OK : HM_ENGINE_E_HIP;
}
void clear_device_error(Engine &e) {
    if (e.device_error) *e.device_error = 0u;
}
}

enum Mutant { MUT_NONE = 0, MUT_NO_WRITE = 1, MUT_WRONG_WIDTH = 2 };
static Mutant g_mutant = MUT_NONE;

namespace hmrt::ops {
void set_ctx(void *stream, uint32_t *device_error) {
    g_stream = stream;
    g_err = device_error;
    g_ctx_set = true;
}
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows,
                         const DecodeState *decode, unsigned layer, const uint64_t *guard) {
    (void)g_stream;
    (void)g_ctx_set;
    for (uint32_t r = 0; r < rows; ++r) {
        if (decode) {
            const uint64_t seen = guard ? *guard : 0;
            if (!valid_signal_local(seen, 1)) {
                dev_reject(g_err);
                for (unsigned i = 0; i < 2048; ++i) out[size_t(r) * 2048 + i] = 0;
                continue;
            }
            payload = decode->engram[layer];
        }
        for (unsigned col = 0; col < 8; ++col) {
            const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
            for (unsigned d = 0; d < 256; ++d)
                out[size_t(r) * 2048 + col * 256 + d] =
                    hm::bf16(hm::fp8(p[d]) * hm::scale(p[256 + d / 32]));
        }
    }
}
void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *operand,
                                 uint8_t *operand_scale, uint32_t rows,
                                 const DecodeState *decode, unsigned layer,
                                 const uint64_t *guard) {
    bool half_peak = hm::operand_half_peak(rows);
    if (g_mutant == MUT_WRONG_WIDTH) half_peak = !half_peak;
    for (uint32_t r = 0; r < rows; ++r) {
        if (decode) {
            const uint64_t seen = guard ? *guard : 0;
            if (!valid_signal_local(seen, 1)) {
                dev_reject(g_err);
                for (unsigned i = 0; i < 2048; ++i) operand[size_t(r) * 2048 + i] = 0;
                for (unsigned i = 0; i < 64; ++i)
                    operand_scale[size_t(r) * 64 + i] = hm::operand_floor_byte();
                continue;
            }
            if (g_mutant == MUT_NO_WRITE) return;
            payload = decode->engram[layer];
        }
        for (unsigned col = 0; col < 8; ++col) {
            const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
            uint16_t vals[32];
            for (unsigned g = 0; g < 8; ++g) {
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned d = g * 32 + i;
                    vals[i] = hm::bf16(hm::fp8(p[d]) * hm::scale(p[256 + d / 32]));
                }
                float sx;
                if (half_peak) {
                    float half[2];
                    for (unsigned h = 0; h < 2; ++h) {
                        unsigned high = 0;
                        for (unsigned i = h * 16; i < h * 16 + 16; ++i)
                            high = std::max(high, unsigned(vals[i]) & 0x7fffu);
                        if (high >= 0x7f80u) dev_reject(g_err);
                        half[h] = std::fmax(1.e-4f, hm::expand(uint16_t(high)));
                    }
                    sx = hm::activation_scale(std::fmax(half[0], half[1]));
                } else {
                    float strip[4];
                    for (unsigned s = 0; s < 4; ++s) {
                        unsigned high = 0;
                        for (unsigned i = s * 8; i < s * 8 + 8; ++i)
                            high = std::max(high, unsigned(vals[i]) & 0x7fffu);
                        if (high >= 0x7f80u) dev_reject(g_err);
                        strip[s] = std::fmax(1.e-4f, hm::expand(uint16_t(high)));
                    }
                    float peak = strip[0];
                    for (unsigned s = 1; s < 4; ++s) peak = std::fmax(peak, strip[s]);
                    sx = hm::activation_scale(peak);
                }
                const float inv = hm::inverse_activation_scale(sx);
                operand_scale[size_t(r) * 64 + col * 8 + g] = hm::operand_scale_byte(sx);
                for (unsigned i = 0; i < 32; ++i)
                    operand[size_t(r) * 2048 + col * 256 + g * 32 + i] =
                        hm::round_e4m3(hm::expand(vals[i]) * inv);
            }
        }
    }
}
} // namespace hmrt::ops

static uint64_t mix_word(uint64_t h, uint32_t v) {
    h ^= uint64_t(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
static std::vector<uint8_t> weight_key(hm_weights w, uint32_t n, uint32_t k) {
    std::vector<uint8_t> key(n);
    const uint32_t blocks = k / 32;
    for (uint32_t c = 0; c < n; ++c)
        key[c] = uint8_t(w.data[size_t(c) * k] ^ w.scales[size_t(c) / 32 * blocks]);
    return key;
}
static void write_hash_row(float *y, uint32_t r, uint32_t n, uint64_t h,
                           const std::vector<uint8_t> &key) {
    for (uint32_t c = 0; c < n; ++c) {
        uint64_t z = h ^ (uint64_t(c) * 0x9e3779b97f4a7c15ull) ^ (uint64_t(key[c]) << 32);
        z ^= z >> 30;
        z *= 0xbf58476d1ce4e5b9ull;
        z ^= z >> 27;
        z *= 0x94d049bb133111ebull;
        z ^= z >> 31;
        const uint32_t bits = 0x3f000000u | uint32_t(z & 0x007fffffu);
        y[size_t(r) * n + c] = __builtin_bit_cast(float, bits);
    }
}

extern "C" hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context c, const hm_bf16 *x,
                                                    hm_weights w, void *y, hm_dtype_t type,
                                                    uint32_t m, uint32_t n, uint32_t k) {
    (void)type;
    if (!hmrt::valid_ctx(c) || !hmrt::aligned_ptr(x, 16) ||
        !hmrt::aligned_ptr(w.data, 16) || !w.scales || !hmrt::aligned_ptr(y, 4) ||
        !m || !n || !k || (k % 32))
        return HM_INVALID_ARGUMENT;
    const uint32_t blocks = k / 32;
    const bool half_peak = m > 1 && hm::gemm_cols(m, n) == 16;
    const auto key = weight_key(w, n, k);
    const uint16_t *xb = reinterpret_cast<const uint16_t *>(x);
    for (uint32_t r = 0; r < m; ++r) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint32_t g = 0; g < blocks; ++g) {
            uint16_t vals[32];
            for (unsigned i = 0; i < 32; ++i)
                vals[i] = xb[size_t(r) * k + g * 32 + i];
            float sx;
            if (half_peak) {
                float half[2];
                for (unsigned hh = 0; hh < 2; ++hh) {
                    unsigned high = 0;
                    for (unsigned i = hh * 16; i < hh * 16 + 16; ++i)
                        high = std::max(high, unsigned(vals[i]) & 0x7fffu);
                    if (high >= 0x7f80u) hmrt::dev_reject(c.device_error);
                    half[hh] = std::fmax(1.e-4f, hm::expand(uint16_t(high)));
                }
                sx = hm::activation_scale(std::fmax(half[0], half[1]));
            } else {
                float strip[4];
                for (unsigned s = 0; s < 4; ++s) {
                    unsigned high = 0;
                    for (unsigned i = s * 8; i < s * 8 + 8; ++i)
                        high = std::max(high, unsigned(vals[i]) & 0x7fffu);
                    if (high >= 0x7f80u) hmrt::dev_reject(c.device_error);
                    strip[s] = std::fmax(1.e-4f, hm::expand(uint16_t(high)));
                }
                float peak = strip[0];
                for (unsigned s = 1; s < 4; ++s) peak = std::fmax(peak, strip[s]);
                sx = hm::activation_scale(peak);
            }
            h = mix_word(h, hm::bits(sx) >> 23);
            const float inv = hm::inverse_activation_scale(sx);
            for (unsigned i = 0; i < 32; ++i)
                h = mix_word(h, hm::round_e4m3(hm::expand(vals[i]) * inv));
        }
        write_hash_row(static_cast<float *>(y), r, n, h, key);
    }
    return HM_OK;
}

hm_status_t hm_engram_operand_projection(hm_context c, const hm_bf16 *operand,
                                         const uint8_t *scale, hm_weights w, float *y,
                                         uint32_t rows) {
    if (!hmrt::valid_ctx(c) || !hmrt::aligned_ptr(operand, 16) || !scale ||
        !hmrt::aligned_ptr(w.data, 16) || !w.scales || !hmrt::aligned_ptr(y, 4) ||
        !rows || rows > hm::operand_rows)
        return HM_INVALID_ARGUMENT;
    constexpr uint32_t k = 2048, n = 25600, blocks = k / 32;
    const auto key = weight_key(w, n, k);
    const uint16_t *op = reinterpret_cast<const uint16_t *>(operand);
    for (uint32_t r = 0; r < rows; ++r) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint32_t g = 0; g < blocks; ++g) {
            const uint8_t sb = scale[size_t(r) * 64 + g];
            if (!std::isfinite(hm::operand_scale_value(sb))) hmrt::dev_reject(c.device_error);
            h = mix_word(h, sb);
            for (unsigned i = 0; i < 32; ++i) {
                const uint16_t v = op[size_t(r) * k + g * 32 + i];
                if (!std::isfinite(hm::expand(v))) hmrt::dev_reject(c.device_error);
                h = mix_word(h, v);
            }
        }
        write_hash_row(y, r, n, h, key);
    }
    return HM_OK;
}

#include "extracted.inc"

int main(int argc, char **argv) {
    const std::string body = argc > 1 ? argv[1] : "new";
    const std::string mutant = argc > 2 ? argv[2] : "none";
    if (mutant == "no-write")
        g_mutant = MUT_NO_WRITE;
    else if (mutant == "wrong-width")
        g_mutant = MUT_WRONG_WIDTH;
    else if (mutant != "none") {
        std::fprintf(stderr, "unknown mutant: %s\n", mutant.c_str());
        return 2;
    }
    if (body == "old")
        old_body::run();
    else if (body == "new")
        new_body::run();
    else {
        std::fprintf(stderr, "unknown body: %s\n", body.c_str());
        return 2;
    }
    std::printf("PASS body=%s mutant=%s\n", body.c_str(), mutant.c_str());
    return 0;
}
