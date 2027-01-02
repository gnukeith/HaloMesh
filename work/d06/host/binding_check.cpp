// Binding and plumbing check for the d06 Engram operand differential.
// The added test code (src/engram_operand_test.inc) is compiled verbatim against
// declarations that mirror the pinned candidate, and run on the host against
// models of the documented producer and projection contracts. It proves the
// call sites, argument counts, types, control flow and the fixture plumbing. It
// is not device evidence and does not validate the candidate's kernels.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "formats.hpp"

#define CHECK(expr)                                                              \
    do {                                                                         \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, \
                         #expr);                                                 \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

// ---- mirrored declarations -------------------------------------------------
typedef uint16_t hm_bf16;
typedef enum { HM_BF16 = 0, HM_FP32 = 1 } hm_dtype_t;
typedef enum { HM_OK = 0, HM_INVALID_ARGUMENT = 1, HM_HIP_ERROR = 2 } hm_status_t;
typedef struct { void *stream; uint32_t *device_error; } hm_context;
typedef struct { const uint8_t *data; const uint8_t *scales; } hm_weights;
typedef enum { HM_ENGINE_OK = 0, HM_ENGINE_E_HIP = 9 } hm_engine_status_t;
typedef void *hipStream_t;
enum { hipSuccess = 0, hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

constexpr uint32_t kEngramChunkRows = 256;
constexpr unsigned HM_ENGRAM_ROW_SLOT_BYTES = 272;

namespace hmrt {
struct Engine {
    hipStream_t stream = nullptr;
    uint32_t *device_error = nullptr;
};
struct DecodeState {
    uint32_t p0, rows, start, span;
    uint8_t *ring = nullptr;
    const uint32_t *table = nullptr;
    float *state = nullptr;
    int32_t *picks = nullptr;
    const uint8_t *engram[2]{};
    DecodeState(unsigned p = 0, unsigned m = 0)
        : p0(p), rows(m), start(0), span(p + m) {}
};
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

hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights w, void *y,
                                        hm_dtype_t, uint32_t m, uint32_t n, uint32_t k);
hm_status_t hm_engram_operand_projection(hm_context, const hm_bf16 *operand,
                                         const uint8_t *scale, hm_weights w, float *y,
                                         uint32_t rows);

static bool gpu_tests() { return true; }

// ---- host HIP ---------------------------------------------------------------
static int hipStreamCreate(hipStream_t *s) { *s = reinterpret_cast<void *>(1); return hipSuccess; }
static int hipStreamDestroy(hipStream_t) { return hipSuccess; }
static int hipMemsetAsync(void *p, int v, size_t n, hipStream_t) {
    std::memset(p, v, n);
    return hipSuccess;
}
static int hipMemcpy(void *dst, const void *src, size_t n, int) {
    std::memcpy(dst, src, n);
    return hipSuccess;
}

namespace oracle {
struct DeviceOracle {
    hmrt::Engine e;
    std::vector<void *> buffers;
    ~DeviceOracle() {
        for (void *p : buffers) std::free(p);
    }
    template <class T> T *alloc(size_t count) {
        void *p = std::aligned_alloc(256, ((count * sizeof(T) + 255) & ~size_t(255)));
        CHECK(p);
        buffers.push_back(p);
        return static_cast<T *>(p);
    }
    template <class T> T *upload(const std::vector<T> &data) {
        auto *p = alloc<T>(data.size());
        std::memcpy(p, data.data(), data.size() * sizeof(T));
        return p;
    }
    template <class T> std::vector<T> download(const T *p, size_t count) {
        std::vector<T> out(count);
        std::memcpy(out.data(), p, out.size() * sizeof(T));
        return out;
    }
};
} // namespace oracle

// ---- models of the documented contracts -------------------------------------
static uint32_t *g_err = nullptr;
[[maybe_unused]] static uint16_t *g_last_embed = nullptr;
#ifndef MUTANT
#define MUTANT 0
#endif

static float host_fp8(unsigned u) {
    unsigned m = u & 127u;
    unsigned mag = m < 8u ? hm::bits(float(m) * 0x1p-9f) : (m + 960u) << 20;
    if (m == 127u) mag = 0x7fc00000u;
    return hm::real(mag | ((u & 128u) << 24));
}
static float host_e8m0(uint8_t s) {
    if (s == 255) return hm::real(0x7fc00000u);
    return hm::real(s ? uint32_t(s) << 23 : 0x00400000u);
}
static void reject() {
    if (g_err) __atomic_store_n(g_err, 3u, __ATOMIC_RELEASE);
}
static bool valid_signal(uint64_t value, uint64_t expected) { return expected && value == expected; }

static constexpr unsigned kCols = 4; // bounded output columns for the host model

// Per-group accumulation shared by both models: 32 rounded codes and one scale.
static void accumulate(const uint16_t *codes, const float *scales, hm_weights w, uint32_t k,
                       uint32_t c, float *out) {
    const uint32_t blocks = k / 32;
    float acc = 0.f;
    for (uint32_t g = 0; g < blocks; ++g) {
        float part = 0.f;
        for (uint32_t j = 0; j < 32; ++j) {
            float wv = host_fp8(w.data[size_t(c) * k + g * 32 + j]) *
                       host_e8m0(w.scales[size_t(c / 32) * blocks + g]);
            part = std::fma(hm::expand(codes[g * 32 + j]), wv, part);
        }
        acc += part * scales[g];
    }
    *out = acc;
}

namespace hmrt {
hm_engine_status_t check_device_error(Engine &e) {
    if (!e.device_error) return HM_ENGINE_OK;
    return __atomic_load_n(e.device_error, __ATOMIC_ACQUIRE) ? HM_ENGINE_E_HIP : HM_ENGINE_OK;
}
void clear_device_error(Engine &e) {
    if (e.device_error) __atomic_store_n(e.device_error, 0u, __ATOMIC_RELEASE);
}
namespace ops {
void set_ctx(void *, uint32_t *device_error) { g_err = device_error; }

void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows,
                         const DecodeState *decode, unsigned layer, const uint64_t *guard) {
    g_last_embed = out;
    for (uint32_t r = 0; r < rows; ++r) {
        if (decode) {
            if (!valid_signal(__atomic_load_n(guard, __ATOMIC_ACQUIRE), 1)) {
                reject();
                for (unsigned i = 0; i < 2048; ++i) out[size_t(r) * 2048 + i] = 0;
                continue;
            }
            payload = decode->engram[layer];
        }
        for (unsigned col = 0; col < 8; ++col) {
            const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
            for (unsigned d = 0; d < 256; ++d)
                out[size_t(r) * 2048 + col * 256 + d] =
                    hm::bf16(host_fp8(p[d]) * host_e8m0(p[256 + d / 32]));
        }
    }
}

void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *operand,
                                 uint8_t *operand_scale, uint32_t rows, const DecodeState *decode,
                                 unsigned layer, const uint64_t *guard) {
    [[maybe_unused]] const uint8_t floor_byte = uint8_t(hm::bits(hm::activation_scale(1e-4f)) >> 23);
    for (uint32_t r = 0; r < rows; ++r) {
        if (decode) {
            if (!valid_signal(__atomic_load_n(guard, __ATOMIC_ACQUIRE), 1)) {
                reject();
                for (unsigned i = 0; i < 2048; ++i) operand[size_t(r) * 2048 + i] = 0;
#if MUTANT == 8
                for (unsigned i = 0; i < 64; ++i) operand_scale[size_t(r) * 64 + i] = 0;
#else
                for (unsigned i = 0; i < 64; ++i) operand_scale[size_t(r) * 64 + i] = floor_byte;
#endif
                continue;
            }
            payload = decode->engram[layer];
        }
        for (unsigned col = 0; col < 8; ++col) {
            const uint8_t *p = payload + (size_t(r) * 8 + col) * HM_ENGRAM_ROW_SLOT_BYTES;
            for (unsigned g = 0; g < 8; ++g) {
                unsigned high = 0;
                for (unsigned j = 0; j < 32; ++j) {
                    uint16_t v = hm::bf16(host_fp8(p[g * 32 + j]) * host_e8m0(p[256 + g]));
                    high = std::max(high, unsigned(v) & 0x7fffu);
                }
#if MUTANT == 6
                // A producer that fails to reject nonfinite input must be caught.
                if (high >= 0x7f80u) { }
#else
                if (high >= 0x7f80u) reject();
#endif
                float sx = hm::activation_scale(std::fmax(1e-4f, hm::expand(uint16_t(high))));
                float inv = hm::inverse_activation_scale(sx);
#if MUTANT == 1
                operand_scale[size_t(r) * 64 + col * 8 + g] = uint8_t(hm::bits(sx) >> 23) + 1;
#elif MUTANT == 5
                operand_scale[size_t(r) * 64 + col * 8 + (7 - g)] = uint8_t(hm::bits(sx) >> 23);
#else
                operand_scale[size_t(r) * 64 + col * 8 + g] = uint8_t(hm::bits(sx) >> 23);
#endif
#if MUTANT == 3
                // A producer that also writes the stock plane must be caught.
                for (unsigned i = 0; i < 32; ++i)
                    g_last_embed[size_t(r) * 2048 + col * 256 + g * 32 + i] = 0;
#endif
                for (unsigned j = 0; j < 32; ++j) {
                    uint16_t v = hm::bf16(host_fp8(p[g * 32 + j]) * host_e8m0(p[256 + g]));
                    operand[size_t(r) * 2048 + col * 256 + g * 32 + j] =
                        hm::round_e4m3(hm::expand(v) * inv);
                }
            }
        }
    }
}
} // namespace ops
} // namespace hmrt

hm_status_t hm_fp8_ue8m0_gemm_wmma_bf16(hm_context, const hm_bf16 *x, hm_weights w, void *y,
                                        hm_dtype_t, uint32_t m, uint32_t n, uint32_t k) {
    const uint32_t blocks = k / 32;
    std::vector<uint16_t> codes(k);
    std::vector<float> scales(blocks);
    for (uint32_t r = 0; r < m; ++r) {
        for (uint32_t g = 0; g < blocks; ++g) {
            float peaks[4];
            for (unsigned s = 0; s < 4; ++s) {
                unsigned strip = 0;
                for (unsigned j = 0; j < 8; ++j)
                    strip = std::max(strip, unsigned(x[size_t(r) * k + g * 32 + s * 8 + j]) & 0x7fffu);
                if (strip >= 0x7f80u) reject();
                peaks[s] = std::fmax(1e-4f, hm::expand(uint16_t(strip)));
            }
            float high = peaks[0];
            for (unsigned s = 1; s < 4; ++s) high = std::fmax(high, peaks[s]);
            scales[g] = hm::activation_scale(high);
            float inv = hm::inverse_activation_scale(scales[g]);
            for (unsigned i = 0; i < 32; ++i)
                codes[g * 32 + i] =
                    hm::round_e4m3(hm::expand(x[size_t(r) * k + g * 32 + i]) * inv);
        }
        for (uint32_t c = 0; c < n; ++c) {
            float v = 0.f;
            if (c < kCols) accumulate(codes.data(), scales.data(), w, k, c, &v);
            static_cast<float *>(y)[size_t(r) * n + c] = v;
        }
    }
    return HM_OK;
}

hm_status_t hm_engram_operand_projection(hm_context, const hm_bf16 *operand, const uint8_t *scale,
                                         hm_weights w, float *y, uint32_t rows) {
    if (!rows || rows > kEngramChunkRows) return HM_INVALID_ARGUMENT;
    const uint32_t blocks = 2048 / 32, n = 25600;
    std::vector<float> scales(blocks);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t g = 0; g < blocks; ++g)
#if MUTANT == 2
            scales[g] = hm::real(uint32_t(scale[size_t(r) * blocks + (g + 1) % blocks]) << 23);
#else
            scales[g] = hm::real(uint32_t(scale[size_t(r) * blocks + g]) << 23);
#endif
        for (uint32_t c = 0; c < n; ++c) {
            float v = 0.f;
            if (c < kCols)
                accumulate(operand + size_t(r) * 2048, scales.data(), w, 2048, c, &v);
#if MUTANT == 4
            // An operand projection that reads the stock plane must be caught.
            v += hm::expand(g_last_embed[size_t(r) * 2048 + c]);
#endif
            y[size_t(r) * n + c] = v;
        }
    }
    return HM_OK;
}

using namespace hmrt; // mirrors the test translation unit
#include "../src/engram_operand_test.inc"

int main() {
    test_engram_operand_differential();
    std::printf("binding_check: all checks passed\n");
    return 0;
}
