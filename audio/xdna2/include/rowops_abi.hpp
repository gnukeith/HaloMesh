#pragma once

#include <stdint.h>
#ifndef __AIE_ARCH__
#include <array>
#include <string_view>
#endif

namespace hm::audio::xdna2::rowops {

inline constexpr uint32_t kVersion = 1, kSlot = 7, kMaxWidth = 4096;
inline constexpr float kRmsEpsilon = 2.44140625e-10f, kBatchEpsilon = 1e-5f;
inline constexpr uint32_t kRopeTheta = 10000, kDecoderPositions = 4096;

enum class Op : uint32_t {
    RmsNorm = 256, Residual, HalfResidual, Bias, Silu, SwiGlu, Glu, Argmax,
    Embedding, ZeroPad, LinearBias, Depthwise9, BatchNorm, Rope, Softmax, Dot, Scale96, Scale128
};
enum class Status : uint32_t { Ok, Invalid, NonFinite, Domain };

// One contiguous row per invocation. All fields and BF16 payloads are little endian.
// valid equals width except for prefix masking and matrix output counts.
struct Command {
    uint32_t version;
    Op op;
    uint32_t width, valid, token;
    uint32_t reserved[11];
};
struct Reply {
    Status status;
    Op op;
    uint32_t count, argmax_id;
    uint32_t reserved[12];
};
struct Input { Command command; uint16_t x[16384]; };
struct Aux { uint16_t y[8192]; };
struct Output { Reply reply; uint16_t data[4096]; };
static_assert(sizeof(Command) == 64 && sizeof(Reply) == 64);
static_assert(sizeof(Input) == 32832 && sizeof(Aux) == 16384 && sizeof(Output) == 8256);

constexpr bool valid_command(const Command &c) {
    const auto w = c.width;
    if (c.version != kVersion || !w || (c.op != Op::Embedding && c.token)) return false;
    for (auto v : c.reserved) if (v) return false;
    if (c.op == Op::Argmax) return c.valid == w && (w == 14965 || w == 16384);
    if (w > kMaxWidth) return false;
    if (c.op == Op::ZeroPad) return c.valid <= w;
    if (c.op == Op::Softmax) return c.valid && c.valid <= w;
    if (c.op == Op::LinearBias || c.op == Op::Dot)
        return c.valid && c.valid <= kMaxWidth && w * c.valid <= 8192;
    if (c.valid != w) return false;
    switch (c.op) {
    case Op::RmsNorm: return w == 96 || w == 128 || w == 768 || w == 1024;
    case Op::Rope: return w == 96 || w == 128;
    case Op::SwiGlu: return w == 2304 || w == 3072;
    case Op::Glu: case Op::BatchNorm: return w == 768;
    case Op::Depthwise9: return w == 768 || w == 256;
    case Op::Embedding: return w == 1024 && c.token < 16384;
    case Op::Scale96: case Op::Scale128:
    case Op::Residual: case Op::HalfResidual: case Op::Bias: case Op::Silu: return true;
    default: return false;
    }
}

constexpr uint32_t output_count(const Command &c) {
    if (c.op == Op::Argmax) return 0;
    return c.op == Op::LinearBias || c.op == Op::Dot ? c.valid : c.width;
}

#ifndef __AIE_ARCH__
enum class Kind { U64, U32, Buffer };
enum class Flag { Normal, Cacheable, HostOnly };
enum class Sync { Scalar, Load, ToDevice, FromDevice };
struct Arg {
    std::string_view name;
    uint32_t offset, size;
    Kind kind;
    Flag flag;
    int group; // kernel.group_id argument index. The connected memory bank is separate.
    int bank;
    uint32_t min_bytes, max_bytes, alignment;
    Sync sync;
    bool operator==(const Arg &) const = default;
};
struct Abi {
    std::string_view name, instance, type;
    uint32_t dpu_id, slot, version;
    uint64_t opcode;
    std::array<Arg, 6> args;
    bool operator==(const Abi &) const = default;
};

inline constexpr Abi kAbi{"HM_ROWOPS", "HMROWOPS", "dpu", 0x902, kSlot, kVersion, 3, {{
    {"opcode", 0, 8, Kind::U64, Flag::Normal, -1, -1, 0, 0, 8, Sync::Scalar},
    {"instr", 8, 8, Kind::Buffer, Flag::Cacheable, 1, 1, 4, 1u << 20, 4, Sync::Load},
    {"ninstr", 16, 4, Kind::U32, Flag::Normal, -1, -1, 0, 0, 4, Sync::Scalar},
    {"bo0", 20, 8, Kind::Buffer, Flag::HostOnly, 3, 0, 32832, 32832, 64, Sync::ToDevice},
    {"bo1", 28, 8, Kind::Buffer, Flag::HostOnly, 4, 0, 16384, 16384, 64, Sync::ToDevice},
    {"bo2", 36, 8, Kind::Buffer, Flag::HostOnly, 5, 0, 8256, 8256, 64, Sync::FromDevice}
}}};
constexpr bool validate_rowops_abi(const Abi &abi) { return abi == kAbi; }

struct Slice {
    uint64_t handle, unit, capacity, offset, bytes;
};
constexpr bool contains(const Slice &s, uint64_t unit, uint32_t alignment) {
    return unit && s.unit == unit && s.handle && s.bytes && alignment &&
           s.offset % alignment == 0 && s.offset <= s.capacity && s.bytes <= s.capacity - s.offset;
}

// Buffers are ordered instr, bo0, bo1, bo2. Each bound view starts at DMA
// address zero, so a nonzero offset requires a true XRT sub-buffer.
constexpr bool valid_dispatch(const Command &cmd, uint64_t unit, uint32_t ninstr,
                              const std::array<Slice, 4> &buffers, uint64_t other_bytes) {
    constexpr uint64_t cap = 2684354560ull;
    if (!valid_command(cmd) || !ninstr || buffers[0].bytes != 4ull * ninstr || other_bytes > cap)
        return false;
    for (unsigned i = 0; i < buffers.size(); ++i) {
        const auto &s = buffers[i];
        const auto &arg = kAbi.args[i == 0 ? 1 : i + 2];
        if (!contains(s, unit, arg.alignment) || s.bytes < arg.min_bytes ||
            s.bytes > arg.max_bytes || s.capacity > (1ull << 30) || s.capacity > cap - other_bytes)
            return false;
        other_bytes += s.capacity;
        for (unsigned j = 0; j < i; ++j) if (s.handle == buffers[j].handle) return false;
    }
    return true;
}

inline constexpr uint64_t MiB = 1ull << 20, kRingBytes = 256 * MiB;
struct Region { uint64_t offset, bytes; };
constexpr Region kv_region(bool cross, uint32_t layer, bool value) {
    if (layer >= 4) return {};
    const uint64_t slot = cross ? MiB : 4 * MiB;
    return {(cross ? 34 : 2) * MiB + (2 * layer + value) * slot, cross ? 438 * 2048 : slot};
}
constexpr Region mel_region(bool pong) { return {pong * MiB, 3501 * 256}; }
constexpr Region activation_region(bool pong) { return {(42 + 64 * pong) * MiB, 64 * MiB}; }
constexpr bool valid_ring_view(const Slice &s, uint64_t unit, uint64_t ring_handle, Region region,
                               uint32_t rows, uint32_t width, uint32_t stride_bytes) {
    if (!contains(s, unit, 64) || s.handle != ring_handle || s.capacity != kRingBytes ||
        !rows || !width || stride_bytes != 2ull * width || s.bytes != uint64_t(rows) * stride_bytes ||
        region.offset > kRingBytes || region.bytes > kRingBytes - region.offset ||
        s.offset < region.offset || s.bytes > region.bytes) return false;
    return s.offset - region.offset <= region.bytes - s.bytes;
}
constexpr bool disjoint(const Slice &a, const Slice &b) {
    if (a.unit != b.unit) return false;
    if (a.handle != b.handle) return true;
    return a.offset <= b.offset ? a.bytes <= b.offset - a.offset : b.bytes <= a.offset - b.offset;
}
#endif
} // namespace hm::audio::xdna2::rowops
