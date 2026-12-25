#pragma once

#include <cstddef>
#include <cstdint>

namespace hm::audio::xdna2::kernel {

inline constexpr char name[] = "MLIR_AIE";
inline constexpr char instance[] = "MLIRAIE";
inline constexpr uint32_t dpu_kernel_id = 0x901;
inline constexpr uint64_t opcode = 3;
inline constexpr uint32_t layout_version = 1;
inline constexpr uint32_t tile_m = 4, tile_n = 64, k_chunk = 64;

enum class Storage { Scalar, Cacheable, HostOnly };
struct Argument {
    const char *name;
    uint32_t offset;
    uint32_t bytes;
    Storage storage;
};

// Index in this array is the XRT argument number. ninstr counts LE uint32 words.
inline constexpr Argument arguments[] = {
    {"opcode", 0x00, 8, Storage::Scalar}, {"instr", 0x08, 8, Storage::Cacheable},
    {"ninstr", 0x10, 4, Storage::Scalar}, {"bo0", 0x14, 8, Storage::HostOnly},
    {"bo1", 0x1c, 8, Storage::HostOnly}, {"bo2", 0x24, 8, Storage::HostOnly},
};

// Use only for a validated manifest entry. M, K and N are padded dimensions.
// Offsets count BF16 elements. B[k,n] contains the unchanged bits of W[n,k].
struct Layout {
    bool dec_one;
    size_t cols, m, k, n;

    constexpr size_t groups() const { return cols == 8 ? 4 : cols; }
    constexpr size_t rows() const { return dec_one ? 8 : 16; }
    constexpr size_t width() const { return dec_one ? 128 : 64; }
    constexpr size_t m_iters() const { return m / (rows() * (cols / groups())); }
    constexpr size_t n_iters() const { return n / (width() * groups()); }

    constexpr size_t a(size_t row, size_t inner) const {
        const size_t panel = row / rows();
        const size_t group = panel % (cols / groups());
        const size_t i = panel / (cols / groups());
        return ((group * m_iters() + i) * k + inner / 64 * 64) * rows() +
               row % rows() / 4 * 256 + inner % 64 * 4 + row % 4;
    }

    constexpr size_t b(size_t inner, size_t col) const {
        const size_t panel = col / width();
        const size_t j = panel % groups() * n_iters() + panel / groups();
        return (j * k + inner / 64 * 64) * width() + col % width() / 64 * 4096 +
               inner % 64 * 64 + col % 64;
    }

    constexpr size_t c(size_t row, size_t col) const {
        const size_t column = (row / rows() % (cols / groups())) * groups() +
                              col / width() % groups();
        const size_t i = row / rows() / (cols / groups());
        const size_t j = col / width() / groups();
        const size_t core = row % rows() / 4 * (width() / 64) + col % width() / 64;
        return ((column * m_iters() + i) * n_iters() + j) * 1024 +
               core * 256 + row % 4 * 64 + col % 64;
    }
};

} // namespace hm::audio::xdna2::kernel
