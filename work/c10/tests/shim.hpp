#pragma once
// One shim per build variant, each compiled against that variant's own
// dist_index.hpp. The shim only forwards to the real planner / packer / validator;
// it never reimplements them.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

struct FrameGeom {
    uint32_t rounds = 0;
    uint32_t stride_words = 0;
    uint32_t per_rank_cap = 0;
    size_t total_bytes = 0;
    uint32_t row_lo[3]{};
    uint32_t row_count[3]{};
    size_t byte_offsets[3]{};
    size_t byte_lengths[3]{};
    bool planned = false;
};

#define SHIM_DECL(tag)                                                                      \
    const char *tag##_name();                                                              \
    bool tag##_honours_dead_blocks();                                                      \
    FrameGeom tag##_geom(uint32_t rows, bool want_blocks);                                 \
    bool tag##_produce(uint32_t rows, bool blocks, bool corrupt_blocks,                     \
                       std::vector<uint8_t> &wire, std::vector<uint32_t> &lengths);         \
    uint32_t tag##_validate(uint32_t rows, bool receiver_blocks,                            \
                            const std::vector<uint8_t> &wire,                               \
                            const std::vector<uint32_t> &lengths);

SHIM_DECL(base)
SHIM_DECL(c09)
SHIM_DECL(c10)
