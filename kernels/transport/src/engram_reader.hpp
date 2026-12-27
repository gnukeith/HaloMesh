#pragma once

#include "halomesh_transport.h"
#include <linux/io_uring.h>
#include <vector>

namespace hm_transport {

struct EngramCachePlan {
    hm_engram_tier0_config_t pin{};
    uint32_t tier1_rows = 0;  // per layer
};

// Supply the resolved Layer 1 layout and this rank's remaining RAM after
// non-cache allocations, including the registered transport pools.
bool plan_engram_cache(const uint32_t (&columns)[HM_ENGRAM_COLS_PER_RANK],
                       const uint64_t (&starts)[HM_ENGRAM_COLS_PER_RANK],
                       uint32_t rank, uint64_t hot_bytes, uint64_t available_bytes,
                       EngramCachePlan &plan);

// Cumulative per reader. Sample between jobs under the same serialization
// as the reader. Row counts cover gathers, including cancelled lookups.
// wait_ns covers GETEVENTS calls (including submission), not GPU stalls.
struct EngramIoStats {
    uint64_t hit_rows = 0;
    uint64_t miss_rows = 0;
    uint64_t submitted_blocks = 0;
    uint64_t wait_calls = 0;
    uint64_t wait_ns = 0;
};

struct IoRing {
    int fd = -1;
    struct io_uring_params params{};
    void *sq_map = nullptr;
    void *cq_map = nullptr;
    size_t sq_map_sz = 0;
    size_t cq_map_sz = 0;
    bool single_mmap = false;
    struct io_uring_sqe *sqes = nullptr;
    size_t sqes_sz = 0;
    unsigned *sq_head = nullptr;
    unsigned *sq_tail = nullptr;
    unsigned *sq_mask = nullptr;
    unsigned *sq_array = nullptr;
    unsigned *sq_flags = nullptr;
    uint32_t ring_flags = 0;
    bool sqpoll = false;
    unsigned *cq_head = nullptr;
    unsigned *cq_tail = nullptr;
    unsigned *cq_mask = nullptr;
    struct io_uring_cqe *cqes = nullptr;
    unsigned sq_entries = 0;
    unsigned cq_entries = 0;
};

}  // namespace hm_transport

struct hm_engram_reader {
    int file_fd = -1;
    uint64_t file_size = 0;
    hm_transport::IoRing ring{};
    hm_transport::EngramIoStats stats{};
    uint8_t *staging = nullptr;
    uint32_t staging_slots = 0;
    uint32_t staging_capacity = 0;
    uint32_t queue_depth = 0;
    size_t staging_bytes = 0;
    bool failed = false;
    std::vector<uint64_t> blocks_scratch;
    std::vector<size_t> block_run_start;
    struct RowRequest {
        uint64_t row;
        uint32_t index;
    };
    std::vector<RowRequest> row_order;
    struct ProgRequest {
        uint64_t row;
        uint32_t index;
        uint32_t chunk;
    };
    struct ProgBlock {
        uint64_t block;
        uint32_t req_begin;
        uint32_t req_end;
        uint32_t chunk_begin;
        uint32_t chunk_end;
        uint32_t earliest_chunk;
    };
    std::vector<ProgRequest> prog_reqs;
    std::vector<ProgBlock> prog_blocks;
    std::vector<uint32_t> prog_block_chunks;
    std::vector<uint32_t> prog_chunk_pending;
    std::vector<uint8_t> prog_chunk_done;
    std::vector<uint32_t> prog_tmp_chunks;
    std::vector<uint32_t> prog_slot_block;

    uint64_t row_limit() const {
        return (file_size / HM_ENGRAM_BLOCK_BYTES) * HM_ENGRAM_ROWS_PER_BLOCK;
    }

    hm_transport_status_t read_pending(hm_engram_row_t *out, uint64_t timeout_ns);
};
