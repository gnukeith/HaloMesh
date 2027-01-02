#pragma once

#include "halomesh_transport.h"
#include <linux/io_uring.h>
#include <vector>

namespace hm_transport {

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
        uint32_t read_chunk;
        uint32_t late_head;
    };
    /* A later chunk that references a block whose read is still outstanding.
     * The block is read once; this records the extra requests to scatter and
     * the extra chunk to unblock when that single read completes. */
    struct ProgLateRef {
        uint32_t chunk;
        uint32_t req_begin;
        uint32_t req_end;
        uint32_t next;
    };
    std::vector<ProgRequest> prog_reqs;
    std::vector<ProgBlock> prog_blocks;
    std::vector<uint32_t> prog_block_chunks;
    std::vector<uint32_t> prog_chunk_pending;
    std::vector<uint8_t> prog_chunk_done;
    std::vector<uint32_t> prog_tmp_chunks;
    std::vector<uint32_t> prog_slot_block;
    std::vector<uint32_t> prog_chunk_begin;
    std::vector<uint8_t> prog_block_done;
    std::vector<ProgLateRef> prog_late_refs;
    std::vector<uint64_t> prog_block_keys;
    std::vector<uint32_t> prog_block_vals;
    uint64_t prog_block_mask = 0;
    std::vector<uint64_t> prog_retire_keys;
    std::vector<uint32_t> prog_retire_vals;
    uint64_t prog_retire_mask = 0;
    uint32_t prog_retire_count = 0;
    uint32_t prog_retire_cap = 0;
    std::vector<uint32_t> prog_retire_rows;
    std::vector<uint32_t> prog_retire_stage;
    std::vector<uint32_t> prog_retire_page;
    std::vector<uint32_t> prog_stage_owner;
    std::vector<uint32_t> prog_page_owner;
    std::vector<uint8_t> prog_page_bytes;
    uint32_t prog_page_next = 0;
    uint32_t prog_page_cap = 0;
    std::vector<uint64_t> prog_future_keys;
    std::vector<uint32_t> prog_future_last;
    std::vector<uint64_t> prog_future_bloom;
    uint64_t prog_future_mask = 0;
    uint32_t prog_future_cap = 0;
    uint32_t prog_future_count = 0;

    uint64_t row_limit() const {
        return (file_size / HM_ENGRAM_BLOCK_BYTES) * HM_ENGRAM_ROWS_PER_BLOCK;
    }

    hm_transport_status_t read_pending(hm_engram_row_t *out, uint64_t timeout_ns);
};
