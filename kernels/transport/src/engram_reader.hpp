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
    size_t staging_bytes = 0;
    bool failed = false;
    std::vector<uint64_t> blocks_scratch;
    std::vector<size_t> block_run_start;
    struct RowRequest {
        uint64_t row;
        uint32_t index;
    };
    std::vector<RowRequest> row_order;

    uint64_t row_limit() const {
        return (file_size / HM_ENGRAM_BLOCK_BYTES) * HM_ENGRAM_ROWS_PER_BLOCK;
    }

    hm_transport_status_t read_pending(hm_engram_row_t *out, uint64_t timeout_ns);
};
