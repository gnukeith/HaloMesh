/* ---------------------------------------------------------------------- */
/* Per-chunk streaming support                                            */
/* ---------------------------------------------------------------------- */

/* Open-addressing block -> read-block index, used so a block shared by two
 * chunks is still read exactly once. Linear probing over a power-of-two table
 * sized to at least twice the largest possible live entry count, so an empty
 * slot always exists and probing terminates. */
bool prog_map_reset(hm_engram_reader_t *r, uint64_t min_capacity) {
    uint64_t cap = 16;
    while (cap < min_capacity) cap <<= 1;
    if (cap > (1ULL << 32)) {
        return false;
    }
    r->prog_block_keys.assign(static_cast<size_t>(cap), UINT64_MAX);
    r->prog_block_vals.assign(static_cast<size_t>(cap), 0u);
    r->prog_block_mask = cap - 1u;
    return true;
}

bool prog_map_find(const hm_engram_reader_t *r, uint64_t block, uint32_t *out) {
    if (r->prog_block_keys.empty()) {
        return false;
    }
    uint64_t i = mix64(block) & r->prog_block_mask;
    for (;;) {
        const uint64_t key = r->prog_block_keys[static_cast<size_t>(i)];
        if (key == UINT64_MAX) {
            return false;
        }
        if (key == block) {
            if (out != nullptr) {
                *out = r->prog_block_vals[static_cast<size_t>(i)];
            }
            return true;
        }
        i = (i + 1u) & r->prog_block_mask;
    }
}

void prog_map_insert(hm_engram_reader_t *r, uint64_t block, uint32_t value) {
    uint64_t i = mix64(block) & r->prog_block_mask;
    for (;;) {
        uint64_t &key = r->prog_block_keys[static_cast<size_t>(i)];
        if (key == UINT64_MAX || key == block) {
            key = block;
            r->prog_block_vals[static_cast<size_t>(i)] = value;
            return;
        }
        i = (i + 1u) & r->prog_block_mask;
    }
}

/* Validate one request's slot padding and scatter its payload out of a
 * completed page. Returns false when the slot padding is not zero. */
bool prog_scatter_one(
    const hm_engram_reader_t *r,
    uint32_t req_index,
    const uint8_t *page,
    const ProgressiveRowSink &sink) {
    const hm_engram_reader_t::ProgRequest &req = r->prog_reqs[req_index];
    const uint8_t *payload =
        page + (req.row % HM_ENGRAM_ROWS_PER_BLOCK) * HM_ENGRAM_ROW_SLOT_BYTES;
    for (uint32_t p = 0; p < HM_ENGRAM_SLOT_PAD_BYTES; ++p) {
        if (payload[HM_ENGRAM_WEIGHT_BYTES + HM_ENGRAM_SCALE_BYTES + p] != 0) {
            return false;
        }
    }
    sink.set_row(req.index, req.row);
    std::memcpy(sink.payload(req.index), payload, HM_ENGRAM_ROW_SLOT_BYTES);
    return true;
}

hm_transport_status_t gather_8col_progressive_impl(
    hm_engram_reader_t *reader,
    const hm_engram_tier0_t *tier0,
    hm_engram_cache_t *tier1,
    const uint64_t *local_rows,
    uint32_t token_count,
    uint32_t chunk_rows,
    const ProgressiveRowSink &sink,
    uint64_t timeout_ns,
    uint32_t *ready_rows,
    hm_engram_chunk_callback_t on_chunk,
    void *cb_ctx,
    const uint32_t *cancel_flag) {
    if (local_rows == nullptr || token_count == 0 || ready_rows == nullptr) {
        return HM_TRANSPORT_E_INVALID;
    }
    try {
        uint64_t total64 =
            static_cast<uint64_t>(token_count) * HM_ENGRAM_COLS_PER_RANK;
        if (total64 > UINT32_MAX) {
            return HM_TRANSPORT_E_CAPACITY;
        }
        uint32_t total = static_cast<uint32_t>(total64);
        const uint32_t run_chunk =
            chunk_rows == 0 ? kDefaultEngramChunkRows : chunk_rows;
        const uint64_t num_chunks64 =
            (static_cast<uint64_t>(token_count) + run_chunk - 1) / run_chunk;
        if (num_chunks64 == 0 || num_chunks64 > UINT32_MAX) {
            return HM_TRANSPORT_E_INVALID;
        }
        const uint32_t num_chunks = static_cast<uint32_t>(num_chunks64);
        __atomic_store_n(ready_rows, 0u, __ATOMIC_RELEASE);
        hm_engram_reader_t *r = reader;
        const uint64_t block_div =
            static_cast<uint64_t>(HM_ENGRAM_COLS_PER_RANK) * run_chunk;

        if (r == nullptr) {
            /* No reader: every row must be served from Tier-0 or Tier-1. */
            for (uint32_t idx = 0; idx < total; ++idx) {
                const uint64_t row = local_rows[idx];
                sink.set_row(idx, row);
                const uint8_t *p = tier0 ? hm_engram_tier0_peek(tier0, row) : nullptr;
                if (p) {
                    std::memcpy(sink.payload(idx), p, HM_ENGRAM_ROW_SLOT_BYTES);
                    continue;
                }
                if (tier1) {
                    int hit = 0;
                    hm_transport_status_t st =
                        hm_engram_cache_lookup(tier1, row, sink.payload(idx), &hit);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    if (hit) {
                        continue;
                    }
                }
                return HM_TRANSPORT_E_INVALID;
            }
            for (uint32_t c = 0; c < num_chunks; ++c) {
                uint64_t end64 = static_cast<uint64_t>(c + 1u) * run_chunk;
                uint32_t done = end64 >= token_count
                                    ? token_count
                                    : static_cast<uint32_t>(end64);
                __atomic_store_n(ready_rows, done, __ATOMIC_RELEASE);
                if (on_chunk != nullptr && on_chunk(done, cb_ctx) != 0) {
                    return HM_TRANSPORT_E_CANCELLED;
                }
                if (cancel_flag != nullptr &&
                    __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0) {
                    return HM_TRANSPORT_E_CANCELLED;
                }
            }
            return HM_TRANSPORT_OK;
        }

        r->prog_reqs.clear();
        r->prog_blocks.clear();
        r->prog_block_chunks.clear();
        r->prog_block_done.clear();
        r->prog_late_refs.clear();
        r->prog_chunk_begin.assign(static_cast<size_t>(num_chunks) + 1u, 0u);
        r->prog_chunk_pending.assign(num_chunks, 0);
        r->prog_chunk_done.assign(num_chunks, 0);
        if (!prog_map_reset(r, 2u * static_cast<uint64_t>(total))) {
            return HM_TRANSPORT_E_CAPACITY;
        }

        uint32_t published_chunks = 0;
        bool cancelled = false;
        bool reads_seen = false;
        auto publish_ready = [&]() -> bool {
            while (published_chunks < num_chunks &&
                   r->prog_chunk_done[published_chunks] != 0) {
                ++published_chunks;
                uint64_t end64 =
                    static_cast<uint64_t>(published_chunks) * run_chunk;
                uint32_t done = end64 >= token_count
                                    ? token_count
                                    : static_cast<uint32_t>(end64);
                __atomic_store_n(ready_rows, done, __ATOMIC_RELEASE);
                if (on_chunk != nullptr && on_chunk(done, cb_ctx) != 0) {
                    cancelled = true;
                    return false;
                }
                if (cancel_flag != nullptr &&
                    __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0) {
                    cancelled = true;
                    return false;
                }
            }
            return true;
        };

        /* Prepare exactly one chunk: scan its rows, sort its requests by
         * (row, index), group them into blocks and append the blocks that are
         * new to the global read list. Chunk c covers the contiguous index
         * range [c * block_div, (c + 1) * block_div), so no partition pass is
         * needed. Blocks appended chunk by chunk come out in exactly the
         * (earliest_chunk, block) order the whole-step sort produced. */
        auto prepare_chunk = [&](uint32_t c) -> hm_transport_status_t {
            const uint64_t begin64 = static_cast<uint64_t>(c) * block_div;
            const uint64_t end64 = begin64 + block_div;
            const uint32_t begin =
                begin64 >= total ? total : static_cast<uint32_t>(begin64);
            const uint32_t end =
                end64 >= total ? total : static_cast<uint32_t>(end64);
            const uint32_t req_begin = static_cast<uint32_t>(r->prog_reqs.size());
            r->prog_chunk_begin[c] = req_begin;
            for (uint32_t idx = begin; idx < end; ++idx) {
                const uint64_t row = local_rows[idx];
                if (row >= r->row_limit()) {
                    return HM_TRANSPORT_E_BAD_LAYOUT;
                }
                sink.set_row(idx, row);
                const uint8_t *p = tier0 ? hm_engram_tier0_peek(tier0, row) : nullptr;
                if (p) {
                    std::memcpy(sink.payload(idx), p, HM_ENGRAM_ROW_SLOT_BYTES);
                    continue;
                }
                if (tier1) {
                    int hit = 0;
                    hm_transport_status_t st =
                        hm_engram_cache_lookup(tier1, row, sink.payload(idx), &hit);
                    if (st != HM_TRANSPORT_OK) {
                        return st;
                    }
                    if (hit) {
                        continue;
                    }
                }
                r->prog_reqs.push_back({row, idx, c});
            }
            const uint32_t req_end = static_cast<uint32_t>(r->prog_reqs.size());
            r->prog_chunk_begin[c + 1u] = req_end;
            if (req_end == req_begin) {
                r->prog_chunk_done[c] = 1;
                return HM_TRANSPORT_OK;
            }
            if (!reads_seen) {
                reads_seen = true;
                if (r->failed) {
                    return HM_TRANSPORT_E_FATAL;
                }
            }
            std::sort(r->prog_reqs.begin() + req_begin,
                      r->prog_reqs.begin() + req_end,
                      [](const hm_engram_reader_t::ProgRequest &a,
                         const hm_engram_reader_t::ProgRequest &b) {
                          if (a.row != b.row) return a.row < b.row;
                          return a.index < b.index;
                      });
            size_t pos = req_begin;
            while (pos < req_end) {
                const uint64_t block =
                    r->prog_reqs[pos].row / HM_ENGRAM_ROWS_PER_BLOCK;
                const uint32_t group_begin = static_cast<uint32_t>(pos);
                while (pos < req_end &&
                       r->prog_reqs[pos].row / HM_ENGRAM_ROWS_PER_BLOCK == block) {
                    ++pos;
                }
                const uint32_t group_end = static_cast<uint32_t>(pos);
                uint32_t existing = 0;
                if (prog_map_find(r, block, &existing) &&
                    r->prog_block_done[existing] == 0) {
                    /* The first read of this block is still outstanding, so its
                     * page will still be in its staging slot when it lands. */
                    hm_engram_reader_t::ProgLateRef lr{};
                    lr.chunk = c;
                    lr.req_begin = group_begin;
                    lr.req_end = group_end;
                    lr.next = r->prog_blocks[existing].late_head;
                    r->prog_late_refs.push_back(lr);
                    r->prog_blocks[existing].late_head =
                        static_cast<uint32_t>(r->prog_late_refs.size() - 1u);
                    if (r->prog_chunk_pending[c] != UINT32_MAX) {
                        ++r->prog_chunk_pending[c];
                    }
                    continue;
                }
                /* Either the block is new to this step, or its earlier read has
                 * already completed and the staging slot has been recycled. A
                 * recycled slot cannot be scattered again, so the block gets a
                 * top-up read rather than a stale page. */
                const uint32_t chunk_begin =
                    static_cast<uint32_t>(r->prog_block_chunks.size());
                r->prog_block_chunks.push_back(c);
                if (r->prog_chunk_pending[c] != UINT32_MAX) {
                    ++r->prog_chunk_pending[c];
                }
                hm_engram_reader_t::ProgBlock desc{};
                desc.block = block;
                desc.req_begin = group_begin;
                desc.req_end = group_end;
                desc.chunk_begin = chunk_begin;
                desc.chunk_end = chunk_begin + 1u;
                desc.earliest_chunk = c;
                desc.late_head = UINT32_MAX;
                prog_map_insert(r, block,
                                static_cast<uint32_t>(r->prog_blocks.size()));
                r->prog_blocks.push_back(desc);
                r->prog_block_done.push_back(0);
            }
            return HM_TRANSPORT_OK;
        };

        uint32_t next_chunk = 0;
        const uint32_t qd = std::min<uint32_t>(
            r->queue_depth,
            std::min<uint32_t>(r->staging_capacity, r->ring.sq_entries));
        if (qd == 0) {
            r->failed = true;
            return HM_TRANSPORT_E_IO;
        }
        r->prog_slot_block.assign(qd, UINT32_MAX);
        const uint64_t start = now_ns();
        const uint64_t timeout = timeout_ns == 0 ? 5000000000ULL : timeout_ns;
        const uint64_t deadline = start + std::min(timeout, UINT64_MAX - start);
        size_t next_block = 0;
        uint32_t in_flight = 0;
        hm_transport_status_t error = HM_TRANSPORT_OK;
        unsigned cq_head = __atomic_load_n(r->ring.cq_head, __ATOMIC_RELAXED);
        unsigned sq_tail = __atomic_load_n(r->ring.sq_tail, __ATOMIC_ACQUIRE);
        for (;;) {
            const unsigned cq_tail = __atomic_load_n(r->ring.cq_tail, __ATOMIC_ACQUIRE);
            while (cq_head != cq_tail) {
                struct io_uring_cqe *cqe =
                    &r->ring.cqes[cq_head & *r->ring.cq_mask];
                const uint32_t slot = static_cast<uint32_t>(cqe->user_data);
                ++cq_head;
                if (slot >= qd || r->prog_slot_block[slot] == UINT32_MAX) {
                    error = HM_TRANSPORT_E_IO;
                    r->failed = true;
                    break;
                }
                const uint32_t block_idx = r->prog_slot_block[slot];
                r->prog_slot_block[slot] = UINT32_MAX;
                if (in_flight > 0) --in_flight;
                if (error != HM_TRANSPORT_OK || cancelled) {
                    continue;
                }
                if (cqe->res != static_cast<int32_t>(HM_ENGRAM_BLOCK_BYTES)) {
                    error = cqe->res >= 0 ? HM_TRANSPORT_E_SHORT_READ
                                          : HM_TRANSPORT_E_IO;
                    r->failed = true;
                    continue;
                }
                uint8_t *page =
                    r->staging + static_cast<size_t>(slot) * HM_ENGRAM_BLOCK_BYTES;
                const uint8_t *trail =
                    page + HM_ENGRAM_ROWS_PER_BLOCK * HM_ENGRAM_ROW_SLOT_BYTES;
                bool bad = false;
                for (uint32_t p = 0; p < HM_ENGRAM_TRAILING_PAD_BYTES; ++p) {
                    if (trail[p] != 0) {
                        bad = true;
                        break;
                    }
                }
                const hm_engram_reader_t::ProgBlock &b = r->prog_blocks[block_idx];
                if (!bad) {
                    for (uint32_t ri = b.req_begin; ri < b.req_end; ++ri) {
                        if (!prog_scatter_one(r, ri, page, sink)) {
                            bad = true;
                            break;
                        }
                    }
                }
                for (uint32_t ref = b.late_head; ref != UINT32_MAX && !bad;
                     ref = r->prog_late_refs[ref].next) {
                    const hm_engram_reader_t::ProgLateRef &lr =
                        r->prog_late_refs[ref];
                    for (uint32_t ri = lr.req_begin; ri < lr.req_end; ++ri) {
                        if (!prog_scatter_one(r, ri, page, sink)) {
                            bad = true;
                            break;
                        }
                    }
                }
                if (bad) {
                    error = HM_TRANSPORT_E_BAD_LAYOUT;
                    r->failed = true;
                    continue;
                }
                for (uint32_t ci = b.chunk_begin; ci < b.chunk_end; ++ci) {
                    const uint32_t chunk = r->prog_block_chunks[ci];
                    if (r->prog_chunk_pending[chunk] > 0) {
                        --r->prog_chunk_pending[chunk];
                        if (r->prog_chunk_pending[chunk] == 0) {
                            r->prog_chunk_done[chunk] = 1;
                        }
                    }
                }
                for (uint32_t ref = b.late_head; ref != UINT32_MAX;
                     ref = r->prog_late_refs[ref].next) {
                    const uint32_t chunk = r->prog_late_refs[ref].chunk;
                    if (r->prog_chunk_pending[chunk] > 0) {
                        --r->prog_chunk_pending[chunk];
                        if (r->prog_chunk_pending[chunk] == 0) {
                            r->prog_chunk_done[chunk] = 1;
                        }
                    }
                }
                r->prog_block_done[block_idx] = 1;
                if (!publish_ready()) {
                    // cancelled is set; remaining CQEs are drained without scatter
                }
            }
            __atomic_store_n(r->ring.cq_head, cq_head, __ATOMIC_RELEASE);
            if (error != HM_TRANSPORT_OK || cancelled) {
                if (in_flight == 0) break;
            } else {
                /* Prepare the next chunk before the queue is refilled, so the
                 * device keeps working while the host keeps preparing. A chunk
                 * is only published once this step is known to have reads, so a
                 * poisoned reader still returns HM_TRANSPORT_E_FATAL without
                 * exposing anything. */
                if (next_chunk < num_chunks) {
                    const hm_transport_status_t pst = prepare_chunk(next_chunk);
                    ++next_chunk;
                    if (pst != HM_TRANSPORT_OK) {
                        error = pst;
                    } else if (!r->failed || next_chunk >= num_chunks) {
                        if (!publish_ready()) {
                            // cancelled is set; in-flight reads are drained below
                        }
                    }
                } else if (!publish_ready()) {
                    // cancelled is set; in-flight reads are drained below
                }
                if (error == HM_TRANSPORT_OK && !cancelled &&
                    cancel_flag != nullptr &&
                    __atomic_load_n(cancel_flag, __ATOMIC_ACQUIRE) != 0) {
                    cancelled = true;
                    if (in_flight == 0) break;
                }
            }
            if (error == HM_TRANSPORT_OK && !cancelled &&
                next_block < r->prog_blocks.size()) {
                const uint64_t now = now_ns();
                if (now >= deadline) {
                    error = HM_TRANSPORT_E_TIMEOUT;
                    r->failed = true;
                } else {
                    unsigned submitted = 0;
                    const unsigned sq_head =
                        __atomic_load_n(r->ring.sq_head, __ATOMIC_ACQUIRE);
                    const unsigned used = sq_tail - sq_head;
                    const unsigned sq_capacity =
                        r->ring.sq_entries > used ? r->ring.sq_entries - used : 0u;
                    for (uint32_t slot = 0;
                         slot < qd && next_block < r->prog_blocks.size() &&
                         submitted < sq_capacity;
                         ++slot) {
                        if (r->prog_slot_block[slot] != UINT32_MAX) continue;
                        const unsigned idx = sq_tail & *r->ring.sq_mask;
                        struct io_uring_sqe *sqe = &r->ring.sqes[idx];
                        std::memset(sqe, 0, sizeof(*sqe));
                        sqe->opcode = IORING_OP_READ_FIXED;
                        sqe->flags = IOSQE_FIXED_FILE;
                        sqe->fd = 0;
                        sqe->off = r->prog_blocks[next_block].block *
                                   static_cast<uint64_t>(HM_ENGRAM_BLOCK_BYTES);
                        sqe->addr = reinterpret_cast<uint64_t>(
                            r->staging +
                            static_cast<size_t>(slot) * HM_ENGRAM_BLOCK_BYTES);
                        sqe->len = HM_ENGRAM_BLOCK_BYTES;
                        sqe->buf_index = 0;
                        sqe->user_data = slot;
                        r->ring.sq_array[idx] = idx;
                        r->prog_slot_block[slot] =
                            static_cast<uint32_t>(next_block);
                        ++sq_tail;
                        ++next_block;
                        ++submitted;
                        ++in_flight;
                    }
                    if (submitted > 0) {
                        __atomic_store_n(r->ring.sq_tail, sq_tail, __ATOMIC_RELEASE);
                        const int rc = submit_sqes(r->ring, submitted);
                        if (rc < 0 || static_cast<unsigned>(rc) != submitted) {
                            error = HM_TRANSPORT_E_IO;
                            r->failed = true;
                        }
                    } else if (in_flight == 0) {
                        error = HM_TRANSPORT_E_IO;
                        r->failed = true;
                    }
                }
            }
            if (error == HM_TRANSPORT_OK && !cancelled &&
                in_flight == 0 && next_block >= r->prog_blocks.size() &&
                next_chunk >= num_chunks) {
                break;
            }
            if ((error != HM_TRANSPORT_OK || cancelled) && in_flight == 0) {
                break;
            }
            uint64_t now = now_ns();
            if (now >= deadline) {
                if (error == HM_TRANSPORT_OK) {
                    error = HM_TRANSPORT_E_TIMEOUT;
                    r->failed = true;
                }
                break;
            }
            if (in_flight == 0) {
                /* Nothing outstanding: never block, there is preparation or
                 * submission left to do. */
                continue;
            }
            uint64_t rem = deadline - now;
            if (cancel_flag != nullptr && rem > 1000000ULL) rem = 1000000ULL;
            if ((error != HM_TRANSPORT_OK || cancelled) && rem > 1000000ULL) {
                rem = 1000000ULL;
            }
            struct __kernel_timespec ts;
            ts.tv_sec = static_cast<__s64>(rem / 1000000000ULL);
            ts.tv_nsec = static_cast<__s64>(rem % 1000000000ULL);
            struct io_uring_getevents_arg arg;
            std::memset(&arg, 0, sizeof(arg));
            arg.ts = reinterpret_cast<uint64_t>(&ts);
            const int rc = uring_enter_ext(
                r->ring.fd, 0, 1,
                IORING_ENTER_GETEVENTS | IORING_ENTER_EXT_ARG, &arg,
                sizeof(arg));
            if (rc < 0) {
                if (errno == EINTR) continue;
                if (errno == ETIME || errno == ETIMEDOUT) continue;
                error = HM_TRANSPORT_E_IO;
                r->failed = true;
                break;
            }
        }
        if (error != HM_TRANSPORT_OK) {
            return error;
        }
        if (cancelled) {
            return HM_TRANSPORT_E_CANCELLED;
        }
        if (!publish_ready()) {
            return HM_TRANSPORT_E_CANCELLED;
        }
        if (published_chunks != num_chunks || in_flight != 0 ||
            next_block != r->prog_blocks.size() || next_chunk != num_chunks) {
            r->failed = true;
            return HM_TRANSPORT_E_FATAL;
        }
        if (tier1 == nullptr) {
            return HM_TRANSPORT_OK;
        }
        /* The per-chunk runs are each sorted by (row, index); merge them back
         * into one globally sorted run so the Tier-1 publish still walks rows in
         * ascending order and leaves the S3-FIFO state identical to the
         * whole-step sort. O(N log chunks), and off the first-read path. */
        if (num_chunks > 1u) {
            for (uint32_t width = 1u; width < num_chunks; width <<= 1) {
                for (uint32_t c = 0; c + width < num_chunks; c += 2u * width) {
                    const uint32_t lo = r->prog_chunk_begin[c];
                    const uint32_t mid = r->prog_chunk_begin[c + width];
                    const uint32_t hi = r->prog_chunk_begin[
                        std::min(c + 2u * width, num_chunks)];
                    if (lo < mid && mid < hi) {
                        std::inplace_merge(
                            r->prog_reqs.begin() + lo,
                            r->prog_reqs.begin() + mid,
                            r->prog_reqs.begin() + hi,
                            [](const hm_engram_reader_t::ProgRequest &a,
                               const hm_engram_reader_t::ProgRequest &b) {
                                if (a.row != b.row) return a.row < b.row;
                                return a.index < b.index;
                            });
                    }
                }
            }
        }
        uint64_t previous = UINT64_MAX;
        for (const auto &req : r->prog_reqs) {
            if (req.row == previous) continue;
            hm_transport_status_t st =
                hm_engram_cache_put(tier1, req.row, sink.payload(req.index));
            if (st != HM_TRANSPORT_OK) {
                return st;
            }
            previous = req.row;
        }
        return HM_TRANSPORT_OK;
    } catch (...) {
        return HM_TRANSPORT_E_CAPACITY;
    }
}
