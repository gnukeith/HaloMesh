#!/usr/bin/env python3
"""Hand-merge c08 direct-frame production into the c05-r2-applied forward.cpp.

Splices by unique anchors so no production text is retyped.
"""
import sys

path = sys.argv[1]
src = open(path).read()

A = "    // Sync before reading sticky device_error (never cleared here) and before reusing gather_buf.\n"
B = "    uint32_t raw_err = 0;\n"
C = "    const uint32_t n_chunks = dist_idx::chunk_count(count, wire_blocks, kGatherBytes);\n"
D = "        auto st = allgather_index_chunk(e, cp.byte_offsets, cp.byte_lengths, e.gather_buf);\n"
E = ("        if (c + 1u < n_chunks && hipStreamSynchronize(stream) != hipSuccess) {\n"
     "            root.fabric_fatal.store(true, std::memory_order_release);\n"
     "            return HM_ENGINE_E_HIP;\n"
     "        }\n")

REGION1 = """    // Direct frame production: scatter this rank's own IDs straight into the mapped
    // wire frame at the published stride. No host staging, no CPU repack. The copy
    // engine writes only the ID payload; the per-row status word is stamped by the
    // host after the publication fence, so the two never touch the frame together.
    // The stride and the block payload both follow wire_blocks, never candidates: a
    // dead chunk still has candidates == true but publishes a half-stride frame.
    auto produce = [&](const dist_idx::ChunkPlan &p) {
        const uint32_t rows = p.row_count[me];
        if (local_status || !rows) return true;
        const size_t src_off = size_t(base) + row + p.row_lo[me];
        const size_t sb = dist_idx::stride_bytes(wire_blocks);
        auto *frame = reinterpret_cast<uint32_t *>(e.gather_buf + p.byte_offsets[me]);
        return hipMemcpy2DAsync(frame + 1, sb, e.topk_pos + src_off * kIndexTopK,
                                kIndexTopK * sizeof(uint32_t), kIndexTopK * sizeof(uint32_t),
                                rows, hipMemcpyDeviceToDevice, stream) == hipSuccess &&
               (!wire_blocks ||
                hipMemcpy2DAsync(frame + 1 + kIndexTopK, sb,
                                 e.cand_ids + src_off * kCandidateBlocks,
                                 kCandidateBlocks * sizeof(uint32_t),
                                 kCandidateBlocks * sizeof(uint32_t), rows,
                                 hipMemcpyDeviceToDevice, stream) == hipSuccess);
    };
    const uint32_t n_chunks = dist_idx::chunk_count(count, wire_blocks, kGatherBytes);
    dist_idx::ChunkPlan cp{};
    if (n_chunks && !dist_idx::build_chunk_plan(count, wire_blocks, 0, kGatherBytes, cp))
        return HM_ENGINE_E_PROTOCOL;
    if (!produce(cp)) {
        root.fabric_fatal.store(true, std::memory_order_release);
        return HM_ENGINE_E_HIP;
    }
    // Publication fence for round 0. It still precedes the read of sticky device_error
    // (never cleared here), and it retires the previous call's peer uploads before this
    // call's validation rewrites the peer slots. It is no longer a "before reusing
    // gather_buf" barrier: round 0's ID payload is written into gather_buf by the copy
    // engine *before* this fence, and this fence is what makes that write visible to
    // the host before it stamps the per-row status words.
"""

REGION2 = """    if (!n_chunks) return HM_ENGINE_E_CAPACITY;
    // A dead chunk's blocks never reach the wire, so validate_chunk_frames cannot
    // discover a violation in them. It is folded into the frame status word instead,
    // which is what every rank reads. Kept out of local_status so the failure line's
    // local= field stays exactly what the pristine code printed.
    uint32_t dead_status = 0;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        if (c) {
            if (!dist_idx::build_chunk_plan(count, wire_blocks, c, kGatherBytes, cp))
                return HM_ENGINE_E_PROTOCOL;
            if (!produce(cp)) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
            // Publication fence. It also retires the previous round's peer uploads
            // before this round's validation rewrites the peer slots.
            if (hipStreamSynchronize(stream) != hipSuccess) {
                root.fabric_fatal.store(true, std::memory_order_release);
                return HM_ENGINE_E_HIP;
            }
        }
        const uint32_t my_rows = cp.row_count[me];
        if (candidates && !wire_blocks && !local_status && my_rows) {
            // Dead chunk: the blocks stay off the wire, so validate them here in
            // slices that fit the second peer slot and fold any violation into
            // the frame status word. Every rank still sees every rank's status.
            // This runs after the publication fence, so the previous round's peer
            // uploads out of this slot have already retired.
            uint32_t *stage = e.dist_idx_buf.data() + dist_idx::kPeerSlotWords;
            const size_t src_off = size_t(base) + row + cp.row_lo[me];
            for (uint32_t done = 0; done < my_rows && !dead_status;) {
                const uint32_t m = std::min(dist_idx::kBlockStageRows, my_rows - done);
                if (hipMemcpyAsync(stage, e.cand_ids + (src_off + done) * kCandidateBlocks,
                                   size_t(m) * kCandidateBlocks * sizeof(uint32_t),
                                   hipMemcpyDeviceToHost, stream) != hipSuccess ||
                    hipStreamSynchronize(stream) != hipSuccess) {
                    root.fabric_fatal.store(true, std::memory_order_release);
                    return HM_ENGINE_E_HIP;
                }
                for (uint32_t i = 0; i < m && !dead_status; ++i)
                    if (!dist_idx::validate_block_list(stage + size_t(i) * kCandidateBlocks,
                                                      lengths[cp.row_lo[me] + done + i]))
                        dead_status |= dist_idx::kStatusProtocol;
                done += m;
            }
        }
        auto *local_frame = reinterpret_cast<uint32_t *>(e.gather_buf + cp.byte_offsets[me]);
        const size_t frame_words = cp.byte_lengths[me] / sizeof(uint32_t);
        const uint32_t frame_status = local_status | dead_status;
        // A nonzero status pads the whole frame and reads no ID, exactly as before.
        const bool framed = frame_status
            ? dist_idx::pack_frame(wire_blocks, frame_status, my_rows, nullptr, nullptr,
                                   local_frame, frame_words)
            : dist_idx::stamp_frame_status(wire_blocks, my_rows, local_frame, frame_words);
        if (!framed) return HM_ENGINE_E_PROTOCOL;
"""

def one(hay, needle, label):
    n = hay.count(needle)
    if n != 1:
        sys.exit(f"anchor {label}: expected 1 occurrence, found {n}")
    return hay.index(needle)

# Region 2 first: REGION1 itself contains the n_chunks declaration, so splicing it
# before removing the c05-r2 declaration would make anchor C ambiguous.
ic = one(src, C, "C")
id_ = one(src, D, "D")
if id_ < ic:
    sys.exit("anchor D precedes C")
src = src[:ic] + REGION2 + src[id_:]

ia = one(src, A, "A")
ib = one(src, B, "B")
if ib < ia:
    sys.exit("anchor B precedes A")
src = src[:ia] + REGION1 + src[ib:]

one(src, E, "E")
src = src.replace(E, "", 1)

open(path, "w").write(src)
print("merged", path)
