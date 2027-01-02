// Pod-13 independent reviewer tests for cross-building vision transfers on pre17.
//
// Covers integration seams that the peer tests do not assert together:
//  * cache-key / policy-bit separation across strict, DPP v2, V1b and WMMA;
//  * DPP+WMMA fail-closed validation before any launch or copy;
//  * P01-compatible epoch/pin/scrub behavior while a 1-layer vision stage is
//    live, including a purge of a different scope and a step cancellation;
//  * shard release clearing every TensorRef::local field, not only ptr/bytes.
//
// CPU-only; no HIP device is opened. Link with the runtime objects and
// --wrap=hm_rdma_engine_exchange_inline --wrap=hm_rdma_broadcast_bytes.
#include "vision_host.hpp"
#include "vision_order.hpp"
#include "vision_shard.hpp"
#include "vision_v1b.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace hmrt;

void reset_flags() {
    unsetenv("HALOMESH_VISION_DPP_V2");
    unsetenv("HALOMESH_VISION_V1B_FUSED");
}

void check_v1b_strict_classification() {
    using namespace hmrt::vision_v1b;
    using namespace hmrt::vision_order;
    // V1b keeps the baseline m<=16 launch_rows tail guard and m>16 WMMA order;
    // the two exact-path flags stay in the same [1a] contract, separate from
    // the deprecated 1-term WMMA policy bit.
    CHECK(split_vision_rows(16u).wmma_rows == 0u && split_vision_rows(16u).tail_rows == 16u);
    CHECK(split_vision_rows(17u).wmma_rows == 17u && split_vision_rows(17u).tail_rows == 0u);
    CHECK(split_vision_rows(2048u).wmma_rows == 2048u && split_vision_rows(2048u).tail_rows == 0u);
    CHECK(split_vision_rows(2050u).wmma_rows == 2048u && split_vision_rows(2050u).tail_rows == 2u);
    CHECK(aligner_uses_wmma(16u) == false && aligner_uses_wmma(17u));
    CHECK(v1b_dispatches(10240u, 1024u) == 164u);
    CHECK(use_large_tile(256u) == false && use_large_tile(257u));
    for (unsigned lane = 0; lane < 16u; ++lane)
        CHECK(inv_group(group(lane)) == lane);
    constexpr size_t legacy_scratch = 13504ull * 10240ull + 18432ull * 1024ull +
                                      39424ull * 2048ull + 4096ull;
    CHECK(plan_scratch(10240u, 1024u).total_bytes <= legacy_scratch);
}

unsigned policy_for(unsigned dpp, unsigned v1b, unsigned wmma = 0) {
    return wmma | (dpp << 1) | (v1b << 2);
}

void check_policy_keys() {
    reset_flags();
    Fixture base;
    auto &img = base.e.pending_images.at(7).front();
    std::array<PrefixDigest, 5> keys;
    const unsigned policies[5] = {0u, 1u, 2u, 4u, 6u};
    for (unsigned i = 0; i < keys.size(); ++i) {
        CHECK(vision_key(img, base.e.manifest, policies[i], keys[i]));
        for (unsigned j = 0; j < i; ++j)
            CHECK(std::memcmp(keys[i].data(), keys[j].data(), keys[i].size()) != 0);
    }
}

void check_flag_matrix_and_cache_hits() {
    for (unsigned dpp = 0; dpp <= 1; ++dpp) {
        for (unsigned v1b = 0; v1b <= 1; ++v1b) {
            reset_flags();
            setenv("HALOMESH_VISION_DPP_V2", dpp ? "1" : "0", 1);
            setenv("HALOMESH_VISION_V1B_FUSED", v1b ? "1" : "0", 1);
            Fixture f;
            auto &e = f.e;
            e.vision_cache.capacity = 1;
            e.vision_cache.data = f.cache.data();
            auto &img = e.pending_images.at(7).front();
            const unsigned expected_policy = policy_for(dpp, v1b);
            PrefixDigest expected;
            CHECK(vision_key(img, e.manifest, expected_policy, expected));

            const unsigned uploads_before = uploads;
            const unsigned copies_before = copies;
            const unsigned launches_before = launches;
            int h = 0, w = 0;
            CHECK(vision_embed(e, img, 0, 1024, h, w) == HM_ENGINE_OK);
            CHECK(uploads == uploads_before + 1);
            CHECK(copies == copies_before + 1);
            CHECK(launches > launches_before);
            CHECK(e.vision_cache.entries[0].used == 1);
            CHECK(std::memcmp(e.vision_cache.entries[0].digest.data(), expected.data(),
                              expected.size()) == 0);
            CHECK(std::all_of(f.scratch.begin(), f.scratch.end(), [](auto x) { return !x; }));
            CHECK(std::all_of(f.upload.begin(), f.upload.end(), [](auto x) { return !x; }));

            const unsigned uploads_after = uploads;
            const unsigned copies_after = copies;
            const unsigned launches_after = launches;
            int h2 = 0, w2 = 0;
            CHECK(vision_embed(e, img, 0, 1024, h2, w2) == HM_ENGINE_OK);
            CHECK(h2 == h && w2 == w);
            CHECK(uploads == uploads_after);
            CHECK(launches == launches_after);
            CHECK(copies == copies_after + 1);
            CHECK(e.vision_cache.entries[0].used == 2);
        }
    }
    reset_flags();
}

void check_fail_closed_flags() {
    auto expect_invalid = [](const char *dpp, const char *v1b, uint32_t wmma) {
        reset_flags();
        if (dpp) setenv("HALOMESH_VISION_DPP_V2", dpp, 1);
        if (v1b) setenv("HALOMESH_VISION_V1B_FUSED", v1b, 1);
        Fixture f;
        auto &e = f.e;
        e.vision_wmma = wmma;
        const unsigned uploads_before = uploads;
        const unsigned copies_before = copies;
        const unsigned launches_before = launches;
        int h = 0, w = 0;
        CHECK(vision_embed(e, e.pending_images.at(7).front(), 0, 1024, h, w) ==
              HM_ENGINE_E_INVALID);
        CHECK(vision_forward(e, 1, 1, 1, 1,
                             reinterpret_cast<const uint16_t *>(
                                 e.pending_images.at(7).front().bytes.data()),
                             e.img_embed) == HM_ENGINE_E_INVALID);
        CHECK(uploads == uploads_before && copies == copies_before &&
              launches == launches_before);
    };
    expect_invalid("1", nullptr, 1); // DPP v2 over 1-term WMMA is forbidden
    expect_invalid("2", nullptr, 0); // invalid flag value, never parsed as 1
    expect_invalid(nullptr, "yes", 0);
    expect_invalid(nullptr, "1 ", 0);
    reset_flags();
}

struct FullLocal {
    const uint8_t *ptr = nullptr;
    uint64_t bytes = 0;
    int axis = 0;
    uint32_t rows = 0, cols = 0;
    uint32_t zip3_0 = 0;
    uint32_t scales2_0 = 0;
};
struct FakeTensor {
    FullLocal local;
    const uint8_t *full_dev = nullptr;
};
struct FakeArena {
    uint8_t *host = nullptr;
    uint8_t *dev = nullptr;
    uint64_t bytes = 0;
    int releases = 0;
    void release() {
        ++releases;
        host = nullptr;
        dev = nullptr;
        bytes = 0;
    }
};
struct FakeModelWeights {
    struct Ref {
        const uint8_t *ptr = nullptr;
        uint64_t bytes = 0;
    };
    FakeArena vision_arena;
    struct Meta {
        uint64_t resident_bytes = 0;
    } meta;
    std::unordered_map<std::string, Ref> tensors;
    FakeTensor patch_w, patch_b, norm_w, aligner_w1, aligner_w1_b, aligner_w2, aligner_w2_b;
    FakeTensor image_start, image_end, image_newline;
    struct Block {
        FakeTensor wqkv_w, wqkv_b, wo_w, wo_b, mlp_w1, mlp_w2, norm1, norm2;
    };
    std::vector<Block> vision_blocks;
};

void check_shard_release_clears_all_local_fields() {
    using namespace hmrt;
    FakeModelWeights w;
    w.vision_arena.host = reinterpret_cast<uint8_t *>(0x10000000ull);
    w.vision_arena.dev = reinterpret_cast<uint8_t *>(0x20000000ull);
    w.vision_arena.bytes = 4ull << 20;
    w.meta.resident_bytes = 9ull << 20;
    auto fill = [](FakeTensor &t, uintptr_t p, uint64_t b) {
        t.local = {reinterpret_cast<const uint8_t *>(p), b, 2, 7, 11, 0x11223344u,
                   0x55667788u};
        t.full_dev = reinterpret_cast<const uint8_t *>(p + (1ull << 30));
    };
    fill(w.patch_w, 0x30000000ull, 0x1000);
    fill(w.patch_b, 0x30001000ull, 0x2000);
    fill(w.norm_w, 0x30003000ull, 0x3000);
    fill(w.aligner_w1, 0x30006000ull, 0x4000);
    fill(w.aligner_w1_b, 0x3000a000ull, 0x5000);
    fill(w.aligner_w2, 0x3000f000ull, 0x6000);
    fill(w.aligner_w2_b, 0x30015000ull, 0x7000);
    fill(w.image_start, 0x3001c000ull, 0x100);
    fill(w.image_end, 0x3001c100ull, 0x100);
    fill(w.image_newline, 0x3001c200ull, 0x100);
    w.vision_blocks.resize(1);
    fill(w.vision_blocks[0].wqkv_w, 0x3001d000ull, 0x8000);
    fill(w.vision_blocks[0].wqkv_b, 0x30025000ull, 0x9000);
    fill(w.vision_blocks[0].wo_w, 0x3002e000ull, 0xa000);
    fill(w.vision_blocks[0].wo_b, 0x30038000ull, 0xb000);
    fill(w.vision_blocks[0].mlp_w1, 0x30043000ull, 0xc000);
    fill(w.vision_blocks[0].mlp_w2, 0x3004f000ull, 0xd000);
    fill(w.vision_blocks[0].norm1, 0x3005c000ull, 0xe000);
    fill(w.vision_blocks[0].norm2, 0x3006a000ull, 0xf000);
    CHECK(release_vision_shard_arena(w) == (4ull << 20));
    CHECK(w.meta.resident_bytes == (5ull << 20));
    CHECK(w.vision_arena.releases == 1);
    auto zero_local = [](const FakeTensor &t) {
        return t.local.ptr == nullptr && t.local.bytes == 0 && t.local.axis == 0 &&
               t.local.rows == 0 && t.local.cols == 0 && t.local.zip3_0 == 0 &&
               t.local.scales2_0 == 0;
    };
    for (const FakeTensor *t : {&w.patch_w, &w.patch_b, &w.norm_w, &w.aligner_w1,
                                &w.aligner_w1_b, &w.aligner_w2, &w.aligner_w2_b,
                                &w.image_start, &w.image_end, &w.image_newline})
        CHECK(zero_local(*t));
    for (const FakeTensor *t : {&w.vision_blocks[0].wqkv_w, &w.vision_blocks[0].wqkv_b,
                                &w.vision_blocks[0].wo_w, &w.vision_blocks[0].wo_b,
                                &w.vision_blocks[0].mlp_w1, &w.vision_blocks[0].mlp_w2,
                                &w.vision_blocks[0].norm1, &w.vision_blocks[0].norm2})
        CHECK(zero_local(*t));
    CHECK(w.patch_w.full_dev != nullptr);
    CHECK(release_vision_shard_arena(w) == 0);
    CHECK(w.vision_arena.releases == 1 && w.meta.resident_bytes == (5ull << 20));
}

hm_step_batch_t stage_batch(unsigned seq_id, unsigned kind) {
    hm_step_batch_t b{};
    b.abi_version = HM_ENGINE_ABI_VERSION;
    b.world_size = HM_ENGINE_WORLD_SIZE;
    b.step_id = 1;
    b.n_slots = b.n_inline_tokens = 1;
    b.inline_tokens[0] = kind == 3 ? 0 : 23;
    b.slots[0].seq_id = seq_id;
    b.slots[0].kind = kind;
    b.slots[0].token_count = 1;
    return b;
}

void check_stage_yields_and_p01_purge() {
    reset_flags();
    setenv("HALOMESH_VISION_DPP_V2", "1", 1);
    setenv("HALOMESH_VISION_V1B_FUSED", "1", 1);
    Fixture f;
    auto &e = f.e;
    e.fabric_ready = e.fabric.connected = true;
    e.load_done = true;
    e.fabric.peer_link[0] = 1;
    e.fabric.rdma = reinterpret_cast<hm_rdma_engine_t *>(1);
    e.vision_cache.capacity = 1;
    e.vision_cache.data = f.cache.data();
    e.vision_serial = 0;
    uint64_t cursor = 0;
    uint32_t ready = 1;
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_OK);
    CHECK(cursor != 0 && !ready && e.vision_stage.next == 1);
    uint64_t after_first = cursor;
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_OK);
    CHECK(cursor != after_first && !ready && e.vision_stage.next == 2);
    CHECK(e.vision_cache.entries[0].used == 0);

    // A purge for another scope still invalidates the shared-scratch stage,
    // wipes device scratch/image rows, and leaves the other scope's image.
    CHECK(hm_engine_purge_scope(&e, 13) == HM_ENGINE_OK);
    CHECK(e.vision_stage.cursor == 0 && e.vision_stage.next == 0);
    CHECK(e.pending_images.contains(7));
    CHECK(std::all_of(f.scratch.begin(), f.scratch.end(), [](auto x) { return !x; }));
    CHECK(std::all_of(f.upload.begin(), f.upload.end(), [](auto x) { return !x; }));
    CHECK(std::all_of(f.rows.begin(), f.rows.end(), [](auto x) { return !x; }));
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_E_PROTOCOL);

    // A fresh zero cursor may restart; same-scope purge erases the image.
    cursor = 0;
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_OK);
    CHECK(!ready && e.vision_stage.next == 1);
    CHECK(hm_engine_purge_scope(&e, 12) == HM_ENGINE_OK);
    CHECK(e.vision_stage.cursor == 0 && !e.pending_images.contains(7));
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_E_PROTOCOL);

    // Restart with a new image and cancel through the public step entry point.
    hm_runtime_image_t im{png, sizeof(png), "image/png", 7, 0};
    CHECK(hm_engine_set_seq_images_scoped(&e, 7, 12, &im, 1) == HM_ENGINE_OK);
    cursor = 0;
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_OK);
    auto cancel = stage_batch(7, 3);
    CHECK(hm_engine_step_batch(&e, &cancel, nullptr, nullptr) == HM_ENGINE_OK);
    CHECK(e.vision_stage.cursor == 0 && !e.pending_images.contains(7));
    CHECK(hm_engine_vision_slice(&e, 7, &cursor, &ready) == HM_ENGINE_E_PROTOCOL);
    reset_flags();
}

} // namespace

extern "C" hm_transport_status_t __wrap_hm_rdma_engine_exchange_inline(
    hm_rdma_engine_t *, hm_rdma_inline_exchange_t *ex, uint64_t) {
    // Rank-zero command/ack exchanges: echo the local command into every peer
    // slot so vision_ack's agreement check can succeed without RDMA hardware.
    for (auto &peer : ex->peer)
        std::memcpy(peer, ex->local, ex->length <= 12 ? ex->length : 12);
    return HM_TRANSPORT_OK;
}

extern "C" hm_transport_status_t __wrap_hm_rdma_broadcast_bytes(
    hm_rdma_engine_t *, uint32_t, uint32_t, void *, size_t) {
    return HM_TRANSPORT_OK;
}

int main() {
    check_v1b_strict_classification();
    check_policy_keys();
    check_flag_matrix_and_cache_hits();
    check_fail_closed_flags();
    check_shard_release_clears_all_local_fields();
    check_stage_yields_and_p01_purge();
    std::printf("test_vision_pod13_integration: all checks passed\n");
    return 0;
}
