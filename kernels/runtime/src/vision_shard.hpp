#ifndef HM_RUNTIME_VISION_SHARD_HPP
#define HM_RUNTIME_VISION_SHARD_HPP

#include <cstdint>

namespace hmrt {

constexpr uint64_t kArenaAlignBytes = 2ull << 20;

inline uint64_t arena_align_2m(uint64_t bytes) {
    return (bytes + kArenaAlignBytes - 1) & ~(kArenaAlignBytes - 1);
}

/* Text and MTP weights stay resident in the main arena. The flat vision
 * shard is only a gather source, so it gets its own temporary arena. */
struct LoadArenaLayout {
    uint64_t base[2];             /* text, mtp offsets in the main arena */
    uint64_t main_arena_bytes;
    uint64_t vision_arena_bytes;
    uint64_t resident_total_bytes; /* equals the old monolithic allocation */
};

inline LoadArenaLayout load_arena_layout(const uint64_t section_sizes[4]) {
    LoadArenaLayout layout{};
    uint64_t total = 0;
    for (int k = 0; k < 2; ++k) {
        layout.base[k] = total;
        total = arena_align_2m(total + section_sizes[k]);
    }
    layout.main_arena_bytes = total;
    layout.vision_arena_bytes = arena_align_2m(section_sizes[2]);
    layout.resident_total_bytes = total + layout.vision_arena_bytes;
    return layout;
}

inline uint64_t resident_bytes_after_release(uint64_t resident, uint64_t released) {
    return resident > released ? resident - released : 0;
}

/* Releases the loader-only flat vision shard after vision_gather_weights has
 * copied every tensor into full_dev / patch_w_padded / image_*_full. */
template <class ModelWeightsT>
inline uint64_t release_vision_shard_arena(ModelWeightsT &w) {
    if (!w.vision_arena.bytes) return 0;
    const uint64_t released = w.vision_arena.bytes;
    const uintptr_t base = reinterpret_cast<uintptr_t>(w.vision_arena.dev);
    w.vision_arena.release();
    w.meta.resident_bytes = resident_bytes_after_release(w.meta.resident_bytes, released);
    if constexpr (requires { w.tensors; }) {
        if (base && released) {
            for (auto &kv : w.tensors) {
                uintptr_t p = reinterpret_cast<uintptr_t>(kv.second.ptr);
                if (p >= base && p < base + released) kv.second = {};
            }
        }
    }
    auto clear = [](auto &v) {
        v.local.ptr = nullptr;
        v.local.bytes = 0;
    };
    clear(w.patch_w); clear(w.patch_b); clear(w.norm_w);
    clear(w.aligner_w1); clear(w.aligner_w1_b); clear(w.aligner_w2); clear(w.aligner_w2_b);
    clear(w.image_start); clear(w.image_end); clear(w.image_newline);
    for (auto &b : w.vision_blocks) {
        clear(b.wqkv_w); clear(b.wqkv_b); clear(b.wo_w); clear(b.wo_b);
        clear(b.mlp_w1); clear(b.mlp_w2); clear(b.norm1); clear(b.norm2);
    }
    return released;
}

} // namespace hmrt

#endif
