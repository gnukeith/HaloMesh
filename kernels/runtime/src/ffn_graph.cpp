#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <limits>

namespace hmrt {

static void destroy_entry_graph(DecodeGraph &g, void *stream) {
    // Synchronize the owning stream before destroying an instantiated graph
    // exec on cold-path LRU eviction or failed capture cleanup so in-flight
    // replays cannot reference freed graph state.
    if (g.exec && stream) (void)hipStreamSynchronize(static_cast<hipStream_t>(stream));
    g.reset();
}

FfnGraphCache::~FfnGraphCache() { reset(); }

void FfnGraphCache::reset(void *stream) {
    if (stream) {
        for (const auto &e : entries) {
            if (e.graph.exec) {
                (void)hipStreamSynchronize(static_cast<hipStream_t>(stream));
                break;
            }
        }
    }
    for (auto &e : entries) e.graph.reset();
    entries.clear();
    index.clear();
    clock = hits = misses = evictions = 0;
    warmed_rows_mask = 0;
}

FfnGraphCache::Entry *FfnGraphCache::find(const FfnGraphKey &key) {
    auto it = index.find(key);
    if (it == index.end()) return nullptr;
    auto &entry = entries[it->second];
    if (!entry.populated) return nullptr;
    entry.last_used = ++clock;
    ++hits;
    return &entry;
}

FfnGraphCache::Entry &FfnGraphCache::allocate_slot(const FfnGraphKey &key, void *stream) {
    ++misses;
    auto it = index.find(key);
    if (it != index.end()) {
        auto &entry = entries[it->second];
        destroy_entry_graph(entry.graph, stream);
        entry.populated = false;
        entry.last_used = ++clock;
        return entry;
    }
    const size_t cap = std::max<size_t>(1u, max_entries);
    if (entries.size() < cap) {
        const size_t pos = entries.size();
        entries.push_back(Entry{key, {}, ++clock, false});
        index.emplace(key, pos);
        return entries[pos];
    }
    size_t victim = 0;
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].last_used < oldest) {
            oldest = entries[i].last_used;
            victim = i;
        }
    }
    index.erase(entries[victim].key);
    destroy_entry_graph(entries[victim].graph, stream);
    entries[victim] = Entry{key, {}, ++clock, false};
    index.emplace(key, victim);
    ++evictions;
    return entries[victim];
}

void FfnGraphCache::erase(const FfnGraphKey &key, void *stream) {
    auto it = index.find(key);
    if (it == index.end()) return;
    destroy_entry_graph(entries[it->second].graph, stream);
    entries[it->second].populated = false;
    index.erase(it);
}

bool can_use_ffn_graph(const Engine &e, const ModelWeights::LayerW &L, uint32_t base,
                       uint32_t rows, uint32_t batch_count, uint32_t slice_original,
                       bool has_pipe) {
    return e.hip_graphs && e.ffn_graph && !has_pipe && !e.plan.n_image_rows &&
           base == 0u && rows >= 1u && rows <= kFfnGraphMaxRows &&
           rows == batch_count && slice_original == rows &&
           L.hc_ffn_fn.replicated && L.gate_w.replicated &&
           L.experts_count == uint32_t(kExperts) && L.moe_topk == uint32_t(kTopK);
}

FfnGraphKey make_ffn_graph_key(const Engine &e, uint16_t layer, uint32_t rows, uint32_t slot,
                               bool cur_alt, bool normalized, const void *tx) {
    FfnGraphKey k{};
    k.layer = layer;
    k.rows = uint8_t(rows);
    k.slot = uint8_t(slot);
    k.cur_alt = cur_alt ? 1u : 0u;
    k.normalized = normalized ? 1u : 0u;
    k.flags = uint8_t((e.tier1_fusions ? 1u : 0u) |
                      (e.hc_m1_8blk ? 2u : 0u) |
                      (e.rho_telemetry ? 4u : 0u) |
                      (e.gate_m1_fuse ? 8u : 0u));
    k.tx = reinterpret_cast<uintptr_t>(tx);
    return k;
}

} // namespace hmrt
