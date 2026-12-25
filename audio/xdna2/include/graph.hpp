#pragma once

#include "graph_ring.hpp"
#include "graph_rows.hpp"
#include "session.hpp"

namespace hm::audio::xdna2 {

// Borrowed, verified LE tables. Sigmoid entries are FP32 bit patterns in pairs
// of 16-bit words. No table is synthesized or rounded by the host.
struct GraphTables {
    std::span<const uint16_t> rope96, rope128, silu, sigmoid;
};

// The caller retains the executor, bank, ring, transport and immutable tables
// for the chunk lifetime. No automatic installation into the public plugin.
std::unique_ptr<NpuChunk> make_graph_chunk(XrtAotExecutor &, const GemmBank &, ResidentBos,
                                           GraphRing &, RowTransport &, GraphTables, std::string &);

} // namespace hm::audio::xdna2
