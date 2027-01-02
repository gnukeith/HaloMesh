// Host stand-ins for the pieces of Engine/SeqState that the REAL
// TokenSink::emit body touches. Everything else in the emit path is the
// verbatim production text extracted by slice.sh. No HIP, no device.
#ifndef F12_STANDIN_HPP
#define F12_STANDIN_HPP

#include "spec_telemetry.hpp"
#include "halomesh_engine.h"

#include <cstdint>
#include <string>
#include <vector>

namespace hmrt {

struct StandinParams {
    uint32_t eos_token_id = 0;
};

struct StandinHistory {
    std::vector<uint32_t> tokens;
    void append(uint32_t token, bool keep) {
        if (keep) tokens.push_back(token);
    }
};

struct SeqState {
    StandinParams sp{};
    uint32_t seq_id = 0;
    uint32_t emitted = 0;
    bool finished = false;
    int slot = -1;
    uint64_t alloc_gen = 0;
    StandinHistory history{};
};

struct SlotMeta {
    uint32_t seq_id = 0;
    uint32_t kind = 0;
};

struct StepPlan {
    std::vector<SlotMeta> slots;
    uint64_t step_id = 0;
};

struct EngineCfg {
    unsigned rank = 0;
};

struct Engine {
    EngineCfg cfg{};
    StepPlan plan{};
    bool omit_text = false;
    uint32_t suffix_limit = 1;
    spec_telem::SpecTelemetry spec_telemetry{};
};

// Stand-in for the real detokenizer. Kept allocation-free so the hot-path
// allocation control measures the sink, not the tokenizer.
inline void tokenizer_text(Engine &, SeqState &, uint32_t token, std::string *out) {
    if (out) out->clear();
    (void)token;
}

#include F12_SINK_DECL_INC
#include F12_SINK_EMIT_INC

} // namespace hmrt

#endif
