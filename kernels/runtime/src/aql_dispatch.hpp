#pragma once

#include "aql_queue.hpp"

namespace hmrt {
namespace ops { const void *aql_copy_stub(); }

// One cache per engine. Only statically linked HIP kernels can appear here,
// so their host stubs and HIP-owned executables outlive the queue.
struct AqlDispatch {
    struct Entry {
        const void *stub;
        size_t layout;
        AqlKernelInfo kernel;
    };
    std::vector<Entry> entries;
    void reserve();
};

// Only the recording thread redirects launches. A failed void HIP launch
// poisons the entire batch, even when its caller ignores the return code.
struct AqlRecording {
    AqlContext &context;
    AqlDispatch &dispatch;
    AqlBatch &batch;
    void *stream;
    hm_engine_status_t status = HM_ENGINE_OK;

    AqlRecording(AqlContext &, AqlDispatch &, AqlBatch &, void *);
    ~AqlRecording();
    AqlRecording(const AqlRecording &) = delete;
    AqlRecording &operator=(const AqlRecording &) = delete;
};

} // namespace hmrt
