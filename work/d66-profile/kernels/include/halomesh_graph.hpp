#pragma once
#include <hip/hip_runtime.h>

namespace hm {
// Only the grid leader polls. Publish the producer's writes before calling,
// then distribute the result to all readers with a cooperative grid barrier.
// Words must be fine-grained coherent, with a host release store on completion.
__device__ inline bool await_completion(const unsigned *done, const unsigned *fatal, unsigned seq,
                                        unsigned polls) {
    for (unsigned i = 0; i < polls; i++) {
        if (__hip_atomic_load(fatal, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) return false;
        if (__hip_atomic_load(done, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == seq) {
            __threadfence_system();
            return true;
        }
    }
    return false;
}
__device__ inline void publish(unsigned *doorbell, unsigned seq) {
    __hip_atomic_store(doorbell, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// One instance per stable parameter slot. The recorded kernels must mask padding
// using the live row count. Finish all replays before destroying the cache.
class StepGraphs {
    static constexpr unsigned sizes[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 64};
    hipGraphExec_t exec[10]{};

  public:
    StepGraphs() = default;
    StepGraphs(const StepGraphs &) = delete;
    StepGraphs &operator=(const StepGraphs &) = delete;
    ~StepGraphs() {
        for (auto e : exec)
            if (e) (void)hipGraphExecDestroy(e);
    }

    // Record on a non-default stream. Record cooperative launches directly,
    // since setting the cooperative node attribute is ineffective on ROCm 7.2.1.
    template <class Record> hipError_t capture(hipStream_t stream, Record record) {
        if (!stream) return hipErrorInvalidValue;
        for (unsigned i = 0; i < 10; i++) {
            if (exec[i]) return hipErrorInvalidValue;
            auto status = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
            if (status != hipSuccess) return status;
            hipGraph_t graph = nullptr;
            status = record(stream, sizes[i]);
            auto end = hipStreamEndCapture(stream, &graph);
            if (status == hipSuccess) status = end;
            if (status == hipSuccess)
                status = hipGraphInstantiate(&exec[i], graph, nullptr, nullptr, 0);
            if (graph) {
                auto destroy = hipGraphDestroy(graph);
                if (status == hipSuccess) status = destroy;
            }
            if (status != hipSuccess) return status;
        }
        return hipSuccess;
    }
    hipError_t replay(unsigned rows, hipStream_t stream) const {
        if (rows)
            for (unsigned i = 0; i < 10; i++)
                if (rows <= sizes[i] && exec[i]) return hipGraphLaunch(exec[i], stream);
        return hipErrorInvalidValue;
    }
};
} // namespace hm
