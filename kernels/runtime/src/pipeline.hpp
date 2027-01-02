#pragma once

#include "halomesh_runtime.h"
#include "halomesh_transport.h"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <semaphore>
#include <thread>

namespace hmrt {

enum class ShardSplit { Rows, Block32, Kv };

struct RawGather {
    size_t offsets[HM_RDMA_WORLD_SIZE]{}, bytes[HM_RDMA_WORLD_SIZE]{};
    uint8_t *buffer = nullptr;
    bool layout(ShardSplit split, unsigned rank, unsigned rows, unsigned local_cols,
                unsigned col_off, unsigned total_cols, unsigned elem_bytes);
};

// The step thread owns A and lends its stack frame to B until both return.
// A reference_wrapper keeps the handoff allocation-free. The two semaphores
// also publish the HIP initialization result before the first step.
class ComputeLane {
    std::thread thread;
    std::binary_semaphore wake{0}, complete{0};
    std::function<hm_engine_status_t(unsigned)> task;
    hm_engine_status_t result = HM_ENGINE_OK;
public:
    template<class Init> hm_engine_status_t start(Init init) {
        static_assert(noexcept(init()));
        if (thread.joinable()) return HM_ENGINE_E_PROTOCOL;
        thread = std::thread([this,init] {
            result = init();
            for (;;) {
                complete.release();
                wake.acquire();
                if (!task) return;
                result = task(1);
            }
        });
        complete.acquire();
        if (result != HM_ENGINE_OK) stop();
        return result;
    }
    template<class F> hm_engine_status_t run(F &launch) {
        static_assert(noexcept(launch(0)));
        if (!thread.joinable()) return HM_ENGINE_E_PROTOCOL;
        task = std::ref(launch);
        wake.release();
        auto status = launch(0);
        complete.acquire();
        task = {};
        return status == HM_ENGINE_OK ? result : status;
    }
    void stop() {
        if (!thread.joinable()) return;
        wake.release();
        thread.join();
    }
    ~ComputeLane() { stop(); }
};

// A phase has a deterministic pair of operation lists, possibly of unequal
// lengths. Run A[i], B[i] until one list ends, then drain the remaining list.
// Neither the transport thread nor the GPU needs this mutex to make progress.
class PipeTurns {
    std::mutex mu;
    std::condition_variable cv;
    unsigned turn = 0, phase = 0, finished = 0;
    hm_engine_status_t error = HM_ENGINE_OK;
public:
    template<class F> hm_engine_status_t submit(unsigned lane, F enqueue) {
        std::unique_lock lock(mu);
        cv.wait(lock,[&] { return error != HM_ENGINE_OK || turn == lane || finished; });
        if (error != HM_ENGINE_OK) return error;
        error = enqueue();
        turn = lane ^ 1;
        cv.notify_all();
        return error;
    }
    hm_engine_status_t boundary(unsigned lane) {
        std::unique_lock lock(mu);
        if (error != HM_ENGINE_OK) return error;
        const auto current = phase;
        finished |= 1u << lane;
        if (finished == 3) {
            ++phase;
            finished = turn = 0;
        }
        cv.notify_all();
        cv.wait(lock,[&] { return phase != current || error != HM_ENGINE_OK; });
        return error;
    }
    hm_engine_status_t cancel(hm_engine_status_t status) {
        std::lock_guard lock(mu);
        if (error == HM_ENGINE_OK) error = status;
        cv.notify_all();
        return error;
    }
};

#if defined(__HIP__)
__attribute__((host, device))
#endif
inline bool valid_signal(uint64_t value, uint64_t expected) {
    return expected && expected != HM_RDMA_SIGNAL_ERROR && value == expected;
}

struct PipeSignals {
    alignas(64) uint64_t produced;
    alignas(64) uint64_t done;
    alignas(64) uint64_t consumed;
};
struct PipeJob {
    PipeSignals *signals = nullptr;
    uint64_t ticket = 0;
    size_t input = 0;
    RawGather gather{};
};
struct PipeQueueJob {
    PipeJob job{};
    uint64_t seq = 0;
    uint32_t slot = 0;
    uint32_t payload = 0;
    uint32_t mode = 0;
    size_t output = 0;
    void *tx = nullptr;
    void *result = nullptr;
};
struct PipeState {
    PipeTurns turns;
    // Acquiring a smaller slot may clear the previous output. Track the
    // actual transport ring distance, including raw gathers in its sequence.
    struct Read { const uint64_t *consumed; uint64_t ticket; };
    Read reads[HM_RDMA_MAX_SLOTS]{};
    Read last_gather[2]{};
    unsigned cursor = 0;
    uint64_t next_seq = 0;
    bool seq_valid = false;
};

} // namespace hmrt
