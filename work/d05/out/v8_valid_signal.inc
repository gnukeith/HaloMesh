// ---- runtime/src/pipeline.hpp:107-110  valid_signal
inline bool valid_signal(uint64_t value, uint64_t expected) {
    return expected && expected != HM_RDMA_SIGNAL_ERROR && value == expected;
}

