#pragma once
#include <cstddef>
#include <cstdint>

namespace probe {
inline constexpr size_t kWords = 128u << 20;
extern uintptr_t index_base;
extern uintptr_t group_base;
extern size_t index_words;

extern uint64_t linear_attempts;
extern uint64_t linear_calls;
extern int linear_mode;          // 0 ok, 1 fail all
extern int64_t fail_attempt;     // -1 disabled; 0-based attempt number to fail
extern uint32_t last_linear_rows;
extern uint32_t last_linear_width;

extern uint64_t gather_calls;
extern uint64_t gather_bad;
extern uint64_t gather_last_offset;
extern uint64_t gather_last_count;

extern uint64_t argmax_calls;
extern uint64_t argmax_null;
extern uint64_t argmax_oob;
extern uint64_t argmax_rows_sum;

extern uint64_t sample_calls;
extern uint64_t sample_null;
extern uint64_t sample_oob;

extern uint64_t batch_calls;
extern uint64_t batch_null;
extern uint64_t batch_oob;
extern uint64_t batch_last_offset;
extern uint64_t batch_last_rows;
extern uint64_t batch_rows_sum;

extern uint64_t gemv_calls;
extern uint64_t readback_calls;
extern uint32_t tag_seed;
extern bool inject_early_ok;

void reset(void);
} // namespace probe
