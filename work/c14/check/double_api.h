// Bookkeeping shared by the offline HIP double and the CPU model of the kernel
// entry points. Never shipped.
#pragma once
#include <cstddef>
#include <cstdint>

namespace hm_double {

// Device memory is never dereferenced. Both calls resolve [device, device+bytes)
// inside a live allocation and return the matching host shadow; launch_write
// marks the range as written by a launch that has not been synchronized yet.
uint8_t *launch_write(const void *device, size_t bytes, const char *what);
const uint8_t *launch_read(const void *device, size_t bytes, const char *what);

// One launched kernel. A launch after a synchronize whose device_error has not
// been read yet is an incomplete error status and is rejected.
void note_launch();
// Records which allocation carries device_error for the current batch.
void note_error_pointer(const void *device);
// Mutation controls, HM_DOUBLE_MUTATE=<comma separated names>.
bool mutate(const char *name);

} // namespace hm_double
