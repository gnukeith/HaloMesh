// ---- runtime/src/runtime_ops.hip :: void set_ctx(
void set_ctx(void *stream, uint32_t *device_error) {
    g_stream = static_cast<hipStream_t>(stream);
    g_err = device_error;
}

// ---- runtime/src/runtime_ops.hip :: void *current_stream(
void *current_stream() { return g_stream; }
