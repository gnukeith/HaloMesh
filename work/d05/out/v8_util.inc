// ---- hip/common.hpp:26-40  aligned overlaps valid_output valid
inline bool aligned(const void *p, unsigned n = 16) {
    return p && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
}
inline bool overlaps(const void *a, size_t an, const void *b, size_t bn) {
    if (!a || !b || !an || !bn) return false;
    uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y ? y - x < an : x - y < bn;
}
inline bool valid_output(void *y, hm_dtype_t type) {
    return (type == HM_BF16 && aligned(y, 2)) || (type == HM_FP32 && aligned(y, 4));
}
inline bool valid(hm_context c) {
    return aligned(c.device_error, 4);
}

