// ---- hip/linear.hip:70-78  peak
template <int Count, class Vector> __device__ inline float peak(Vector v, uint32_t *err) {
    unsigned high = 0;
#pragma unroll
    for (int i = 0; i < Count; i++)
        high = max(high, unsigned(v[i]) & 0x7fff);
    if (high >= 0x7f80) reject(err);
    return fmaxf(1.e-4f, expand(high));
}

