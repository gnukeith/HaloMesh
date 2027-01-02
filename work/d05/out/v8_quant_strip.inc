// ---- hip/linear.hip:179-197  quant_strip
template <bool Shuffle = false>
__device__ void quant_strip(Group &g, unsigned strip, Eight v, unsigned *err) {
    float high = peak<8>(v, err);
    if constexpr (Shuffle) {
        for (int mask = 2; mask; mask >>= 1)
            high = fmaxf(high, __shfl_xor(high, mask, 4));
    } else
        high = maximum<4>(high);
    float s = activation_scale(high);
    float inv = inverse_activation_scale(s);
    if (!strip) g.scale = s;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        float lo = expand(round_e4m3(expand(v[2 * j]) * inv));
        float hi = expand(round_e4m3(expand(v[2 * j + 1]) * inv));
        g.pairs[strip * 4 + j] = Pair{_Float16(lo), _Float16(hi)};
    }
}

