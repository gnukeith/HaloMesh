// ---- hip/linear.hip:547-559  gemm stock conversion
                    float high = peak<8>(v, err);
                    if constexpr (EightBit && !packed && Cols == 128) {
                        // Keep the wide FP8 tile's original LDS shuffle schedule.
                        for (int mask = 2; mask; mask >>= 1)
                            high = fmaxf(high, __shfl_xor(high, mask, 4));
                    } else
                        high = maximum<4>(high);
                    float sx = activation_scale(high);
                    float inv = inverse_activation_scale(sx);
                    if (!q) a[b].scale[r] = sx;
#pragma unroll
                    for (unsigned j = 0; j < 8; ++j) v[j] = round_e4m3(expand(v[j]) * inv);
                    a[b].data.put_strip(r, q, v);
