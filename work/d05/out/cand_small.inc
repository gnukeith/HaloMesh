// ---- hip/linear.hip:396-410  small_gemm conversion, stock and operand branches
            float sx;
            if constexpr (sizeof...(Operand)) {
                // Every lane owns its own row of the band, so the scale index
                // carries the lane. A masked row keeps the scale a zero strip
                // produces instead of reading outside the plane.
                const unsigned lane_row = row + b * 16 + lane;
                sx = operand_scale_value(lane_row < m ? xs[size_t(lane_row) * groups * blocks + z]
                                                      : operand_floor_byte());
            } else {
                float high = peak<16>(a, err);
                sx = activation_scale(fmaxf(high, exchange<16>(high)));
                float inv = inverse_activation_scale(sx);
#pragma unroll
                for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);
            }
