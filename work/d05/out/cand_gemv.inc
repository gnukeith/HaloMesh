// ---- hip/linear.hip:234-243  gemv conversion, stock and operand branches
            if constexpr (sizeof...(Operand)) {
                // The producer already rounded these operands and stored the
                // group scale. The GEMV group holds FP16 pairs, so widen.
                if (!(j % 4)) a[j / 4].scale = operand_scale_value(xs[start + j / 4]);
#pragma unroll
                for (unsigned k = 0; k < 4; ++k)
                    a[j / 4].pairs[(j % 4) * 4 + k] =
                        Pair{_Float16(expand(v[2 * k])), _Float16(expand(v[2 * k + 1]))};
            } else
                quant_strip(a[j / 4], j % 4, v, err);
