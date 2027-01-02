// ---- hip/linear.hip:375-379  small_gemm stock conversion
            float high = peak<16>(a, err);
            float sx = activation_scale(fmaxf(high, exchange<16>(high)));
            float inv = inverse_activation_scale(sx);
#pragma unroll
            for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);
