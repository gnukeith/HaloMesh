/* Pure Native BF16 AIE2p (XDNA 2) GEMM microkernel using mac_elem_64 -> FP32.
 *
 * Architecture contract (verified against Xilinx/llvm-aie aie2p_vmult.h:38688 and
 * Xilinx/aie_api emulated_mmul_intrinsics.hpp):
 *  - Targets AIE2p (__AIE_ARCH__ == 21) exclusively; fails compile on any other AIE arch.
 *  - Uses native 64-lane vector BF16 multiply-accumulate into FP32 (mac_elem_64),
 *    preserving 100% of BF16 operands with zero BFP16 block-exponent rounding.
 *  - Explicitly avoids aie::mmul<4,8,8,bfloat16>, which emulates via 8x mac_elem_32
 *    plus broadcast/shuffle chains (halving vector throughput).
 *  - Caps live FP32 accumulator registers to 4 x v64accfloat (4 of 5 eDM registers)
 *    to compute a 16x16 BF16 output tile (4 quadrants of 8x8 = 256 FP32 outputs)
 *    without register spilling while amortizing scalar broadcasts over 4 accumulators.
 *
 * Build ONLY on the dev PC with pinned Peano (22.0.0.2026090201+a36c62b9) and
 * ngdxzy/mlir-aie@4143812c93bf205250a9b762fb09147410e87558. Never compiled on compute nodes.
 */
#include <cstdint>

namespace hm::audio::xdna2::kernel {

inline constexpr uint32_t kPureBf16TileM = 16;
inline constexpr uint32_t kPureBf16TileN = 16;
inline constexpr uint32_t kPureBf16Lanes = 64; // mac_elem_64 = 64 BF16 MACs/cycle/tile
inline constexpr uint32_t kPureBf16AccRegs = 4; // 4 x v64accfloat (fits in 5 eDM regs)

} // namespace hm::audio::xdna2::kernel

#if defined(__AIE_ARCH__)

#if (__AIE_ARCH__ != 21)
#error "gemm_bf16_mac_elem_64.cc targets AIE2p (__AIE_ARCH__ == 21) only"
#endif

#include <aie_api/aie.hpp>

namespace {

// Broadcast 8 BF16 values from A[row0..row0+7, k] into a 64-lane outer-product layout:
// lane (r * 8 + c) gets A[row0 + r, k], repeated across c in 0..7.
inline v64bfloat16 pack_a_outer8x8(const bfloat16 *__restrict a_col_8) {
    v64bfloat16 out;
    chess_unroll_loop(8) for (int r = 0; r < 8; ++r) {
        const bfloat16 v = a_col_8[r];
        chess_unroll_loop(8) for (int c = 0; c < 8; ++c) {
            out = insert(out, r * 8 + c, v);
        }
    }
    return out;
}

// Replicate 8 BF16 values from B[k, col0..col0+7] into a 64-lane outer-product layout:
// lane (r * 8 + c) gets B[k, col0 + c], repeated across r in 0..7.
inline v64bfloat16 pack_b_outer8x8(const bfloat16 *__restrict b_row_8) {
    v64bfloat16 out;
    chess_unroll_loop(8) for (int r = 0; r < 8; ++r) {
        chess_unroll_loop(8) for (int c = 0; c < 8; ++c) {
            out = insert(out, r * 8 + c, b_row_8[c]);
        }
    }
    return out;
}

} // namespace

// Computes C_tile[16, 16] = A_tile[16, K] * B_tile[K, 16] in pure native BF16 operands
// with FP32 accumulation (4 x v64accfloat -> round-to-nearest-even BF16 store).
// Layout:
//   A_col_major: [K, 16] BF16 (contiguous 16-row A slices per K step)
//   B_row_major: [K, 16] BF16 (contiguous 16-col B slices per K step)
//   C_quads:     4 contiguous 8x8 BF16 quadrants: (0,0), (0,8), (8,0), (8,8)
extern "C" void hm_aie2p_gemm_bf16_16x16_mac_elem_64(const bfloat16 *__restrict a_k16,
                                                     const bfloat16 *__restrict b_k16,
                                                     bfloat16 *__restrict c_quads,
                                                     int32_t k_dim) {
    v64accfloat acc00 = broadcast_zero_to_v64accfloat();
    v64accfloat acc01 = broadcast_zero_to_v64accfloat();
    v64accfloat acc10 = broadcast_zero_to_v64accfloat();
    v64accfloat acc11 = broadcast_zero_to_v64accfloat();

    for (int32_t k = 0; k < k_dim; ++k) chess_prepare_for_pipelining chess_loop_range(64, 3072) {
        const bfloat16 *ak = a_k16 + k * 16;
        const bfloat16 *bk = b_k16 + k * 16;

        const v64bfloat16 va0 = pack_a_outer8x8(ak + 0);
        const v64bfloat16 va1 = pack_a_outer8x8(ak + 8);
        const v64bfloat16 vb0 = pack_b_outer8x8(bk + 0);
        const v64bfloat16 vb1 = pack_b_outer8x8(bk + 8);

        acc00 = mac_elem_64(va0, vb0, acc00);
        acc01 = mac_elem_64(va0, vb1, acc01);
        acc10 = mac_elem_64(va1, vb0, acc10);
        acc11 = mac_elem_64(va1, vb1, acc11);
    }

    *reinterpret_cast<v64bfloat16 *>(c_quads + 0) = to_v64bfloat16(acc00);
    *reinterpret_cast<v64bfloat16 *>(c_quads + 64) = to_v64bfloat16(acc01);
    *reinterpret_cast<v64bfloat16 *>(c_quads + 128) = to_v64bfloat16(acc10);
    *reinterpret_cast<v64bfloat16 *>(c_quads + 192) = to_v64bfloat16(acc11);
}

#endif /* defined(__AIE_ARCH__) */
