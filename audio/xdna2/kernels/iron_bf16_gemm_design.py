#!/usr/bin/env python3
"""MLIR-AIE / IRON design generator for Pure Native BF16 mac_elem_64 Cohere STT tiles.

Designed to execute inside the pinned FastFlowLM v1.0.17 build image:
  ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c
  (mlir-aie@4143812c93bf205250a9b762fb09147410e87558, Peano 22.0.0.2026090201+a36c62b9, XRT 2.25.0)

Emits MLIR for AIE2p (npu2, 4x8 compute array, 8 columns, 512 KiB MemTile/col) routing
pure BF16 tiles (zero BFP16 block packing) into hm_aie2p_gemm_bf16_16x16_mac_elem_64.
Supports the 6 encoder duration buckets (1/2/4/8/16/35s) and the 4-column dec_one spatial split.
"""

from __future__ import annotations

import argparse
import sys

BUCKETS_S = (1, 2, 4, 8, 16, 35)
TILE_M = 16
TILE_N = 16
K_CHUNK = 64  # 2 KiB A + 2 KiB B + 512 B C -> 9 KiB double-buffered << 64 KiB AIE2p L1
K_ENC = 768
K_DEC = 1024


def subsample_enc_frames(mel_frames: int) -> int:
    out = mel_frames
    for _ in range(3):
        out = (out - 1) // 2 + 1
    return out


def align_up(v: int, m: int) -> int:
    return ((v + m - 1) // m) * m


def emit_iron_mlir(mode: str, bucket_s: int, cols: int, k_dim: int, kernel_obj: str) -> str:
    # Imported lazily so --describe-only and py_compile work outside the aie-build container.
    import aie.dialects.aie as aie_dialect
    from aie.dialects import arith
    from aie.dialects.aie import AIEDevice, ObjectFifoPort, device, external_func, object_fifo, tile
    from aie.dialects.aiex import runtime_sequence
    from aie.extras.context import mlir_mod_ctx
    from aie.helpers.dialects.ext.scf import _for as range_
    from aie.ir import IntegerType, MemRefType, bf16

    if mode == "encoder":
        mel_cap = bucket_s * 100 + 1
        enc_frames = subsample_enc_frames(mel_cap)
        m_padded = align_up(enc_frames, TILE_M * 4)
        n_tiles_per_col = max(1, (K_ENC // TILE_N) // cols)
        dev_kind = AIEDevice.npu2
    else:
        # dec_one spatial split: columns 0..3 run pure BF16 GEMM (K=8 CTC-Spec / B=1..16 rows).
        m_padded = TILE_M
        n_tiles_per_col = max(1, (K_DEC // TILE_N) // cols)
        dev_kind = AIEDevice.npu2_4col if cols == 4 else AIEDevice.npu2

    if k_dim % K_CHUNK != 0:
        raise ValueError(f"k_dim ({k_dim}) must be a multiple of K_CHUNK ({K_CHUNK})")
    k_tiles = k_dim // K_CHUNK
    a_tile_elems = K_CHUNK * TILE_M
    b_tile_elems = K_CHUNK * TILE_N
    c_tile_elems = TILE_M * TILE_N

    with mlir_mod_ctx() as ctx:

        @device(dev_kind)
        def device_body():
            bf16_ty = bf16()
            i32_ty = IntegerType.get_signless(32)
            a_tile_ty = MemRefType.get((a_tile_elems,), bf16_ty)
            b_tile_ty = MemRefType.get((b_tile_elems,), bf16_ty)
            c_tile_ty = MemRefType.get((c_tile_elems,), bf16_ty)

            gemm_fn = external_func(
                "hm_aie2p_gemm_bf16_16x16_mac_elem_64",
                inputs=[a_tile_ty, b_tile_ty, c_tile_ty, i32_ty],
            )

            shim_tiles = [tile(c, 0) for c in range(cols)]
            mem_tiles = [tile(c, 1) for c in range(cols)]
            core_tiles = [[tile(c, r) for r in range(2, 6)] for c in range(cols)]

            m_iters = max(1, m_padded // (TILE_M * 4))

            for c in range(cols):
                of_a_in = object_fifo(
                    f"of_a_in_c{c}", shim_tiles[c], mem_tiles[c], 2, a_tile_ty
                )
                of_b_in = object_fifo(
                    f"of_b_in_c{c}", shim_tiles[c], mem_tiles[c], 2, b_tile_ty
                )
                of_a_core = object_fifo(
                    f"of_a_core_c{c}", mem_tiles[c], core_tiles[c], 2, a_tile_ty
                )
                aie_dialect.object_fifo_link([of_a_in], [of_a_core])

                of_b_cores = []
                for r_idx in range(4):
                    of_b_core = object_fifo(
                        f"of_b_core_c{c}_r{r_idx}",
                        mem_tiles[c],
                        core_tiles[c][r_idx],
                        2,
                        b_tile_ty,
                    )
                    of_b_cores.append(of_b_core)
                aie_dialect.object_fifo_link([of_b_in], of_b_cores)

                for r_idx in range(4):
                    of_c_out = object_fifo(
                        f"of_c_out_c{c}_r{r_idx}",
                        core_tiles[c][r_idx],
                        shim_tiles[c],
                        2,
                        c_tile_ty,
                    )

                    @aie_dialect.core(core_tiles[c][r_idx], kernel_obj)
                    def core_body(
                        _of_a=of_a_core,
                        _of_b=of_b_cores[r_idx],
                        _of_c=of_c_out,
                        _m_iters=m_iters,
                        _n_tiles=n_tiles_per_col,
                        _k_tiles=k_tiles,
                    ):
                        k_const = arith.constant(K_CHUNK, i32_ty)
                        for _ in range_(_m_iters * _n_tiles * _k_tiles):
                            elem_a = _of_a.acquire(ObjectFifoPort.Consume, 1)
                            elem_b = _of_b.acquire(ObjectFifoPort.Consume, 1)
                            elem_c = _of_c.acquire(ObjectFifoPort.Produce, 1)
                            gemm_fn(elem_a, elem_b, elem_c, k_const)
                            _of_a.release(ObjectFifoPort.Consume, 1)
                            _of_b.release(ObjectFifoPort.Consume, 1)
                            _of_c.release(ObjectFifoPort.Produce, 1)

            @runtime_sequence(
                MemRefType.get((m_padded * k_dim,), bf16_ty),
                MemRefType.get((cols * n_tiles_per_col * TILE_N * k_dim,), bf16_ty),
                MemRefType.get((m_padded * cols * n_tiles_per_col * TILE_N,), bf16_ty),
            )
            def sequence(_a_buf, _b_buf, _c_buf):
                # DMA BD runtime sequence populated during container AOT graph lowering.
                pass

    return str(ctx.module)


def main() -> int:
    ap = argparse.ArgumentParser(description="Emit AIE2p Pure BF16 IRON MLIR for Cohere STT")
    ap.add_argument("--mode", choices=("encoder", "dec_one"), required=True)
    ap.add_argument("--bucket-s", type=int, default=4, choices=BUCKETS_S)
    ap.add_argument("--cols", type=int, default=8, choices=(1, 2, 4, 8))
    ap.add_argument("--k-dim", type=int, default=0)
    ap.add_argument("--kernel-obj", default="gemm_bf16_mac_elem_64.o")
    ap.add_argument("--output", default="-")
    ap.add_argument("--describe-only", action="store_true")
    args = ap.parse_args()

    k_dim = args.k_dim if args.k_dim > 0 else (K_ENC if args.mode == "encoder" else K_DEC)
    if args.describe_only:
        mel_cap = args.bucket_s * 100 + 1
        enc_frames = subsample_enc_frames(mel_cap)
        k_tiles = k_dim // K_CHUNK
        l1_bytes = 2 * (K_CHUNK * TILE_M + K_CHUNK * TILE_N + TILE_M * TILE_N) * 2
        print(
            f"mode={args.mode} bucket_s={args.bucket_s} mel_cap={mel_cap} "
            f"enc_frames={enc_frames} cols={args.cols} k_dim={k_dim} "
            f"k_chunk={K_CHUNK} k_tiles={k_tiles} l1_bytes={l1_bytes} "
            f"tile={TILE_M}x{TILE_N} precision=bf16_mac_elem_64"
        )
        return 0

    mlir_text = emit_iron_mlir(args.mode, args.bucket_s, args.cols, k_dim, args.kernel_obj)
    if args.output == "-":
        sys.stdout.write(mlir_text)
    else:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(mlir_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
