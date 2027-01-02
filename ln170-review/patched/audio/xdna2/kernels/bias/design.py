"""One encoder stream per column. B tiles carry 64 extra bias lanes."""
from pathlib import Path
import struct

from aie.compiler.aiecc import main as cc
from aie.dialects.aie import (
    AIEDevice, device, external_func, npu_write_rtp, object_fifo, object_fifo_link, tile,
)
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.dialects.aie import translate_npu_to_binary
from aie.extras.context import mlir_mod_ctx
from aie.ir import F32Type, InsertionPoint, IntegerType, MemRefType

from iron_bf16_gemm_design import bf, input_stream, worker

ROWS = (16, 32, 64, 112, 208, 448)
PROJECTIONS = ((768, 2304), (2304, 768), (768, 1536), (768, 768),
               (768, 15104), (4096, 768), (9, 256), (256, 256))
SAMPLE = (16, 768, 2304)


def transfers(cols, m, k, n):
    if cols not in (1, 2) or m not in ROWS or (k, n) not in PROJECTIONS:
        raise ValueError("invalid bias GEMM shape")
    kt = (k + 63) // 64
    mi, ni = m // 16, n // (64 * cols)
    a_len, b_len = kt * 1024, kt * 4160

    @runtime_sequence(bf(mi * a_len), bf(cols * ni * b_len), bf(m * n))
    def sequence(A, B, C):
        for col in range(cols):
            for r in range(4):
                shape = f"shape_c{col}_{r}"
                npu_write_rtp(shape, 0, kt)
                npu_write_rtp(shape, 1, (k - 1) % 64 + 1)
        for i in range(mi):
            # Each replay reuses one A panel for up to 60 output panels.
            for j in range(0, ni, 60):
                count = min(60, ni - j)
                for col in range(cols):
                    ci = ((col * mi + i) * ni + j) * 1024
                    bi = (col * ni + j) * b_len
                    npu_dma_memcpy_nd(f"c{col}", 0, C, offsets=[0, 0, 0, ci],
                                      sizes=[1, 1, 1, count * 1024], issue_token=True)
                    npu_dma_memcpy_nd(f"a{col}", 1, A, offsets=[0, 0, 0, i * a_len],
                                      sizes=[count, 1, 1, a_len])
                    npu_dma_memcpy_nd(f"b{col}", 2, B, offsets=[0, 0, 0, bi],
                                      sizes=[1, 1, 1, count * b_len])
                dma_wait(*(f"c{col}" for col in range(cols)))


def emit(cols):
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice[f"npu2_{cols}col"])
        def graph():
            i32 = IntegerType.get_signless(32)
            partial = MemRefType.get((256,), F32Type.get())
            acc = external_func("hm_bias_acc",
                                [bf(256), bf(4160), partial, MemRefType.get((2,), i32), i32], [i32])
            finish = external_func("hm_aie2p_gemm_bf16_4x64_finalize", [partial, bf(256)])
            workers = []
            for col in range(cols):
                shim, mem = tile(col, 0), tile(col, 1)
                sites = [tile(col, r) for r in range(2, 6)]
                a = input_stream(f"a{col}", shim, mem, [[s] for s in sites], 256)
                b, = input_stream(f"b{col}", shim, mem, [sites], 4160)
                outputs = [object_fifo(f"c{col}_{r}", site, mem, 2, bf(256))
                           for r, site in enumerate(sites)]
                c = object_fifo(f"c{col}", mem, shim, 2, bf(1024))
                object_fifo_link(outputs, c, [0, 256, 512, 768], [])
                for r, site in enumerate(sites):
                    workers.append((site, a[r], b, outputs[r], acc, finish, str(Path("bias.o").resolve())))
            for args in workers:
                worker(*args)
            transfers(cols, *SAMPLE)

        ctx.module.operation.verify()
        return str(ctx.module)


def switches(graph, cols, m, k, n):
    # Replace only the invocation, preserving the allocated addresses in this PDI.
    mod = graph.operation.clone()
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    old, = [op for op in block.operations if op.operation.name == "aiex.runtime_sequence"]
    with InsertionPoint(old):
        transfers(cols, m, k, n)
    old.operation.erase()
    mod.operation.verify()
    cc.run_passes_module(cc.NPU_LOWERING_PIPELINE.materialize(module=True), mod)
    words = translate_npu_to_binary(mod.operation)
    return struct.pack(f"<{len(words)}I", *words)
