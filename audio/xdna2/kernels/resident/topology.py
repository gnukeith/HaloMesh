"""One PDI. Four GEMM workers on column zero and one packet worker on column one."""
from pathlib import Path
import struct

from aie.compiler.aiecc import main as cc
from aie.dialects.aie import (
    AIEDevice, core, device, external_func, npu_write_rtp, object_fifo, object_fifo_link,
    tile, translate_npu_to_binary,
)
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.ext.scf import _for as range_
from aie.ir import F32Type, InsertionPoint, IntegerType, MemRefType

from bias.design import PROJECTIONS, ROWS
from build_aot import DEC, ENC
from iron_bf16_gemm_design import CONSUME, PRODUCE, bf, input_stream, worker
from rowops.design import SIZES

SAMPLE = ("bias", 16, 768, 2304)


def shapes():
    for family, rows, pairs in (("enc", ROWS, ENC), ("dec", (16,), DEC),
                                ("bias", ROWS, PROJECTIONS)):
        for m in rows:
            for k, n in pairs:
                yield family, m, k, n


def matrix_sequence(family, m, k, n):
    kt = (k + 63) // 64
    a_panel, b_panel = kt * 1024, kt * 4160
    mi, ni = m // 16, n // 64

    @runtime_sequence(bf(mi * a_panel), bf(ni * b_panel), bf(m * n))
    def sequence(a, b, c):
        for r in range(4):
            name = f"shape_c0_{r}"
            npu_write_rtp(name, 0, kt)
            npu_write_rtp(name, 1, (k - 1) % 64 + 1)
            npu_write_rtp(name, 2, int(family == "bias"))
        for i in range(mi):
            for j in range(0, ni, 60):
                count = min(60, ni - j)
                npu_dma_memcpy_nd("c0", 0, c, offsets=[0, 0, 0, (i * ni + j) * 1024],
                                  sizes=[1, 1, 1, count * 1024], issue_token=True)
                npu_dma_memcpy_nd("a0", 1, a, offsets=[0, 0, 0, i * a_panel],
                                  sizes=[count, 1, 1, a_panel])
                npu_dma_memcpy_nd("b0", 2, b, offsets=[0, 0, 0, j * b_panel],
                                  sizes=[1, 1, 1, count * b_panel])
                dma_wait("c0")


def packet_types():
    return [MemRefType.get((s // 4,), IntegerType.get_signless(32)) for s in SIZES]


def packet_sequence():
    @runtime_sequence(*packet_types())
    def sequence(a, b, c):
        for i, (name, bo) in enumerate(zip("xyz", (a, b, c), strict=True)):
            npu_dma_memcpy_nd(name, i, bo, sizes=[1, 1, 1, SIZES[i] // 4], issue_token=i == 2)
        dma_wait("z")


def emit():
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2_2col)
        def graph():
            i32 = IntegerType.get_signless(32)
            part = MemRefType.get((256,), F32Type.get())
            acc = external_func("hm_audio_acc",
                                [bf(256), bf(4160), part, MemRefType.get((3,), i32), i32], [i32])
            finish = external_func("hm_aie2p_gemm_bf16_4x64_finalize", [part, bf(256)])
            types = packet_types()
            run = external_func("hm_rowops", types.copy())
            shim, mem = tile(0, 0), tile(0, 1)
            sites = [tile(0, r) for r in range(2, 6)]
            port, site = tile(1, 0), tile(1, 2)
            a = input_stream("a0", shim, mem, [[s] for s in sites], 256)
            b, = input_stream("b0", shim, mem, [sites], 4160)
            outputs = [object_fifo(f"c0_{r}", s, mem, 2, bf(256)) for r, s in enumerate(sites)]
            c = object_fifo("c0", mem, shim, 2, bf(1024))
            object_fifo_link(outputs, c, [0, 256, 512, 768], [])
            x = object_fifo("x", port, site, 1, types[0])
            y = object_fifo("y", port, site, 1, types[1])
            z = object_fifo("z", site, port, 1, types[2])
            for r, s in enumerate(sites):
                worker(s, a[r], b, outputs[r], acc, finish, str(Path("resident.o").resolve()),
                       shape_words=3)

            @core(site, str(Path("rowops.o").resolve()), stack_size=4096)
            def packet_worker():
                for _ in range_(0x7fffffff):
                    run(x.acquire(CONSUME, 1), y.acquire(CONSUME, 1), z.acquire(PRODUCE, 1))
                    x.release(CONSUME, 1)
                    y.release(CONSUME, 1)
                    z.release(PRODUCE, 1)

            matrix_sequence(*SAMPLE)
        ctx.module.operation.verify()
        return str(ctx.module)


def switches(graph, shape):
    mod = graph.operation.clone()
    block = mod.body.operations[0].operation.regions[0].blocks[0]
    old, = [op for op in block.operations if op.operation.name == "aiex.runtime_sequence"]
    with InsertionPoint(old):
        if shape is None:
            packet_sequence()
        else:
            matrix_sequence(*shape)
    old.operation.erase()
    mod.operation.verify()
    cc.run_passes_module(cc.NPU_LOWERING_PIPELINE.materialize(module=True), mod)
    words = translate_npu_to_binary(mod.operation)
    return struct.pack(f"<{len(words)}I", *words)


if __name__ == "__main__":
    Path("resident.mlir").write_text(emit())
