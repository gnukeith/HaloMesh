"""Layout v1. One persistent AIE2p graph per (mode, column count)."""

from aie.dialects import arith
from aie.dialects.aie import (
    AIEDevice, ObjectFifoPort, buffer, core, device, external_func,
    npu_write_rtp, object_fifo, object_fifo_link, tile,
)
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.ext.scf import _for as range_
from aie.ir import BF16Type, F32Type, IntegerType, MemRefType

CONSUME = ObjectFifoPort.Consume
PRODUCE = ObjectFifoPort.Produce


def bf(count):
    return MemRefType.get((count,), BF16Type.get())


def input_stream(name, shim, mem, groups, size):
    source = object_fifo(name, shim, mem, 2, bf(size * len(groups)))
    parts = [object_fifo(f"{name}_{i}", mem, group, 2, bf(size))
             for i, group in enumerate(groups)]
    offsets = [i * size for i in range(len(groups))] if len(groups) > 1 else []
    object_fifo_link(source, parts, [], offsets)
    return parts


def worker(site, a, b, c, acc, finalize, obj, shape_words=2):
    i32 = IntegerType.get_signless(32)
    shape = buffer(site, MemRefType.get((shape_words,), i32), name=f"shape_{c.sym_name.value}")
    partial = buffer(site, MemRefType.get((256,), F32Type.get()))

    def step(index):
        left = a.acquire(CONSUME, 1)
        right = b.acquire(CONSUME, 1)
        count = acc(left, right, partial, shape, index)
        a.release(CONSUME, 1)
        b.release(CONSUME, 1)
        return count

    @core(site, obj, dynamic_objfifo_lowering=True)
    def compute():
        for _ in range_(0x7fffffff):
            count = step(arith.constant(i32, 0))
            for k in range_(1, count):
                step(arith.index_cast(i32, k))
            dst = c.acquire(PRODUCE, 1)
            finalize(partial, dst)
            c.release(PRODUCE, 1)


def transfers(dec, cols, m, k, n):
    if cols not in ((1, 2, 4) if dec else (1, 2, 8)) or min(m, k, n) <= 0:
        raise ValueError("invalid GEMM partition or dimensions")
    mg = 2 if cols == 8 else 1
    ng = cols // mg
    rows, width = (8, 128) if dec else (16, 64)
    if m % (mg * rows) or n % (ng * width):
        raise ValueError("unaligned BO layout")
    mi, ni = m // (mg * rows), n // (ng * width)
    kt = (k + 63) // 64
    a_len, b_len = rows * kt * 64, width * kt * 64

    params = [f"shape_c{c}_{r}" for c in range(cols) for r in range(4)]
    streams = [(f"a{c}", f"b{c}", f"c{c}") for c in range(cols)]

    @runtime_sequence(bf(m * kt * 64), bf(n * kt * 64), bf(m * n))
    def sequence(A, B, C):
        for shape in params:
            npu_write_rtp(shape, 0, kt)
            npu_write_rtp(shape, 1, k - (kt - 1) * 64)
        for i in range(mi):
            # Replay the A panel for successive N panels. Bound each replay
            # count and drain the joined C streams before reusing BD IDs.
            for j in range(0, ni, 60):
                count = min(60, ni - j)
                for col, (a, b, c) in enumerate(streams):
                    ai = (col // ng * mi + i) * a_len
                    bi = (col % ng * ni + j) * b_len
                    ci = ((col * mi + i) * ni + j) * 1024
                    npu_dma_memcpy_nd(c, 0, C, offsets=[0, 0, 0, ci],
                                      sizes=[1, 1, 1, count * 1024], issue_token=True)
                    npu_dma_memcpy_nd(a, 1, A, offsets=[0, 0, 0, ai],
                                      sizes=[count, 1, 1, a_len])
                    npu_dma_memcpy_nd(b, 2, B, offsets=[0, 0, 0, bi],
                                      sizes=[1, 1, 1, count * b_len])
                dma_wait(*(s[2] for s in streams))


def emit(dec, cols, m, k, n, obj):
    dev = AIEDevice.npu2 if cols == 8 else AIEDevice[f"npu2_{cols}col"]

    with mlir_mod_ctx() as ctx:
        @device(dev)
        def graph():
            i32 = IntegerType.get_signless(32)
            part = MemRefType.get((256,), F32Type.get())
            acc = external_func("hm_aie2p_gemm_bf16_4x64_acc",
                                [bf(256), bf(4096), part, MemRefType.get((2,), i32), i32], [i32])
            finalize = external_func("hm_aie2p_gemm_bf16_4x64_finalize", [part, bf(256)])
            workers = []
            for col in range(cols):
                shim, mem = tile(col, 0), tile(col, 1)
                sites = [tile(col, r) for r in range(2, 6)]
                a_groups = [sites[:2], sites[2:]] if dec else [[s] for s in sites]
                b_groups = [sites[::2], sites[1::2]] if dec else [sites]
                left = input_stream(f"a{col}", shim, mem, a_groups, 256)
                right = input_stream(f"b{col}", shim, mem, b_groups, 4096)
                results = [object_fifo(f"c{col}_{r}", s, mem, 2, bf(256))
                           for r, s in enumerate(sites)]
                c = object_fifo(f"c{col}", mem, shim, 2, bf(1024))
                object_fifo_link(results, c, [0, 256, 512, 768], [])
                for r, site in enumerate(sites):
                    a = left[r // 2 if dec else r]
                    b = right[r % 2 if dec else 0]
                    workers.append((site, a, b, results[r], acc, finalize, obj))

            # Lock definitions must precede every core in the lowered module.
            for args in workers:
                worker(*args)
            transfers(dec, cols, m, k, n)

        ctx.module.operation.verify()
        return str(ctx.module)
