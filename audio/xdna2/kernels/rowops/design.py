"""One XDNA2 column, one worker. A command and both operands are one transaction."""
from pathlib import Path

from aie.dialects.aie import AIEDevice, ObjectFifoPort, core, device, external_func, object_fifo, tile
from aie.dialects.aiex import dma_wait, npu_dma_memcpy_nd, runtime_sequence
from aie.extras.context import mlir_mod_ctx
from aie.helpers.dialects.ext.scf import _for as range_
from aie.ir import IntegerType, MemRefType

SIZES = (32832, 16384, 8256)


def emit():
    with mlir_mod_ctx() as ctx:
        @device(AIEDevice.npu2_1col)
        def graph():
            types = [MemRefType.get((size // 4,), IntegerType.get_signless(32)) for size in SIZES]
            run = external_func("hm_rowops", types.copy())
            shim, site = tile(0, 0), tile(0, 2)
            x = object_fifo("x", shim, site, 1, types[0])
            y = object_fifo("y", shim, site, 1, types[1])
            z = object_fifo("z", site, shim, 1, types[2])

            @core(site, str(Path("rowops.o").resolve()), stack_size=4096)
            def worker():
                for _ in range_(0x7fffffff):
                    left = x.acquire(ObjectFifoPort.Consume, 1)
                    right = y.acquire(ObjectFifoPort.Consume, 1)
                    result = z.acquire(ObjectFifoPort.Produce, 1)
                    run(left, right, result)
                    x.release(ObjectFifoPort.Consume, 1)
                    y.release(ObjectFifoPort.Consume, 1)
                    z.release(ObjectFifoPort.Produce, 1)

            @runtime_sequence(*types)
            def sequence(a, b, c):
                for i, (fifo, bo) in enumerate(((x, a), (y, b), (z, c))):
                    npu_dma_memcpy_nd(fifo, i, bo, sizes=[1, 1, 1, SIZES[i] // 4],
                                      issue_token=(i == 2))
                dma_wait(z)

        ctx.module.operation.verify()
        return str(ctx.module)


if __name__ == "__main__":
    Path("rowops.mlir").write_text(emit())
