"""Build a PDI once per partition. Derive every switch from its allocated graph."""
import hashlib
import json
import struct
import subprocess
from pathlib import Path

from aie.compiler.aiecc import main as cc
from aie.dialects.aie import translate_npu_to_binary
from aie.ir import Context, InsertionPoint, Location, Module

from iron_bf16_gemm_design import emit, transfers

OUT = Path("build_aot")
BIN = OUT / "xclbins"
PEANO = "/opt/peano/llvm-aie"
DURATIONS = (1, 2, 4, 8, 16, 35)
ENC = ((768, 768), (768, 1536), (768, 2304), (2304, 768), (768, 1024),
       (1024, 1024), (4096, 768), (768, 15104))
DEC = ((1024, 512), (1024, 1024), (1024, 3072), (3072, 1024), (1024, 16384))

PINS = dict(fastflowlm_version="1.0.17",
            fastflowlm_commit="4ea2b6c71d697e6b8514b27a2c655684e220766f",
            fastflowlm_license="MIT",
            aie_build_image="ghcr.io/rocm/fastflowlm/aie-build@sha256:1a97324957a81178be1882570e40228aba1934e07fad8cfc2b12220a6908fc4c",
            xrt_version="2.25.0", mlir_aie_commit="4143812c93bf205250a9b762fb09147410e87558",
            peano_version="22.0.0.2026090201+a36c62b9", precision="bf16_mac_elem_64")

ABI = dict(kernel_name="MLIR_AIE", instance="MLIRAIE", dpu_kernel_id=0x901, opcode=3,
           arg_indices=dict(opcode=0, instr=1, ninstr=2, a=3, b=4, c=5),
           tile_m=4, tile_n=64, k_chunk=64, rounding="rnd_conv_even", layout_version=1)


def artifact(path):
    return dict(path=str(path.relative_to(OUT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def switches(graph, dec, cols, m, k, n):
    module = graph.operation.clone()
    block = module.body.operations[0].operation.regions[0].blocks[0]
    old, = [op for op in block.operations if op.operation.name == "aiex.runtime_sequence"]
    with InsertionPoint(old):
        transfers(dec, cols, m, k, n)
    old.operation.erase()
    module.operation.verify()
    cc.run_passes_module(cc.NPU_LOWERING_PIPELINE.materialize(module=True), module)
    words = translate_npu_to_binary(module.operation)
    return struct.pack(f"<{len(words)}I", *words)


def compile_graph(work, target, dec, cols, sample):
    source = emit(dec, cols, *sample, str(Path("gemm.o").resolve()))
    (work / "design.mlir").write_text(source)
    subprocess.run(["aiecc.py", "-j1", "--no-compile-host", "--no-xchesscc", "--no-xbridge",
                    "--peano", PEANO, "--tmpdir=impl", "--aie-generate-pdi",
                    "--pdi-name=design.pdi", "--aie-generate-npu-insts",
                    "--npu-insts-name=default.bin", "design.mlir"], cwd=work, check=True)
    # The pinned aiecc CLI hardcodes five data BOs. Package its PDI with
    # exactly the three used by the runtime sequence and XRT invocation.
    kernels = cc.emit_design_kernel_json(buffer_args=["bo0", "bo1", "bo2"])
    (work / "kernel.json").write_text(json.dumps(kernels))
    (work / "partition.json").write_text(json.dumps(cc.emit_partition(source)))
    (work / "memory.json").write_text(json.dumps(cc.mem_topology))
    subprocess.run(["xclbinutil", "--add-replace-section", "MEM_TOPOLOGY:JSON:memory.json",
                    "--add-kernel", "kernel.json", "--add-replace-section",
                    "AIE_PARTITION:JSON:partition.json", "--quiet", "--output", target.resolve()],
                   cwd=work, check=True)


def partition(dec, cols):
    name = ("dec_one" if dec else "enc") + f"_{cols}col"
    print(f"Building {name}", flush=True)
    work = Path("obj") / name
    work.mkdir(parents=True)
    target = BIN / f"{name}.xclbin"
    padded = (32, 32, 64, 128, 224, 448) if cols == 8 else (16, 32, 64, 112, 208, 448)
    sample = (8, 1024, 1024) if dec else (padded[0], 768, 768)
    compile_graph(work, target, dec, cols, sample)
    result = dict(cols=cols, xclbin=artifact(target))
    with Context(), Location.unknown():
        graph = Module.parse((work / "impl/input_with_addresses.mlir").read_text())
        default = switches(graph, dec, cols, *sample)
        if default != (work / "default.bin").read_bytes():
            raise ValueError(f"{name} default instructions disagree with aiecc")

        def shapes(rows, prefix):
            entries = {}
            for m in rows:
                for k, n in DEC if dec else ENC:
                    key = (f"m{m}_" if dec else "") + f"k{k}_n{n}"
                    path = BIN / f"{prefix}_{key}.switches"
                    path.write_bytes(switches(graph, dec, cols, m, k, n))
                    entries[key] = dict(**artifact(path), m_padded=m, k=k, n=n)
            main = entries["m8_k1024_n1024" if dec else "k768_n768"]
            return dict(shapes=entries, switches={k: main[k] for k in ("path", "sha256")})

        if dec:
            result.update(shapes((8, 16), name))
        else:
            result["buckets"] = [
                dict(duration_s=s, m_padded=m, **shapes((m,), f"{name}_{s}s"))
                for s, m in zip(DURATIONS, padded, strict=True)
            ]
    return result


def main():
    for command, pin in ((["aiecc.py", "--version"], PINS["mlir_aie_commit"]),
                         ([PEANO + "/bin/clang++", "--version"], "a36c62b9"),
                         (["xclbinutil", "--version"], "2.25.00")):
        if pin not in subprocess.check_output(command, text=True, stderr=subprocess.STDOUT):
            raise RuntimeError(f"wrong toolchain for {command[0]}")
    BIN.mkdir(parents=True)
    dpm0 = {}
    for cols in (1, 2):
        dpm0[f"enc_{cols}col"] = partition(False, cols)
        dpm0[f"dec_one_{cols}col"] = partition(True, cols)
    dec = partition(True, 4)
    enc = partition(False, 8)
    buckets = enc.pop("buckets")
    for bucket in buckets:
        bucket.update(enc)
    manifest = dict(**PINS, binding_abi=ABI, buckets=buckets, dec_one=dec, dpm0=dpm0)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
