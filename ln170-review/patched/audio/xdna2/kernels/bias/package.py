"""Assemble and audit one static DPU program per opt-in partition."""
import hashlib
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from aie.compiler.aiecc import main as cc
from aie.ir import Context, Location, Module

from build_aot import OUT, PEANO, PINS, artifact
from design import PROJECTIONS, ROWS, SAMPLE, emit, switches

BIN = OUT / "bias_gemm"
NAME, INSTANCE, ID = "HM_BIAS", "HMBIAS", "0x903"


def link(work, target, cols):
    source = emit(cols)
    (work / "design.mlir").write_text(source)
    subprocess.run(["aiecc.py", "-j1", "--no-compile-host", "--no-xchesscc", "--no-xbridge",
                    "--peano", PEANO, "--tmpdir=impl", "--aie-generate-pdi", "--pdi-name=design.pdi",
                    "--aie-generate-npu-insts", "--npu-insts-name=default.bin", "design.mlir"],
                   cwd=work, check=True)
    kernels = cc.emit_design_kernel_json(NAME, ID, INSTANCE, ["bo0", "bo1", "bo2"])
    for key, obj in [("kernel", kernels), ("partition", cc.emit_partition(source, ID)),
                     ("memory", cc.mem_topology)]:
        (work / f"{key}.json").write_text(json.dumps(obj))
    subprocess.run(["xclbinutil", "--add-replace-section", "MEM_TOPOLOGY:JSON:memory.json",
                    "--add-kernel", "kernel.json", "--add-replace-section",
                    "AIE_PARTITION:JSON:partition.json", "--quiet", "--output", target.resolve()],
                   cwd=work, check=True)


def check_link(work, target, cols):
    subprocess.run(["xclbinutil", "--quiet", "--input", target.resolve(),
                    "--dump-section", "EMBEDDED_METADATA:RAW:metadata.xml",
                    "--dump-section", "CONNECTIVITY:JSON:links.json",
                    "--dump-section", "AIE_PARTITION:JSON:part.json"], cwd=work, check=True)
    kernel, = ElementTree.parse(work / "metadata.xml").findall(".//kernel")
    assert kernel.get("name") == NAME and kernel.get("type") == "dpu"
    assert kernel.find("instance").get("name") == INSTANCE
    assert kernel.find("extended-data").get("dpu_kernel_id") == ID
    args = [(int(a.get("id")), a.get("name"), int(a.get("offset"), 0),
             int(a.get("size"), 0), int(a.get("addressQualifier"))) for a in kernel.findall("arg")]
    assert args == [(0, "opcode", 0, 8, 0), (1, "instr", 8, 8, 1), (2, "ninstr", 16, 4, 0),
                    (3, "bo0", 20, 8, 1), (4, "bo1", 28, 8, 1), (5, "bo2", 36, 8, 1)]
    links = json.loads((work / "links.json").read_text())["connectivity"]["m_connection"]
    assert [(int(a["arg_index"]), int(a["mem_data_index"])) for a in links] == [(1, 1), (3, 0), (4, 0), (5, 0)]
    part = json.loads((work / "part.json").read_text())["aie_partition"]
    assert int(part["partition"]["column_width"]) == cols
    pdi, = part["PDIs"]
    assert pdi["cdo_groups"][0]["dpu_kernel_ids"] == [ID]
    image = (work / "design.pdi").read_bytes()
    assert image == (work / pdi["file_name"]).read_bytes() and image in target.read_bytes()
    print(f"{cols}-column PDI SHA256 {hashlib.sha256(image).hexdigest()}", flush=True)
    for col in range(cols):
        for row in range(2, 6):
            elf = work / "impl" / f"core_{col}_{row}.elf"
            code = subprocess.check_output([PEANO + "/bin/llvm-objdump", "-d",
                                            "--no-show-raw-insn", elf], text=True)
            assert "elf32-aie" in code

            def body(symbol):
                block = re.split(r"\n[0-9a-f]+ <[^.]", code.split(f"<{symbol}>:")[1])[0]
                assert "[sp" not in block and "bfp" not in block
                return block

            acc = body("hm_bias_acc")
            loop, suffix = acc.split("#0x2000")  # byte address of B[4096]
            assert loop.count("vmac.f") == 4 and "conv.bf16" not in acc
            assert suffix.count("vmac.f") == 4 and suffix.index("#0x3f80") < suffix.index("vmac.f")
            finish = body("hm_aie2p_gemm_bf16_4x64_finalize")
            assert finish.count("vst.conv.bf16.fp32") == 8
            assert finish.index("crrnd, #0xc") < finish.index("vst.conv.bf16.fp32")


def check_dma(raw, addresses, cols, m, k, n):
    # Reconstruct every 32-bit transaction word independently from BO geometry.
    kt = (k + 63) // 64
    ops = []
    for col in range(cols):
        for core in range(4):
            addr = (col << 25) + ((core + 2) << 20) + addresses[f"shape_c{col}_{core}"]
            ops.append([0, 0, addr, 0, kt, 24])
            ops.append([0, 0, addr + 4, 0, k - (kt - 1) * 64, 24])
    panels = n // (64 * cols)
    for row in range(0, m, 16):
        for panel in range(0, panels, 60):
            count = min(60, panels - panel)
            for col in range(cols):
                base = (col << 25) + 0x1d000
                a = row * kt * 64
                b = (col * panels + panel) * kt * 4160
                c = (col * m + row) * (n // cols) + panel * 1024
                for bd, (arg, offset, length, replay, port) in enumerate([
                    (2, c, count * 1024, 1, 0x204),
                    (0, a, 1024 * kt, count, 0x214),
                    (1, b, 4160 * kt * count, 1, 0x21c),
                ]):
                    reg = base + bd * 32
                    ops.append([1, 0, reg, 48, length // 2, 0, 0, 0, 0xc0000000, 0x02000000, 0, 0x02000000])
                    ops.append([0x81, 48, 0, 0, 0, 0, reg + 4, 0, arg, 0, 2 * offset, 0])
                    if arg == 2:
                        ops.append([3, 0, base + 0x200, 0, 0xf00, 0x1f00, 28])
                    token = 0x80000000 if arg == 2 else 0
                    ops.append([0, 0, base + port, 0, token | ((replay - 1) << 16) | bd, 24])
            for col in range(cols):
                ops.append([0x80, 16, col << 16, 0x10100])
    expected = [0x06040100, 0x100 | cols, len(ops), len(raw)]
    for op in ops:
        expected.extend(op)
    assert 0 < len(raw) <= 1 << 20
    assert struct.pack(f"<{len(expected)}I", *expected) == raw


def partition(cols, cases):
    name = f"enc_{cols}col"
    work = Path("obj") / name
    work.mkdir(parents=True)
    target = BIN / f"{name}.xclbin"
    link(work, target, cols)
    check_link(work, target, cols)
    allocated = (work / "impl/input_with_addresses.mlir").read_text()
    addresses = {sym: int(addr) for sym, addr in
                 re.findall(r"%(shape_c\d+_\d+) = aie.buffer.*?address = (\d+)", allocated)}
    shapes = {}
    with Context(), Location.unknown():
        graph = Module.parse(allocated)
        for m in ROWS:
            for k, n in PROJECTIONS:
                key = f"m{m}_k{k}_n{n}"
                path = BIN / f"{name}_{key}.switches"
                raw = switches(graph, cols, m, k, n)
                if (m, k, n) == SAMPLE:
                    assert raw == (work / "default.bin").read_bytes()
                check_dma(raw, addresses, cols, m, k, n)
                path.write_bytes(raw)
                shapes[key] = dict(**artifact(path), m_padded=m, k=k, n=n)
                cases.append(f"{cols} {m} {k} {n}\n")
    return dict(cols=cols, xclbin=artifact(target), shapes=shapes)


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    for command, pin in ((["aiecc.py", "--version"], PINS["mlir_aie_commit"]),
                         ([PEANO + "/bin/clang++", "--version"], "a36c62b9"),
                         (["xclbinutil", "--version"], "2.25.00")):
        if pin not in subprocess.check_output(command, text=True, stderr=subprocess.STDOUT):
            raise RuntimeError(f"wrong toolchain for {command[0]}")
    BIN.mkdir(parents=True)
    header = Path(shutil.copy("bias_abi.hpp", BIN))
    meta = dict(kernel_name=NAME, instance=INSTANCE, type="dpu", dpu_kernel_id=int(ID, 0),
                opcode=3, slot=8, layout_version=1, abi=artifact(header))
    cases = []
    for cols in (1, 2):
        meta[f"enc_{cols}col"] = partition(cols, cases)
    assert len(cases) == len(list(BIN.glob("*.switches"))) == 96
    for test in ("./oracle", "./oracle_san"):
        subprocess.run([test], input="".join(cases), text=True, check=True)
    manifest = OUT / "bias_gemm.json"
    manifest.write_text(json.dumps({"bias_gemm": meta}, indent=2) + "\n")
    (OUT / "SHA256SUMS").write_text("".join(
        f"{artifact(p)['sha256']}  {p.relative_to(OUT)}\n" for p in [manifest, *sorted(BIN.iterdir())]))


if __name__ == "__main__":
    main()
