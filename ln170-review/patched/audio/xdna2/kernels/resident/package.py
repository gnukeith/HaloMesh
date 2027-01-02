"""Check one physical image and every invocation before publishing the package."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
from xml.etree import ElementTree

from aie.compiler.aiecc import main as cc
from aie.ir import Context, Location, Module

from build_aot import OUT, PEANO, artifact
from topology import SAMPLE, shapes, switches

BIN = OUT / "resident"
NAME, INSTANCE, ID = "HM_AUDIO", "HMAUDIO", "0x904"


def check_cores(pdi):
    paths = sorted(Path("impl").glob("core_*.elf"))
    assert [p.name for p in paths] == [f"core_0_{r}.elf" for r in range(2, 6)] + ["core_1_2.elf"]
    images = Counter()
    for elf in paths:
        def inspect(tool, *args):
            return subprocess.check_output([PEANO + "/bin/" + tool, *args, elf], text=True)

        headers = inspect("llvm-readelf", "-SW")
        sections = re.findall(r"(\.text|\.data)\s+PROGBITS\s+\w+\s+(\w+)\s+(\w+)", headers)
        assert sections and sections[0][0] == ".text"
        if elf.name == "core_1_2.elf":
            assert [part[0] for part in sections] == [".text", ".data"]
        for _, offset, size in sections:
            start, length = int(offset, 16), int(size, 16)
            data = elf.read_bytes()[start:start + length]
            assert len(data) == length and 0 < length <= 16384
            images[data] += 1
        symbols = inspect("llvm-nm")
        assert " U " not in symbols
        if elf.name == "core_1_2.elf":
            assert " T hm_rowops" in symbols and "hm_audio_acc" not in symbols
            assert "00071000 N x_cons_buff_0" in symbols and "00079040 N y_cons_buff_0" in symbols
            assert "0007d040 N z_buff_0" in symbols
            continue
        code = inspect("llvm-objdump", "-d", "--no-show-raw-insn")
        assert "hm_rowops" not in symbols

        def body(symbol):
            block = re.split(r"\n[0-9a-f]+ <[^.]", code.split(f"<{symbol}>:")[1])[0]
            assert "[sp" not in block and "bfp" not in block
            return block

        acc = body("hm_audio_acc")
        loop, suffix = acc.split("#0x2000")
        assert loop.count("vmac.f") == 4 and "conv.bf16" not in acc
        assert re.search(r"lda\s+r2, \[p3, #8\].*jz\s+r2,", loop, re.S)
        assert suffix.count("vmac.f") == 4 and suffix.index("#0x3f80") < suffix.index("vmac.f")
        finish = body("hm_aie2p_gemm_bf16_4x64_finalize")
        assert finish.count("vst.conv.bf16.fp32") == 8
        assert finish.index("crrnd, #0xc") < finish.index("vst.conv.bf16.fp32")
    for image, count in images.items():
        assert pdi.count(image) == count


def package():
    kernels = cc.emit_design_kernel_json(NAME, ID, INSTANCE, ["bo0", "bo1", "bo2"])
    partition = cc.emit_partition(Path("resident.mlir").read_text(), ID)
    for key, obj in [("kernel", kernels), ("partition", partition), ("memory", cc.mem_topology)]:
        Path(key + ".json").write_text(json.dumps(obj))
    target = BIN / "audio.xclbin"
    subprocess.run(["xclbinutil", "--add-replace-section", "MEM_TOPOLOGY:JSON:memory.json",
                    "--add-kernel", "kernel.json", "--add-replace-section",
                    "AIE_PARTITION:JSON:partition.json", "--quiet", "--output", target], check=True)
    subprocess.run(["xclbinutil", "--quiet", "--input", target,
                    "--dump-section", "EMBEDDED_METADATA:RAW:metadata.xml",
                    "--dump-section", "CONNECTIVITY:JSON:links.json",
                    "--dump-section", "AIE_PARTITION:JSON:part.json"], check=True)
    kernel, = ElementTree.parse("metadata.xml").findall(".//kernel")
    assert kernel.get("name") == NAME and kernel.get("type") == "dpu"
    assert kernel.find("instance").get("name") == INSTANCE
    assert kernel.find("extended-data").get("dpu_kernel_id") == ID
    args = [(int(a.get("id")), a.get("name"), int(a.get("offset"), 0),
             int(a.get("size"), 0), int(a.get("addressQualifier"))) for a in kernel.findall("arg")]
    assert args == [(0, "opcode", 0, 8, 0), (1, "instr", 8, 8, 1), (2, "ninstr", 16, 4, 0),
                    (3, "bo0", 20, 8, 1), (4, "bo1", 28, 8, 1), (5, "bo2", 36, 8, 1)]
    assert [a.get("type") for a in kernel.findall("arg")] == [
        "uint64_t", "char *", "uint32_t", "void*", "void*", "void*"]
    links = json.loads(Path("links.json").read_text())["connectivity"]["m_connection"]
    assert [(int(a["arg_index"]), int(a["mem_data_index"])) for a in links] == [(1, 1), (3, 0), (4, 0), (5, 0)]
    part = json.loads(Path("part.json").read_text())["aie_partition"]
    assert int(part["partition"]["column_width"]) == 2
    desc, = part["PDIs"]
    group, = desc["cdo_groups"]
    assert group["dpu_kernel_ids"] == [ID]
    pdi = Path("design.pdi").read_bytes()
    assert Path(desc["file_name"]).read_bytes() == pdi and target.read_bytes().count(pdi) == 1
    check_cores(pdi)
    return dict(kernel_name=NAME, instance=INSTANCE, type="dpu", dpu_kernel_id=int(ID, 0),
                opcode=3, layout_version=1, units=1, cols=2, xclbin=artifact(target),
                pdi_sha256=hashlib.sha256(pdi).hexdigest())


def check_dma(raw, addresses, shape):
    # Encode the expected device-relative registers, repatches, queue and wait.
    # No generated transaction can touch the other engine's shim or RTP words.
    ops = []
    col = int(shape is None)
    base = (col << 25) + 0x1d000

    def bd(index, arg, start, length, repeat=1):
        reg = base + index * 32
        port = (0x214, 0x21c, 0x204)[arg]
        ops.append([1, 0, reg, 48, length // 4, 0, 0, 0, 0xc0000000, 0x02000000, 0, 0x02000000])
        ops.append([0x81, 48, 0, 0, 0, 0, reg + 4, 0, arg, 0, start, 0])
        if arg == 2:
            ops.append([3, 0, base + 0x200, 0, 0xf00, 0x1f00, 28])
        token = 0x80000000 if arg == 2 else 0
        ops.append([0, 0, base + port, 0, token | ((repeat - 1) << 16) | index, 24])

    if shape is None:
        for i, size in enumerate((32832, 16384, 8256)):
            bd(i, i, 0, size)
        ops.append([0x80, 16, 1 << 16, 0x10100])
    else:
        family, m, k, n = shape
        kt = (k + 63) // 64
        for core in range(4):
            addr = ((core + 2) << 20) + addresses[f"shape_c0_{core}"]
            for i, value in enumerate((kt, k - (kt - 1) * 64, int(family == "bias"))):
                ops.append([0, 0, addr + i * 4, 0, value, 24])
        for row in range(0, m, 16):
            for channel in range(0, n, 60 * 64):
                count = min(60, (n - channel) // 64)
                bd(0, 2, 2 * (row * n + 16 * channel), count * 2048)
                bd(1, 0, row * kt * 128, kt * 2048, count)
                bd(2, 1, channel * kt * 130, count * kt * 8320)
                ops.append([0x80, 16, 0, 0x10100])
    expected = [0x06040100, 0x102, len(ops), len(raw)]
    for op in ops:
        expected.extend(op)
    assert 0 < len(raw) <= 1 << 20 and struct.pack(f"<{len(expected)}I", *expected) == raw


def mutation_checks(raw, addresses, shape):
    # Check that corruption of the column address, RTP, BO patch or completion
    # cannot go unnoticed. Work on a copy, never the published instructions.
    bad = bytearray(raw)
    for pos in range(len(bad)):
        bad[pos] ^= 1
        try:
            check_dma(bad, addresses, shape)
        except AssertionError:
            bad[pos] ^= 1
        else:
            raise ValueError(f"accepted transaction corruption at byte {pos}")


def main():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    BIN.mkdir(parents=True)
    meta = package()
    print("One two-column partition, five linked workers, PDI SHA256", meta["pdi_sha256"])
    for name, path in (("abi", "resident_abi.hpp"), ("bias_layout", "../bias/bias_abi.hpp"),
                       ("base_layout", "../gemm_bf16_arg_spec.hpp"), ("packet_abi", "../rowops/rowops_abi.hpp")):
        target = BIN / "abi" / Path(path).resolve().relative_to(Path.cwd().parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)
        meta[name] = artifact(target)
    tables = {}
    for name, size in (("silu.bf16", 8192), ("sigmoid.f32", 16384),
                       ("rope96.bf16", 438 * 192 * 2), ("rope128.bf16", 4096 * 256 * 2)):
        path = Path("rowops") / name
        assert path.stat().st_size == size
        tables[name] = artifact(Path(shutil.copy(path, BIN)))

    allocated = Path("impl/input_with_addresses.mlir").read_text()
    addresses = {sym: int(addr) for sym, addr in
                 re.findall(r"%(shape_c\d+_\d+) = aie.buffer.*?address = (\d+)", allocated)}
    assert len(addresses) == 4
    entries, cases = {}, []
    with Context(), Location.unknown():
        graph = Module.parse(allocated)

        def generate(key, shape):
            raw = switches(graph, shape)
            if shape == SAMPLE:
                assert raw == Path("sample.bin").read_bytes()
            check_dma(raw, addresses, shape)
            if shape is None or shape == SAMPLE:
                mutation_checks(raw, addresses, shape)
            path = BIN / f"{key}.switches"
            path.write_bytes(raw)
            return artifact(path)

        meta["rowops"] = dict(slot=7, switches=generate("rowops", None), tables=tables)
        for shape in shapes():
            family, m, k, n = shape
            key = f"{family}_m{m}_k{k}_n{n}"
            slots = (16, 32, 64, 112, 208, 448)
            slot = slots.index(m) if family == "enc" else 6 if family == "dec" else 8
            entries[key] = dict(slot=slot, m_padded=m, k=k, n=n, **generate(key, shape))
            cases.append(f"{family} {m} {k} {n}\n")
    assert len(entries) == 101 and len(list(BIN.glob("*.switches"))) == 102
    for test in ("./oracle", "./oracle_san"):
        subprocess.run([test], input="".join(cases), text=True, check=True)
    meta["shapes"] = entries
    manifest = OUT / "resident.json"
    manifest.write_text(json.dumps({"resident": meta}, indent=2) + "\n")
    files = [manifest, *sorted(p for p in BIN.rglob("*") if p.is_file())]
    (OUT / "SHA256SUMS").write_text("".join(f"{artifact(p)['sha256']}  {p.relative_to(OUT)}\n" for p in files))


if __name__ == "__main__":
    main()
