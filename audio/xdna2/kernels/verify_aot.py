"""Audit the pinned compiler's raw transaction, XRT metadata and linked AIE2p code."""
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from aie.ir import Context, Location, Module

from build_aot import ABI, BIN, DEC, DURATIONS, ENC, OUT, PEANO, PINS, artifact, switches


def check_partition(entry):
    path = OUT / entry["xclbin"]["path"]
    cols = entry["cols"]
    work = Path("obj") / path.stem
    assert artifact(path) == entry["xclbin"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["xclbinutil", "--quiet", "--input", path.resolve(),
                        "--dump-section", "EMBEDDED_METADATA:RAW:kernel.xml",
                        "--dump-section", "CONNECTIVITY:JSON:links.json",
                        "--dump-section", "AIE_PARTITION:JSON:part.json"], cwd=tmp, check=True)
        folder = Path(tmp)
        part = json.loads((folder / "part.json").read_text())["aie_partition"]
        assert int(part["partition"]["column_width"]) == cols
        pdi, = part["PDIs"]
        assert (folder / pdi["file_name"]).read_bytes() == (work / "design.pdi").read_bytes()
        kernel, = ElementTree.parse(folder / "kernel.xml").findall(".//kernel")
        assert kernel.get("name") == "MLIR_AIE" and kernel.get("type") == "dpu"
        assert kernel.find("instance").get("name") == "MLIRAIE"
        assert kernel.find("extended-data").get("dpu_kernel_id") == "0x901"
        args = [(int(a.get("id")), a.get("name"), int(a.get("offset"), 0),
                 int(a.get("size"), 0), int(a.get("addressQualifier"))) for a in kernel.findall("arg")]
        assert args == [(0, "opcode", 0, 8, 0), (1, "instr", 8, 8, 1), (2, "ninstr", 16, 4, 0),
                        (3, "bo0", 20, 8, 1), (4, "bo1", 28, 8, 1), (5, "bo2", 36, 8, 1)]
        links = json.loads((folder / "links.json").read_text())["connectivity"]["m_connection"]
        assert {int(a["arg_index"]): int(a["mem_data_index"]) for a in links} == {1: 1, 3: 0, 4: 0, 5: 0}

    for c in range(cols):
        for r in range(2, 6):
            elf = work / "impl" / f"core_{c}_{r}.elf"
            code = subprocess.check_output([PEANO + "/bin/llvm-objdump", "-d",
                                            "--no-show-raw-insn", elf], text=True)
            assert "elf32-aie" in code
            for sym in ("acc", "finalize"):
                body = code.split(f"<hm_aie2p_gemm_bf16_4x64_{sym}>:")[1]
                body = re.split(r"\n[0-9a-f]+ <[^.]", body)[0]
                assert "[sp" not in body and "bfp" not in body
                if sym == "acc":
                    assert body.count("vmac.f") == 4 and "conv.bf16" not in body
                else:
                    assert body.count("vst.conv.bf16.fp32") == 8
                    assert body.index("crrnd, #0xc") < body.index("vst.conv.bf16.fp32")
    graph = (work / "impl/input_with_addresses.mlir").read_text()
    locations = re.findall(r"%(shape_c\d+_\d+) = aie.buffer.*?address = (\d+)", graph)
    addresses = {name: int(addr) for name, addr in locations}
    if path.stem == "enc_1col":
        with Context(), Location.unknown():
            # Exercise a partial final chunk without publishing a non-model shape.
            tail = switches(Module.parse(graph), False, 1, 16, 65, 64)
            transaction(tail, addresses, False, 1, 16, 65, 64)
    return addresses


def transaction(data, addresses, dec, cols, m, k, n):
    # XDNA transaction v0.1 uses 32-bit BD lengths and byte offsets in DDR patches.
    assert 0 < len(data) <= 1 << 20
    words = struct.unpack(f"<{len(data) // 4}I", data)
    assert words[:2] == (0x06040100, 0x100 | cols) and words[3] == len(data)
    pos, ops = 4, 0

    def take(size, opcode):
        nonlocal pos, ops
        op = words[pos:pos + size]
        assert len(op) == size and op[0] == opcode
        pos += size
        ops += 1
        return op

    kt = (k + 63) // 64
    for col in range(cols):
        for core in range(4):
            addr = (col << 25) + ((core + 2) << 20) + addresses[f"shape_c{col}_{core}"]
            for offset, value in [(0, kt), (4, (k - 1) % 64 + 1)]:
                assert take(6, 0) == (0, 0, addr + offset, 0, value, 24)

    groups = min(cols, 4)
    rows, width = (8, 128) if dec else (16, 64)
    mi, ni = m // (rows * (cols // groups)), n // (width * groups)
    for i in range(mi):
        j = 0
        while j < ni:
            count = words[pos + 4] // 512
            assert 1 <= count <= ni - j
            for col in range(cols):
                base = (col << 25) + 0x1d000
                a = (col // groups * mi + i) * rows * kt * 64
                b = (col % groups * ni + j) * width * kt * 64
                c = ((col * mi + i) * ni + j) * 1024
                for bd, (bo, start, length, repeats, port) in enumerate([
                    (2, c, count * 1024, 1, 0x204),
                    (0, a, rows * kt * 64, count, 0x214),
                    (1, b, count * width * kt * 64, 1, 0x21c),
                ]):
                    reg = base + bd * 32
                    # Check reserved fields too. A stray stride or tag can redirect DMA.
                    assert take(12, 1) == (1, 0, reg, 48, length // 2, 0, 0, 0,
                                           0xc0000000, 0x02000000, 0, 0x02000000)
                    assert take(12, 0x81) == (0x81, 48, 0, 0, 0, 0, reg + 4, 0,
                                              bo, 0, start * 2, 0)
                    if bo == 2:
                        assert take(7, 3) == (3, 0, base + 0x200, 0, 0xf00, 0x1f00, 28)
                    command = bd | ((repeats - 1) << 16) | (0x80000000 if bo == 2 else 0)
                    assert take(6, 0) == (0, 0, base + port, 0, command, 24)
            for col in range(cols):
                assert take(4, 0x80) == (0x80, 16, col << 16, 0x10100)
            j += count
    assert pos == len(words) and ops == words[2]


def main():
    if not __debug__:
        raise RuntimeError("verification requires enabled assertions")
    manifest = json.loads((OUT / "manifest.json").read_text())
    assert manifest["binding_abi"] == ABI and PINS.items() <= manifest.items()
    assert set(manifest["dpm0"]) == {f"{mode}_{c}col" for c in (1, 2) for mode in ("enc", "dec_one")}
    assert manifest["dec_one"]["cols"] == 4
    assert all(b["cols"] == 8 for b in manifest["buckets"])
    enc = dict(cols=8, buckets=manifest["buckets"], xclbin=manifest["buckets"][0]["xclbin"])
    cases = []
    for item in [enc, manifest["dec_one"], *manifest["dpm0"].values()]:
        addresses = check_partition(item)
        dec = "buckets" not in item
        cols = item["cols"]
        for index, bucket in enumerate([item] if dec else item["buckets"]):
            if dec:
                expected = {f"m{m}_k{k}_n{n}": (m, k, n) for m in (8, 16) for k, n in DEC}
                default = "m8_k1024_n1024"
            else:
                assert bucket["duration_s"] == DURATIONS[index]
                assert bucket.get("xclbin", item["xclbin"]) == item["xclbin"]
                pad = 32 if cols == 8 else 16
                m = ((DURATIONS[index] * 100) // (8 * pad) + 1) * pad
                assert bucket["m_padded"] == m
                expected = {f"k{k}_n{n}": (m, k, n) for k, n in ENC}
                default = "k768_n768"
            assert bucket["shapes"].keys() == expected.keys()
            for key, (m, k, n) in expected.items():
                shape = bucket["shapes"][key]
                path = OUT / shape["path"]
                assert shape == dict(**artifact(path), m_padded=m, k=k, n=n)
                if key == default:
                    assert bucket["switches"] == artifact(path)
                transaction(path.read_bytes(), addresses, dec, cols, m, k, n)
                cases.append(f"{int(dec)} {cols} {m} {k} {n}\n")
    assert len(cases) == len(list(BIN.glob("*.switches"))) == 174
    assert len(list(BIN.glob("*.xclbin"))) == 6
    for test in ("./oracle", "./oracle_san"):
        subprocess.run([test], input="".join(cases), text=True, check=True)
    files = [OUT / "manifest.json", *sorted(BIN.iterdir())]
    (OUT / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n" for p in files))
    print("Verified 6 xclbins, 72 linked cores, 174 DMA transactions and their SHA-256 hashes")


if __name__ == "__main__":
    main()
