"""Package one device program and check the actual xclbin, ELF and transaction."""
import hashlib
import json
import shutil
import struct
import subprocess
from pathlib import Path
from xml.etree import ElementTree

from aie.compiler.aiecc import main as cc

from design import SIZES

OUT = Path("rowops")
NAME, INSTANCE, ID = "HM_ROWOPS", "HMROWOPS", "0x902"
PEANO = "/opt/peano/llvm-aie/bin/"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_switches():
    raw = (OUT / "rowops.switches").read_bytes()
    words = list(struct.unpack("<105I", raw))
    expected = [0x06040100, 0x101, 11, 420]
    for i, size in enumerate(SIZES):
        addr = 0x1d000 + 32 * i
        expected.extend([1, 0, addr, 48, size // 4, 0, 0, 0, 0xc0000000, 0x02000000, 0, 0x02000000])
        expected.extend([0x81, 48, 0, 0, 0, 0, addr + 4, 0, i, 0, 0, 0])
        if i == 2:
            expected.extend([3, 0, 0x1d200, 0, 0xf00, 0x1f00, 28])
        expected.extend([0, 0, [0x1d214, 0x1d21c, 0x1d204][i], 0, [0, 1, 0x80000002][i], 24])
    expected.extend([0x80, 16, 0, 0x10100])
    if words != expected:
        raise ValueError("unexpected descriptor, DMA patch or completion token")


def package():
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    elf = "impl/core_0_2.elf"
    symbols = subprocess.check_output([PEANO + "llvm-nm", elf], text=True)
    assert " T hm_rowops" in symbols and " U " not in symbols
    assert "00071000 N x_cons_buff_0" in symbols and "00079040 N y_cons_buff_0" in symbols
    assert "0007d040 N z_buff_0" in symbols
    kernels = cc.emit_design_kernel_json(NAME, ID, INSTANCE, ["bo0", "bo1", "bo2"])
    partition = cc.emit_partition(Path("rowops.mlir").read_text(), ID)
    for key, obj in [("kernel", kernels), ("partition", partition), ("memory", cc.mem_topology)]:
        Path(key + ".json").write_text(json.dumps(obj))
    target = OUT / "rowops.xclbin"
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
    links = json.loads(Path("links.json").read_text())["connectivity"]["m_connection"]
    assert [(int(a["arg_index"]), int(a["mem_data_index"])) for a in links] == [(1, 1), (3, 0), (4, 0), (5, 0)]
    part = json.loads(Path("part.json").read_text())["aie_partition"]
    assert int(part["partition"]["column_width"]) == 1
    pdi, = part["PDIs"]
    assert Path(pdi["file_name"]).read_bytes() == Path("design.pdi").read_bytes()
    assert pdi["cdo_groups"][0]["dpu_kernel_ids"] == [ID]
    shutil.copy("rowops_abi.hpp", OUT)
    shutil.copy("rowops.switches", OUT)
    verify_switches()


def manifest():
    meta = dict(kernel_name=NAME, instance=INSTANCE, type="dpu", dpu_kernel_id=int(ID, 0),
                opcode=3, slot=7, layout_version=1, cols=1, ops=list(range(256, 274)))
    for key, filename, size in [
        ("abi", "rowops_abi.hpp", None), ("xclbin", "rowops.xclbin", None),
        ("switches", "rowops.switches", 420), ("silu", "silu.bf16", 8192),
        ("sigmoid", "sigmoid.f32", 16384), ("rope96", "rope96.bf16", 438 * 192 * 2),
        ("rope128", "rope128.bf16", 4096 * 256 * 2),
    ]:
        path = OUT / filename
        assert size is None or path.stat().st_size == size
        meta[key] = dict(path=str(path), sha256=sha(path))
    path = Path("rowops.json")
    path.write_text(json.dumps({"rowops": meta}, indent=2) + "\n")
    Path("SHA256SUMS").write_text("".join(f"{sha(p)}  {p}\n" for p in [path, *sorted(OUT.iterdir())]))


if __name__ == "__main__":
    package()
    manifest()
