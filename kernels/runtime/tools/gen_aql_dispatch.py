"""Extract the HIP launch ABI from the exact device images linked into the runtime."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml


def descriptor(kernel):
    name = kernel[".name"]
    symbol = kernel[".symbol"]
    size = kernel[".kernarg_segment_size"]
    fields = []
    end = 0
    hidden = {}
    for arg in kernel[".args"]:
        offset, length, kind = arg[".offset"], arg[".size"], arg[".value_kind"]
        if kind == "hidden_multigrid_sync_arg":
            # Cooperative kernels must never enter a normal AQL queue.
            return None
        if offset < end or length <= 0 or offset + length > size:
            raise ValueError(f"{name}: invalid argument extent")
        if kind in ("by_value", "global_buffer") and not hidden:
            fields.append((offset, length))
            end = offset + length
        elif kind.startswith("hidden_") and kind not in hidden:
            hidden[kind] = (offset - ((end + 7) & ~7), length)
        else:
            raise ValueError(f"{name}: unsupported argument {kind}")

    # AqlHiddenKernargs is valid only for this version of the code object ABI.
    expected = {}
    if hidden:
        for i, axis in enumerate("xyz"):
            expected["hidden_block_count_" + axis] = (4*i, 4)
            expected["hidden_group_size_" + axis] = (12 + 2*i, 2)
            expected["hidden_remainder_" + axis] = (18 + 2*i, 2)
            expected["hidden_global_offset_" + axis] = (40 + 8*i, 8)
        expected["hidden_grid_dims"] = (64, 2)
    dynamic = "hidden_dynamic_lds_size" in hidden
    if dynamic:
        expected["hidden_dynamic_lds_size"] = (120, 4)
    required = ((end + 7) & ~7) + 256 if hidden else (end + 3) & ~3
    if (hidden != expected or size != required or not fields or size > 65535 or
            kernel[".kernarg_segment_align"] > 64 or kernel[".wavefront_size"] != 32 or
            kernel[".private_segment_fixed_size"] or kernel[".uses_dynamic_stack"] or
            kernel[".sgpr_spill_count"] or kernel[".vgpr_spill_count"]):
        raise ValueError(f"{name}: unsupported dispatch ABI or kernel resources")
    return (symbol, size, kernel[".group_segment_fixed_size"],
            kernel[".max_flat_workgroup_size"], dynamic, fields)


def generate(llvm, arch, archive, runtime, out):
    def run(tool, *args):
        return subprocess.check_output([Path(llvm) / tool, *args])

    layouts = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        obj, fat, code = (Path(tmp) / s for s in ("kernel.o", "fat.bin", "device.co"))
        members = run("llvm-ar", "t", archive).decode().splitlines()
        if not members or len(members) != len(set(members)):
            raise ValueError("empty or ambiguous HIP archive")
        for member in [*members, None]:
            if member:
                obj.write_bytes(run("llvm-ar", "p", archive, member))
            run("llvm-objcopy", "--dump-section", f".hip_fatbin={fat}", obj if member else runtime,
                Path(tmp) / "copy.o")
            bundle = ("--type=o", f"--input={fat}")
            targets = run("clang-offload-bundler", *bundle, "--list").decode().splitlines()
            target, = [t for t in targets if t.endswith("--" + arch)]
            run("clang-offload-bundler", *bundle, "--unbundle", f"--targets={target}",
                f"--output={code}")
            image, = json.loads(run("llvm-readelf", "--elf-output-style=JSON", "--notes", code))
            note, = [n["AMDGPU Metadata"] for section in image["NoteSections"]
                     for n in section["NoteSection"]["Notes"] if "AMDGPU Metadata" in n]
            meta = yaml.load(note, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
            if meta["amdhsa.version"] != [1, 2] or not meta["amdhsa.target"].endswith("--" + arch):
                raise ValueError("unsupported AMDGPU metadata or target")
            for kernel in meta["amdhsa.kernels"]:
                name = kernel[".name"]
                if name in layouts:
                    raise ValueError(f"ambiguous kernel {name}")
                layouts[name] = descriptor(kernel)

    args, rows = [], []
    for name, layout in sorted(layouts.items()):
        if layout is None:
            continue
        symbol, size, group, limit, dynamic, fields = layout
        rows.append(f"    {{{json.dumps(name)}, {json.dumps(symbol)}, {size}, {group}, "
                    f"{limit}, {int(dynamic)}, {len(args)}, {len(fields)}}},")
        args.extend(f"    {{{off}, {length}}}," for off, length in fields)
    out.write_text("constexpr Field fields[] = {\n" + "\n".join(args) +
                   "\n};\nconstexpr Layout layouts[] = {\n" + "\n".join(rows) + "\n};\n")
    print(f"AQL: {len(rows)} kernel layouts, {len(args)} explicit arguments, "
          f"{len(layouts) - len(rows)} cooperative kernels excluded")


if __name__ == "__main__":
    generate(*sys.argv[1:5], Path(sys.argv[5]))
