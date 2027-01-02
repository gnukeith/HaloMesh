#!/usr/bin/env python3
"""Mutation check for runtime/tests/test_fabric_preflight.cpp.

Copies the production header into work/d111/build/mutants, applies one
source mutation at a time, compiles the permanent host test and requires a
failure. A clean copy must pass first.
"""
import pathlib
import resource
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SRC = ROOT / "new" / "runtime" / "src"
TEST = ROOT / "new" / "runtime" / "tests" / "test_fabric_preflight.cpp"
WORK = ROOT / "build" / "mutants"


def lower_limit(which, cap):
    soft, hard = resource.getrlimit(which)
    if soft != resource.RLIM_INFINITY and soft <= cap:
        return
    new_soft = cap if hard == resource.RLIM_INFINITY or hard >= cap else hard
    resource.setrlimit(which, (new_soft, hard))


def limit():
    lower_limit(resource.RLIMIT_FSIZE, 16 * 1024 * 1024)
    lower_limit(resource.RLIMIT_AS, 800 * 1024 * 1024)


def run(cmd):
    return subprocess.run(
        ["taskset", "-c", "14", *cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=30,
        preexec_fn=limit,
    )


def compile_and_run(header_text):
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    (WORK / "fabric_preflight.hpp").write_text(header_text)
    binary = WORK / "test_fabric_preflight"
    cc = run([
        "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
        "-fno-fast-math", "-ffp-contract=off",
        "-I", str(WORK), "-I", str(SRC), str(TEST), "-o", str(binary),
    ])
    if cc.returncode != 0:
        return "compile", cc.returncode, cc.stdout
    rr = run([str(binary)])
    return "run", rr.returncode, rr.stdout


MUTANTS = [
    ("remove capability bit", [
        ("kCapabilityDeadBlockElision | (kStage3Revision << kStage3Shift)",
         "(kStage3Revision << kStage3Shift)"),
    ]),
    ("move capability bit", [
        ("kCapabilityDeadBlockElision = 1u << 4;",
         "kCapabilityDeadBlockElision = 1u << 5;"),
    ]),
    ("change stage-3 revision", [
        ("kStage3Revision = 7u;", "kStage3Revision = 8u;"),
    ]),
    ("move vision prior flag", [
        ("kFlagVision = 1u << 2;", "kFlagVision = 1u << 3;"),
    ]),
    ("swap record words", [
        ("return Record{{kCmdReady, mode_bits}};",
         "return Record{{mode_bits, kCmdReady}};"),
    ]),
    ("change record word count", [
        ("kModeWords = 2u;", "kModeWords = 3u;"),
        ("static_assert(kModeBytes == 8u);", "static_assert(kModeBytes == 12u);"),
    ]),
    ("drop size check", [
        ("if (!peer || bytes != kModeBytes) return false;",
         "if (!peer || bytes == SIZE_MAX) return false;"),
    ]),
    ("drop command check", [
        ("return words[0] == kCmdReady && words[1] == expected_mode;",
         "return words[1] == expected_mode;"),
    ]),
    ("drop mode check", [
        ("return words[0] == kCmdReady && words[1] == expected_mode;",
         "(void)expected_mode;\n    return words[0] == kCmdReady;"),
    ]),
    ("ignore second peer", [
        ("return peer_matches(first, bytes, expected_mode) &&\n           peer_matches(second, bytes, expected_mode);",
         "(void)second;\n    return peer_matches(first, bytes, expected_mode);"),
    ]),
]

original = (SRC / "fabric_preflight.hpp").read_text()
stage, code, output = compile_and_run(original)
if stage != "run" or code != 0 or "all controls passed" not in output:
    print(f"CONTROL FAILED ({stage}, rc={code}): {output}", file=sys.stderr)
    sys.exit(1)
print("control: clean header passes")

killed = 0
for name, edits in MUTANTS:
    text = original
    for old, new in edits:
        if old not in text:
            print(f"mutant {name!r}: pattern missing: {old!r}", file=sys.stderr)
            sys.exit(1)
        text = text.replace(old, new, 1)
    stage, code, output = compile_and_run(text)
    if stage == "run" and code == 0:
        print(f"mutant {name!r}: SURVIVED: {output.strip()}")
        sys.exit(1)
    detail = f"{stage} rc={code}" if stage == "run" else "compile rejected"
    print(f"mutant {name!r}: killed ({detail})")
    killed += 1

print(f"mutation result: {killed}/{len(MUTANTS)} killed")
