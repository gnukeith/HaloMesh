"""D88 independent review harness builder (no Cargo, no network).

Copies the read-only reference-wave8 control-plane sources into a private tmp
directory under work/d88, applies the requested patch there, and extracts only
the reviewed items from the patched source into a rustc --test crate together
with D88's own harness and tests. Run from work/d88:
    taskset -c 5 python3 -B extract.py [variant ...]
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVIEW = Path("/tmp/hm-delivery-study.CoKUaGGX/review")
STOCK = REVIEW / "reference-wave8" / "control-plane" / "src"
D67_PATCH = REVIEW / "cycle" / "d67" / "d67_decode_window.patch"
B06_PATCH = REVIEW / "cycle" / "b06" / "b06_decode_window.patch"
PATCHES = {"stock": [], "d67": [D67_PATCH], "b06": [B06_PATCH]}

EXPECTED_FAILURES = {
    "stock": None,
    "d67": None,
    "b06": set(),
}


def read(path):
    return Path(path).read_text().splitlines(keepends=True)


def find(lines, pattern, start=0):
    rx = re.compile(pattern)
    for i in range(start, len(lines)):
        if rx.search(lines[i]):
            return i
    raise KeyError(pattern)


def with_attrs(lines, i):
    while i > 0 and re.match(r"^\s*(#\[|///)", lines[i - 1]):
        i -= 1
    return i


def top_item(lines, anchor):
    i = with_attrs(lines, find(lines, anchor))
    j = find(lines, r"^\}\s*$", i)
    return "".join(lines[i : j + 1])


def top_method(lines, name):
    i = with_attrs(lines, find(lines, r"^    (pub(\(crate\))? )?fn " + re.escape(name) + r"\("))
    j = find(lines, r"^    \}\s*$", i)
    return "".join(lines[i : j + 1])


def const_line(lines, name, prefix=r"^(pub(\(crate\))? )?"):
    i = find(lines, prefix + r"const " + re.escape(name) + r"\b")
    return lines[i]


def scheduler_window_tests(lines):
    start = find(lines, r"^    #\[test\]\s*$")
    while "fn adaptive_deadlines_include_ties_and_future_replacements" not in lines[start + 1]:
        start = find(lines, r"^    #\[test\]\s*$", start + 1)
    end = find(lines, r"^    fn burst_guard_releases_even_when_fabric_state_was_poisoned", start)
    while not lines[end].lstrip().startswith("#[test]"):
        end -= 1
    body = []
    for line in lines[start:end]:
        if line.startswith("    "):
            body.append(line[4:])
        else:
            body.append(line)
    return "mod scheduler_window_tests {\n    use super::*;\n" + "".join(body) + "}\n"


def extract(ffi, sch):
    parts = []
    parts.append("// GENERATED from patched reference-wave8 sources by extract.py.\n")

    for name in [
        "HM_STEP_MAX_SLOTS",
        "HM_STEP_INLINE_TOKENS",
        "HM_STEP_PREFILL_RING_TOKENS",
        "HM_PREFILL_RING_SLOT",
        "HM_STEP_KIND_DECODE",
        "HM_STEP_KIND_PREFILL",
        "HM_STEP_KIND_CANCEL",
        "HM_STEP_FLAG_EMIT",
        "HM_STEP_FLAG_FIRST_PREFILL",
        "HM_STEP_FLAG_LAST_CHUNK",
        "HM_TOKEN_FLAG_FINAL",
        "HM_BATCH_FLAG_PREFILL_RING",
        "HM_MIXED_PREFILL_CHUNK_MIN",
        "HM_MIXED_PREFILL_CHUNK_MAX",
        "DEFAULT_MIXED_PREFILL_CHUNK_MIN",
        "DEFAULT_STEP_BUDGET_MS",
        "MIN_STEP_BUDGET_MS",
        "MAX_STEP_BUDGET_MS",
        "DEFAULT_DECODE_STEP_MS",
        "DEFAULT_PREFILL_MS_PER_TOK",
        "MIN_PREFILL_US_PER_TOK",
        "TOKEN_TEXT_CAP",
        "COLD_PREFILL",
        "SHORT_PREFILL",
        "ADAPTIVE_STARVATION_GAP",
        "HM_ENGINE_E_HIP",
        "HM_ENGINE_E_RDMA",
        "HM_ENGINE_E_NONFINITE",
    ]:
        parts.append(const_line(ffi, name))

    parts.append(top_item(ffi, r"^pub struct HmTokenEvent \{"))
    parts.append(top_item(ffi, r"^pub enum BackendError \{"))
    parts.append(top_item(ffi, r"^pub enum FinishReason \{"))
    parts.append(top_item(ffi, r"^pub trait TokenSink"))
    parts.append(top_item(ffi, r"^struct SeqTrack \{"))
    parts.append(top_item(ffi, r"^struct BatchSinkCtx \{"))
    parts.append(top_item(ffi, r"^impl BatchSinkCtx \{"))
    parts.append(top_item(ffi, r"^unsafe extern \"C\" fn batch_token_callback\("))
    parts.append(top_item(ffi, r"^fn status_is_fatal\("))
    parts.append(top_item(ffi, r"^struct EmaState \{"))
    parts.append(top_item(ffi, r"^impl EmaState \{"))
    parts.append(top_item(ffi, r"^impl Default for EmaState \{"))
    parts.append(top_item(ffi, r"^fn ema_update_integer\("))
    parts.append(top_item(ffi, r"^pub struct LatencyBudget \{"))
    parts.append(top_item(ffi, r"^impl Default for LatencyBudget \{"))
    parts.append(top_item(ffi, r"^impl LatencyBudget \{"))
    parts.append(top_item(ffi, r"^enum StepTiming \{"))

    for name in ["MAX_SUFFIX_K", "MIXED_FIXED_US", "FLOOR", "WINDOW", "MIXED_GAP"]:
        parts.append(const_line(sch, name))
    parts.append(top_item(sch, r"^pub\(crate\) struct DecodeWindow \{"))
    parts.append(top_item(sch, r"^impl DecodeWindow \{"))
    parts.append(top_item(sch, r"^pub\(crate\) struct MixedBudget \{"))
    parts.append(top_item(sch, r"^impl MixedBudget \{"))

    parts.append("\nimpl EngineWorker {\n")
    for name in [
        "peek_step_id",
        "call_engine_step",
        "choose_prefill",
        "oldest_cold",
        "select_adaptive_primary",
        "adaptive_fallback_cap",
        "adaptive_chunk",
        "apply_track",
        "commit_slot_emitted",
        "run_decode_batch",
        "run_mixed_batch",
    ]:
        parts.append(top_method(ffi, name))
    parts.append("}\n")

    parts.append(scheduler_window_tests(sch))
    return "".join(parts)


def source_checks(ffi_text, sch_text, kernels_text):
    out = []

    def check(name, cond, detail=""):
        out.append(("PASS" if cond else "FAIL") + f" {name} {detail}")
        if not cond:
            raise AssertionError(f"source check failed: {name} {detail}")

    pure_start = ffi_text.index("    fn run_decode_batch(")
    pure_end = ffi_text.index("    fn choose_prefill(", pure_start)
    pure = ffi_text[pure_start:pure_end]
    mixed_start = ffi_text.index("    fn run_mixed_batch(")
    mixed_end = ffi_text.index("    fn run_prefill_batch(", mixed_start)
    mixed = ffi_text[mixed_start:mixed_end]
    prefill_start = ffi_text.index("    fn run_prefill_batch(")
    prefill_end = ffi_text.index("    fn drain_queued_user(", prefill_start)
    prefill = ffi_text[prefill_start:prefill_end]

    check("pure_prepare_before_reset", "window.begin_step(step_id)" in pure and pure.index("window.begin_step(step_id)") < pure.index("self.batch.reset(step_id"))
    check("pure_prepare_after_peek", pure.index("self.peek_step_id()") < pure.index("window.begin_step(step_id)"))
    check("pure_record_gated_by_step", ".record_if_active(step_id" in pure)
    check("mixed_prepare_before_cold_branch", "window.begin_step(self.next_step_id)" in mixed and mixed.index("window.begin_step(self.next_step_id)") < mixed.index("let (chosen, chunk) = if let Some(cold) = cold {"))
    rec_pos = mixed.index(".window.record(")
    rec_context = "\n".join(mixed[:rec_pos].splitlines()[-4:])
    check(
        "mixed_record_unconditional_terminal_guard",
        "terminal.is_none()" in rec_context and "cold.is_some()" not in rec_context,
        rec_context.replace("\n", " | ")[-120:],
    )
    check("mixed_prepare_all_decode_indices", mixed.count("window.begin_step(") == 1 and mixed.count("for &i in &self.decode_indices") + mixed.count("for &index in &self.decode_indices") >= 1)
    check("prefill_path_has_no_window_ops", "window." not in prefill)
    prod_ffi = ffi_text[ffi_text.index("impl EngineWorker {") : ffi_text.index("\n#[cfg(test)]")]
    check("ffi_begin_step_sites", prod_ffi.count("window.begin_step(") == 2, str(prod_ffi.count("window.begin_step(")))
    check(
        "ffi_record_sites",
        prod_ffi.count(".window.record(") == 1 and prod_ffi.count("record_if_active(") == 1,
        f"{prod_ffi.count('.window.record(')}/{prod_ffi.count('record_if_active(')}",
    )
    check("ffi_begin_step_pure_and_mixed", "begin_step(step_id)" in prod_ffi and "begin_step(self.next_step_id)" in prod_ffi)
    check("admit_constructs_fresh_window", "window: DecodeWindow::default()" in ffi_text)
    park_start = ffi_text.index("struct ParkedSeq {")
    park_end = ffi_text.index("\n}\n", park_start)
    check("parked_seq_stores_no_window", "window" not in ffi_text[park_start:park_end])
    check("kernel_callback_protocol_failure", "if (callback(context,&event)) status = HM_ENGINE_E_PROTOCOL;" in kernels_text)
    check("kernel_callback_only_before_error", "if (!engine.cfg.rank && callback && status == HM_ENGINE_OK)" in kernels_text)
    check("scheduler_last_ok_in_begin", "last_ok.checked_add(1)" in sch_text)
    check("scheduler_record_sets_last_ok", "self.last_ok = self.step;" in sch_text)
    check("scheduler_record_if_active_still_gated", "if self.step == step {" in sch_text)
    return out


def build_variant(name, patches):
    work = HERE / "tmp" / name
    if work.exists():
        shutil.rmtree(work)
    src = work / "src"
    src.mkdir(parents=True)
    tdir = work / "tmp"
    tdir.mkdir()
    for f in ("ffi.rs", "scheduler.rs"):
        shutil.copyfile(STOCK / f, src / f)
    for patch in patches:
        p = subprocess.run(["patch", "-p1", "-F0"], input=patch.read_bytes(), cwd=work, capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(f"patch failed for {name}: {p.stdout.decode()} {p.stderr.decode()}")
    ffi = read(src / "ffi.rs")
    sch = read(src / "scheduler.rs")
    selected = extract(ffi, sch)
    (work / "selected.rs").write_text(selected)
    main = "".join([
        (HERE / "head.rs").read_text(),
        "\n",
        selected,
        "\n",
        (HERE / "engine_worker.rs").read_text(),
        "\n",
        (HERE / "tests.rs").read_text(),
    ])
    (work / "main.rs").write_text(main)
    env = dict(os.environ)
    env["TMPDIR"] = str(tdir)
    build = subprocess.run(
        ["taskset", "-c", "5", "rustc", "--test", "--edition", "2024", "-Dwarnings", "main.rs", "-o", "d88_test"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    (HERE / "logs").mkdir(exist_ok=True)
    (HERE / "logs" / f"{name}.build.log").write_text(build.stdout + build.stderr)
    if build.returncode != 0:
        print(f"BUILD FAILED {name}:\n{build.stdout}{build.stderr}")
        return False, None
    run = subprocess.run(
        ["taskset", "-c", "5", "./d88_test", "--test-threads=1", "--nocapture"],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    (HERE / "logs" / f"{name}.log").write_text(run.stdout + run.stderr)
    print(f"=== {name} exit={run.returncode} ===")
    print(run.stdout)
    if run.stderr:
        print(run.stderr)
    return run.returncode == 0, run


def main():
    variants = sys.argv[1:] or ["b06"]
    ok = True
    for name in variants:
        if name not in PATCHES:
            raise SystemExit(f"unknown variant {name}")
        passed, run = build_variant(name, PATCHES[name])
        if not passed:
            ok = False

    if "b06" in variants:
        work = HERE / "tmp" / "b06" / "src"
        ffi_text = (work / "ffi.rs").read_text()
        sch_text = (work / "scheduler.rs").read_text()
        kernels_text = (REVIEW / "reference-wave8" / "kernels" / "runtime" / "src" / "forward.cpp").read_text()
        try:
            checks = source_checks(ffi_text, sch_text, kernels_text)
        except AssertionError as e:
            print("SOURCE CHECK FAILED:", e)
            ok = False
            checks = []
        (HERE / "logs").mkdir(exist_ok=True)
        (HERE / "logs" / "source_checks.txt").write_text("\n".join(checks) + "\n")
        print("=== source checks ===")
        print("\n".join(checks))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
