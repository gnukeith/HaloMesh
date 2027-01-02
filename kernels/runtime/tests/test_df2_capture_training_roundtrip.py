#!/usr/bin/env python3
"""Test-only C++/Python DF2TRC2 real-size native-capture -> training-iterator roundtrip.

The C++ emitter uses production CaptureSession/commit/export/flush logic to create
deterministic, real-dimension (V=129280, H=5120, KV=512, teacher_k=64) matched
multisequence teacher traces marked HM_DF2_SESSION_SYNTHETIC. No real model, data,
teacher, or device is accessed. The synthetic provenance is never removed, and
real-mode loading/training paths reject these fixtures.

Usage:
    python3 -B test_df2_capture_training_roundtrip.py <path-to-test_df2_capture>
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from haloflash2 import trace_df2trc2 as t2  # noqa: E402


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_emitter(binary: Path, out_dir: Path) -> None:
    subprocess.run(
        [str(binary), "--emit-roundtrip-fixtures", str(out_dir)],
        check=True,
        timeout=60,
    )


def run_cpp_roundtrip(binary: Path, in_path: Path, out_path: Path, allow_synthetic: bool) -> int:
    proc = subprocess.run(
        [str(binary), "--roundtrip", str(in_path), str(out_path), "1" if allow_synthetic else "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
    )
    return proc.returncode


def _write_real_flag(src: Path, dst: Path, *, synthetic: bool = False) -> None:
    """Test-only raw provenance flip with checksum repair for parser boundary tests."""
    raw = bytearray(src.read_bytes())
    (magic, version, flags, n, prompt, teacher_k, n_taps, n_stages, reserved,
     target, tokenizer, _check) = t2.HEADER_V2.unpack_from(raw)
    require(magic == t2.MAGIC_V2 and version == 2 and reserved == 0,
            "bad DF2TRC2 header in parser boundary fixture")
    new_flags = flags | t2.FLAG_SYNTHETIC if synthetic else flags & ~t2.FLAG_SYNTHETIC
    struct.pack_into("<I", raw, 12, new_flags)
    raw[104:136] = hashlib.sha256(bytes(raw[:104]) + bytes(raw[136:])).digest()
    dst.write_bytes(bytes(raw))


def _tamper_eos_before_final(src: Path, dst: Path, prompt: int) -> None:
    """Test-only move an EOS token into completion before the final token."""
    raw = bytearray(src.read_bytes())
    struct.pack_into("<i", raw, t2.HEADER_V2.size + prompt * 4, t2.EOS_ID)
    raw[104:136] = hashlib.sha256(bytes(raw[:104]) + bytes(raw[136:])).digest()
    dst.write_bytes(bytes(raw))


def _tamper_final_non_eos(src: Path, dst: Path) -> None:
    """Test-only replace final EOS with a non-EOS token (max-length truncation shape)."""
    raw = bytearray(src.read_bytes())
    n = struct.unpack_from("<I", raw, 16)[0]
    struct.pack_into("<i", raw, t2.HEADER_V2.size + (n - 1) * 4, 4242)
    raw[104:136] = hashlib.sha256(bytes(raw[:104]) + bytes(raw[136:])).digest()
    dst.write_bytes(bytes(raw))


def iter_training_slices(
    traces: list[t2.Trace2Data],
    *,
    k_slots: int,
    stride: int,
    epoch: int,
    partial_tail_policy: str = "skip_and_report",
) -> list[tuple[int, int, dict]]:
    """Offline schedule + slice iterator matching trainer._make_epoch_schedule/_collate_microbatch.

    Uses the exact supplied primitives build_anchors/Trace2Data.training_slice. The PyTorch
    trainer module itself is imported only when PyTorch is installed (optional parity check).
    """
    items: list[tuple[int, int]] = []
    for idx, trace in enumerate(traces):
        if trace.split != "train":
            raise ValueError(f"training iterator received non-train trace {trace.split!r}")
        grid, _ = t2.build_anchors(
            trace.prompt,
            trace.seq_len,
            k_slots,
            stride,
            partial_tail_policy=partial_tail_policy,
            offset=epoch % stride,
        )
        items.extend((idx, anchor) for anchor in grid)
    out: list[tuple[int, int, dict]] = []
    for idx, anchor in items:
        sl = traces[idx].training_slice(anchor, k_slots, require_captured=True)
        out.append((idx, anchor, sl))
    return out


def test_roundtrip_and_iterator(binary: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="hm_df2_roundtrip_") as td:
        d1 = Path(td) / "emit1"
        d2 = Path(td) / "emit2"
        d1.mkdir(mode=0o700)
        d2.mkdir(mode=0o700)
        run_emitter(binary, d1)
        run_emitter(binary, d2)

        fx_doc = json.loads((d1 / "fixtures.json").read_text(encoding="utf-8"))
        require(fx_doc["test_fixture"] is True and fx_doc["synthetic"] is True,
                "fixtures must be explicitly marked test/synthetic")
        require(fx_doc["teacher_k"] == 64 and fx_doc["vocab_size"] == t2.TARGET_VOCAB_SIZE and
                fx_doc["hidden_size"] == t2.TARGET_HIDDEN_SIZE and
                fx_doc["kv_shared_dim"] == t2.KV_SHARED_DIM and
                fx_doc["k_window"] == t2.K_WINDOW and
                fx_doc["k_index_topk"] == t2.K_INDEX_TOPK,
                "fixture metadata is not real-size")
        require(len(fx_doc["sequences"]) >= 2, "need matched multisequence capture")

        traces: list[t2.Trace2Data] = []
        records: list[t2.Trace2Record] = []
        expected_by_name: dict[str, dict] = {}
        for seq in fx_doc["sequences"]:
            name = seq["name"]
            expected_by_name[name] = seq
            p1 = d1 / seq["file"]
            p2 = d2 / seq["file"]
            b1 = p1.read_bytes()
            b2 = p2.read_bytes()
            require(b1 == b2, f"{name}: non-deterministic capture bytes")
            require(t2.sha256_bytes(b1) == seq["sha256"], f"{name}: fixture sha mismatch")

            trace = t2.read_df2trc2_trace(
                p1,
                expected_sha=seq["sha256"],
                split="train",
                category="chat",
                trace_id=name,
                allow_synthetic=True,
            )
            require(trace.synthetic is True, f"{name}: synthetic provenance lost")
            require(trace.teacher_k == 64, f"{name}: teacher_k != 64")
            require(trace.prompt == int(seq["prompt"]), f"{name}: prompt mismatch")
            want_tokens = np.asarray(seq["tokens"], dtype=np.int64)
            require(np.array_equal(trace.tokens, want_tokens), f"{name}: token mismatch")
            require(int(trace.tokens[-1]) == t2.EOS_ID, f"{name}: sequence must end in EOS")
            require(not bool(np.any(trace.tokens[:-1] == t2.EOS_ID)),
                    f"{name}: EOS appears before final token")
            # Greedy replay alignment is enforced separately because synthetic traces skip it.
            require(np.array_equal(
                trace.teacher_ids[trace.prompt - 1 : -1, 0], trace.tokens[trace.prompt :]
            ), f"{name}: teacher top-1 replay misaligned with future token")

            # Real training/load paths must reject explicitly synthetic fixtures.
            rejected = False
            try:
                t2.read_df2trc2_trace(p1, expected_sha=seq["sha256"], split="train",
                                      allow_synthetic=False)
            except ValueError as exc:
                rejected = "synthetic trace forbidden in real mode" in str(exc)
            require(rejected, f"{name}: synthetic trace accepted by real loader")

            # Sealed test split and wrong-split records must fail closed.
            for bad_split in ("test",):
                bad = False
                try:
                    t2.read_df2trc2_trace(p1, split=bad_split, allow_synthetic=True)
                except ValueError:
                    bad = True
                require(bad, f"{name}: split={bad_split} accepted")
            rec = t2.Trace2Record(
                path=p1,
                sha=seq["sha256"],
                prompt=int(seq["prompt"]),
                length=trace.seq_len,
                category="chat",
                split="train",
                trace_id=name,
            )
            records.append(rec)
            bad_record = False
            try:
                rec.load(allow_synthetic=False)
            except ValueError:
                bad_record = True
            require(bad_record, f"{name}: Trace2Record real load accepted synthetic fixture")
            test_rec = t2.Trace2Record(
                path=p1, sha=seq["sha256"], prompt=int(seq["prompt"]), length=trace.seq_len,
                category="chat", split="test", trace_id=name + "_sealed")
            test_rejected = False
            try:
                test_rec.load(allow_synthetic=True)
            except ValueError:
                test_rejected = True
            require(test_rejected, f"{name}: sealed test Trace2Record loaded")

            # Python write -> C++ read/write byte-identical roundtrip.
            py_path = Path(td) / f"{name}.py.teacher.df2trc2"
            t2.write_df2trc2_trace(py_path, trace)
            require(py_path.read_bytes() == b1, f"{name}: Python codec bytes differ from C++")
            cpp_rt = Path(td) / f"{name}.cpp.teacher.df2trc2"
            require(run_cpp_roundtrip(binary, py_path, cpp_rt, True) == 0,
                    f"{name}: C++ roundtrip failed")
            require(cpp_rt.read_bytes() == b1, f"{name}: C++ roundtrip bytes differ")
            cpp_bad = Path(td) / f"{name}.bad.teacher.df2trc2"
            require(run_cpp_roundtrip(binary, py_path, cpp_bad, False) != 0,
                    f"{name}: C++ real-mode roundtrip accepted synthetic fixture")
            require(not cpp_bad.exists(), f"{name}: failed real-mode roundtrip left output")
            traces.append(trace)

        # Matching C++/Python EOS parser boundaries on real-size structural fixtures.
        seq0 = fx_doc["sequences"][0]
        fx0 = d1 / seq0["file"]
        eos_real = Path(td) / "eos_final.real.teacher.df2trc2"
        _write_real_flag(fx0, eos_real, synthetic=False)
        real_eos_trace = t2.read_df2trc2_trace(
            eos_real, split="train", allow_synthetic=False)
        require(real_eos_trace.synthetic is False and
                int(real_eos_trace.tokens[-1]) == t2.EOS_ID and
                real_eos_trace.teacher_k == 64,
                "real final-EOS structural fixture not admitted")
        eos_real_rt = Path(td) / "eos_final.real.rt.teacher.df2trc2"
        require(run_cpp_roundtrip(binary, eos_real, eos_real_rt, False) == 0,
                "C++ parser rejected real final-EOS structural fixture")

        for real_flag in (False, True):
            mid_path = Path(td) / f"eos_mid_{int(real_flag)}.teacher.df2trc2"
            _tamper_eos_before_final(fx0, mid_path, int(seq0["prompt"]))
            if real_flag:
                _write_real_flag(mid_path, mid_path, synthetic=False)
            python_rejected = False
            try:
                t2.read_df2trc2_trace(mid_path, split="train", allow_synthetic=not real_flag)
            except ValueError as exc:
                python_rejected = "trajectory extends after EOS" in str(exc)
            require(python_rejected, f"Python accepted pre-final EOS (real={real_flag})")
            cpp_out = Path(td) / f"eos_mid_{int(real_flag)}.cpp.teacher.df2trc2"
            require(run_cpp_roundtrip(binary, mid_path, cpp_out, not real_flag) != 0,
                    f"C++ accepted pre-final EOS (real={real_flag})")
            require(not cpp_out.exists(), "rejected EOS tamper published output")

        truncated = Path(td) / "truncated_synthetic.teacher.df2trc2"
        _tamper_final_non_eos(fx0, truncated)
        trunc_trace = t2.read_df2trc2_trace(truncated, split="train", allow_synthetic=True)
        require(int(trunc_trace.tokens[-1]) != t2.EOS_ID,
                "truncation fixture unexpectedly ends in EOS")
        trunc_rt = Path(td) / "truncated_synthetic.rt.teacher.df2trc2"
        require(run_cpp_roundtrip(binary, truncated, trunc_rt, True) == 0,
                "C++ parser rejected non-EOS truncated synthetic trace")

        # Python full-dim real-mode teacher_k admission matches C++ >=64 boundary.
        for tk in (32, 63, 64):
            syn_path = Path(td) / f"teacher_k{tk}.synthetic.teacher.df2trc2"
            real_path = Path(td) / f"teacher_k{tk}.real.teacher.df2trc2"
            syn_trace = t2.make_synthetic_df2trc2_trace(
                seed=700 + tk, prompt=8, generated=12, teacher_k=tk)
            t2.write_df2trc2_trace(syn_path, syn_trace)
            _write_real_flag(syn_path, real_path, synthetic=False)
            if tk < 64:
                py_rejected = False
                try:
                    t2.read_df2trc2_trace(real_path, split="train", allow_synthetic=False)
                except t2.MissingRealFeaturesError as exc:
                    py_rejected = "teacher_k >= 64" in str(exc)
                require(py_rejected, f"Python real parser accepted teacher_k={tk}")
                cpp_out = Path(td) / f"teacher_k{tk}.real.rt.teacher.df2trc2"
                require(run_cpp_roundtrip(binary, real_path, cpp_out, False) != 0,
                        f"C++ real parser accepted teacher_k={tk}")
                require(not cpp_out.exists(), "rejected teacher_k=32/63 published output")
            else:
                real_trace = t2.read_df2trc2_trace(
                    real_path, split="train", allow_synthetic=False)
                require(real_trace.teacher_k == 64 and real_trace.synthetic is False,
                        "Python real parser rejected teacher_k=64")
                cpp_out = Path(td) / "teacher_k64.real.rt.teacher.df2trc2"
                require(run_cpp_roundtrip(binary, real_path, cpp_out, False) == 0,
                        "C++ real parser rejected teacher_k=64")

        # Matched multisequence: same real dimensions and teacher_k, distinct prompts/tokens.
        require(len({t.prompt for t in traces}) >= 2, "expected distinct prompt offsets")
        require(all(t.hidden_size == t2.TARGET_HIDDEN_SIZE and t.vocab_size == t2.TARGET_VOCAB_SIZE
                    and t.teacher_k == 64 for t in traces), "unmatched dimensions")

        # Training iterator path: build_anchors + training_slice, label offsets and EOS.
        k_slots = 15
        stride = 2
        for epoch in range(stride):
            items = iter_training_slices(traces, k_slots=k_slots, stride=stride, epoch=epoch)
            require(len(items) > 0, "empty training iterator")
            for idx, anchor, sl in items:
                tr = traces[idx]
                exp = expected_by_name[tr.trace_id]
                want = np.asarray(exp["tokens"], dtype=np.int64)
                n = tr.seq_len
                avail = n - 1 - anchor
                require(avail >= k_slots, "full schedule anchor lacks K future tokens")
                require(bool(sl["slot_mask"].all()), "full block slot mask not all true")
                require(int(sl["anchor"]) == anchor and int(sl["anchor_token"]) == int(want[anchor]),
                        "anchor/anchor_token offset mismatch")
                require(tr.causal_hidden_index(anchor) == anchor - tr.prompt,
                        "causal hidden index offset mismatch")
                require(np.array_equal(sl["labels"], want[anchor + 1 : anchor + 1 + k_slots]),
                        f"{tr.trace_id}@{anchor}: label offset mismatch")
                require(np.array_equal(sl["teacher_ids"], tr.teacher_ids[anchor : anchor + k_slots]),
                        f"{tr.trace_id}@{anchor}: teacher id offset mismatch")
                require(np.array_equal(sl["teacher_logp"], tr.teacher_logp[anchor : anchor + k_slots]),
                        f"{tr.trace_id}@{anchor}: teacher logp offset mismatch")
                require(np.array_equal(sl["teacher_ids"][:, 0], sl["labels"]),
                        f"{tr.trace_id}@{anchor}: captured top-1 label shift mismatch")
                require(np.all(np.diff(sl["teacher_logp"][:, :-1], axis=-1) <= 1e-6),
                        "teacher logp not sorted")
                if anchor == t2.build_anchors(tr.prompt, n, k_slots, stride, offset=epoch)[0][-1]:
                    require(int(sl["labels"][-1]) == t2.EOS_ID,
                            f"{tr.trace_id}@{anchor}: final full-block label must be EOS")
                    require(int(sl["teacher_ids"][-1, 0]) == t2.EOS_ID,
                            f"{tr.trace_id}@{anchor}: EOS teacher row missing")
                    require(not bool(np.any(sl["labels"][:-1] == t2.EOS_ID)),
                            "EOS appears before final slot")

            # Ragged partial tail ending in EOS: valid slots only, no post-EOS target.
            k_partial = 22
            grids = t2.build_anchors(
                traces[0].prompt, traces[0].seq_len, k_partial, 4,
                partial_tail_policy="mask", offset=epoch,
            )[0]
            require(grids, "partial-tail grid empty")
            anchor = grids[0]
            partial = traces[0].training_slice(anchor, k_partial, allow_partial=True)
            valid = int(partial["slot_mask"].sum())
            want = np.asarray(expected_by_name[traces[0].trace_id]["tokens"], dtype=np.int64)
            require(valid == traces[0].seq_len - 1 - anchor, "partial valid count mismatch")
            require(np.array_equal(partial["labels"][:valid],
                                   want[anchor + 1 : anchor + 1 + valid]), "partial label offset")
            require(int(partial["labels"][valid - 1]) == t2.EOS_ID, "partial tail must end at EOS")
            require(not bool(np.any(partial["labels"][valid:] != 0)), "masked labels not zero")
            require(bool(np.all(np.isfinite(partial["teacher_logp"]))), "nonfinite padded teacher logp")
            lse = np.logaddexp.reduce(partial["teacher_logp"].astype(np.float64), axis=-1)
            require(bool(np.all(np.abs(lse) < 1e-4)), "padded teacher logp not normalized")
            no_future = False
            try:
                traces[0].training_slice(traces[0].seq_len - 1, k_partial, allow_partial=True)
            except ValueError:
                no_future = True
            require(no_future, "anchor at final EOS token must fail closed")

        # Train-only separation: a validation copy of the same trajectory cannot train.
        val_copy = copy.deepcopy(traces[0])
        val_copy.split = "val"
        val_copy.trace_id = "val_roundtrip_fixture"
        leakage_rejected = False
        try:
            t2.verify_disjoint_traces2([traces[0]], [val_copy])
        except ValueError:
            leakage_rejected = True
        require(leakage_rejected, "train/val leakage was not rejected")
        iterator_rejected = False
        try:
            iter_training_slices([val_copy], k_slots=k_slots, stride=stride, epoch=0)
        except ValueError:
            iterator_rejected = True
        require(iterator_rejected, "training iterator accepted a non-train trace")

        # Genuine A1 trainer iterator parity when torch is available: actual
        # _make_epoch_schedule + _collate_microbatch vs the independently sliced
        # training_slice rows from the native-captured traces.
        try:
            import torch  # type: ignore
        except ModuleNotFoundError as exc:
            if exc.name != "torch":
                raise
            torch = None
        if torch is not None:
            from haloflash2 import trainer as hf_trainer  # type: ignore

            train_cfg = hf_trainer.HaloFlash2TrainConfig(
                partial_tail_policy="skip_and_report",
                teacher_mode="captured_kl_ce",
            )
            schedule, skipped = hf_trainer._make_epoch_schedule(
                traces, 1, k_slots, stride, partial_tail_policy="skip_and_report",
                seed=t2.DEFAULT_SEED, global_shuffle=False, rotate_anchor_phase=False,
            )
            require(skipped == 0, "trainer reported skipped short traces for full grid")
            got_items = iter_training_slices(
                traces, k_slots=k_slots, stride=stride, epoch=0)
            require(set(schedule[0]) == {(idx, anchor) for idx, anchor, _ in got_items},
                    "offline iterator schedule diverges from trainer")
            model_cfg = types.SimpleNamespace(k_slots=k_slots)
            device = torch.device("cpu")
            for start in range(0, len(schedule[0]), 8):
                chunk = schedule[0][start : start + 8]
                batch = hf_trainer._collate_microbatch(
                    chunk, traces, model_cfg, train_cfg, device)
                for row, (idx, anchor) in enumerate(chunk):
                    sl = traces[idx].training_slice(anchor, k_slots, require_captured=True)
                    require(int(batch["anchor_token"][row]) == int(sl["anchor_token"]),
                            "trainer collate anchor_token mismatch")
                    require(np.array_equal(batch["labels"][row].numpy(), sl["labels"]),
                            "trainer collate label offset mismatch")
                    require(np.array_equal(batch["slot_mask"][row].numpy(), sl["slot_mask"]),
                            "trainer collate slot_mask mismatch")
                    require(np.array_equal(batch["teacher_ids"][row].numpy(), sl["teacher_ids"]),
                            "trainer collate teacher_ids offset mismatch")
                    require(np.array_equal(batch["teacher_logp"][row].numpy(), sl["teacher_logp"]),
                            "trainer collate teacher_logp offset mismatch")
                    expected_prev = np.concatenate(
                        [np.asarray([sl["anchor_token"]], dtype=np.int64), sl["labels"][:-1]])
                    require(np.array_equal(batch["prev_tokens"][row].numpy(), expected_prev),
                            "trainer collate prev_tokens mismatch")

            # Same parity for the ragged partial-tail mask policy, k_slots > tail.
            k_partial = 22
            partial_cfg = hf_trainer.HaloFlash2TrainConfig(
                partial_tail_policy="mask",
                teacher_mode="captured_kl_ce",
            )
            partial_schedule, _ = hf_trainer._make_epoch_schedule(
                traces, 1, k_partial, 4, partial_tail_policy="mask",
                seed=t2.DEFAULT_SEED, global_shuffle=False, rotate_anchor_phase=False,
            )
            partial_batch = hf_trainer._collate_microbatch(
                partial_schedule[0][:8], traces, types.SimpleNamespace(k_slots=k_partial),
                partial_cfg, device)
            for row, (idx, anchor) in enumerate(partial_schedule[0][:8]):
                sl = traces[idx].training_slice(
                    anchor, k_partial, allow_partial=True, require_captured=True)
                require(np.array_equal(partial_batch["labels"][row].numpy(), sl["labels"]),
                        "partial collate label mismatch")
                require(np.array_equal(partial_batch["slot_mask"][row].numpy(), sl["slot_mask"]),
                        "partial collate slot_mask mismatch")
                require(np.array_equal(partial_batch["teacher_ids"][row].numpy(),
                                       sl["teacher_ids"]),
                        "partial collate teacher_ids mismatch")
                require(np.array_equal(partial_batch["teacher_logp"][row].numpy(),
                                       sl["teacher_logp"]),
                        "partial collate teacher_logp mismatch")
            print("Torch A1 trainer schedule/collate parity passed")

    print("DF2TRC2 native capture Python training-iterator roundtrip passed")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    binary = Path(sys.argv[1]).resolve()
    if not binary.is_file():
        print(f"test_df2_capture binary not found: {binary}", file=sys.stderr)
        return 2
    test_roundtrip_and_iterator(binary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
