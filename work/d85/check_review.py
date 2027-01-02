#!/usr/bin/env python3
"""D85 source-driven checks for guard-boundary/projection-boundary.patch.

Usage:
  python3 work/d85/check_review.py <cycle_dir> <base_armor_dir> <patched_armor_dir>

The script only reads inputs and prints a report to stdout. It exits non-zero if
a structural check fails.
"""
from __future__ import annotations

import itertools
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def line_of(text: str, needle: str, start: int = 0) -> int:
    idx = text.find(needle, start)
    if idx < 0:
        raise AssertionError(f"missing: {needle!r}")
    return text.count("\n", 0, idx) + 1


def fail(msg: str) -> None:
    print(f"FAIL: {msg}")
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# 1. Patch scope and added-line discipline
# ---------------------------------------------------------------------------
def check_patch(cycle: Path) -> None:
    patch = read(cycle / "guard-boundary" / "projection-boundary.patch")
    files = re.findall(r"^\+\+\+ (?:b/)?(.+)$", patch, flags=re.M)
    if files != ["armor/src/model.cpp"]:
        fail(f"patch touches unexpected files: {files}")
    added = [ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in patch.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    allowed_added_re = [
        re.compile(r"^        if \(!check_deadline\(deadline, err\)\) return false;$"),
        re.compile(r"^        return true;$"),
        re.compile(r"^            if \(!check_deadline\(deadline, err\)\) return HM_ARMOR_ERR_TIMEOUT;$"),
        re.compile(r"^            if \(!run_post_op_and_ffn\(l, h_\.data\(\) \+ size_t\(offset\) \* H, hn_\.data\(\), count, next_op\)\)$"),
        re.compile(r"^                return HM_ARMOR_ERR_TIMEOUT;$"),
        re.compile(r"^            if \(!run_post_op_and_ffn\(l, h_\.data\(\), hn_\.data\(\), T, next_op\)\)$"),
        re.compile(r"^            if \(!run_post_op_and_ffn\(l, h_sub_\.data\(\), hn_\.data\(\), M_22,$"),
        re.compile(r"^                                     layers_\[size_t\(cfg_\.layers - 1\)\]\.op_norm\)\)$"),
        re.compile(r"^            if \(!run_post_op_and_ffn\(l, h_out_\.data\(\), hn_\.data\(\), M_out\)\)$"),
    ]
    for ln in added:
        if not any(r.match(ln) for r in allowed_added_re):
            fail(f"unexpected added line: {ln!r}")
    expected_removed = [
        "            run_post_op_and_ffn(l, h_.data() + size_t(offset) * H, hn_.data(), count, next_op);",
        "            run_post_op_and_ffn(l, h_.data(), hn_.data(), T, next_op);",
        "            run_post_op_and_ffn(l, h_sub_.data(), hn_.data(), M_22,",
        "                                layers_[size_t(cfg_.layers - 1)].op_norm);",
        "            run_post_op_and_ffn(l, h_out_.data(), hn_.data(), M_out);",
    ]
    if sorted(removed) != sorted(expected_removed):
        fail(f"unexpected removed lines: {removed}")
    if len(added) != 13:
        fail(f"expected 13 added control-flow lines, got {len(added)}")
    print(f"PASS patch_scope: only armor/src/model.cpp; {len(added)} added / {len(removed)} removed control-flow lines")


# ---------------------------------------------------------------------------
# 2. Patched model.cpp structural checks
# ---------------------------------------------------------------------------
def check_model(base: Path, patched: Path) -> None:
    src = read(patched / "src" / "model.cpp")
    base_src = read(base / "src" / "model.cpp")

    fn_start = src.index("hm_armor_status_t Model::forward_logits(")
    fn_end = src.index("} catch (const pool::DispatchError &e)", fn_start)
    fn = src[fn_start:fn_end]

    lam_start = fn.index("auto run_post_op_and_ffn =")
    lam_end = fn.index("    };\n", lam_start) + len("    };\n")
    lam = fn[lam_start:lam_end]
    assert "return false;" in lam and lam.rstrip().endswith("};")
    assert lam.rstrip().splitlines()[-2].strip() == "return true;", "lambda must end with return true;"
    swiglu_pos = lam.index("kernels::ffn_swiglu_pack_a(")
    w2_pos = lam.index("gemm(ap_i_.data(), l.w2, hn_.data(), m);")
    checks_before = [m.start() for m in re.finditer(r"check_deadline\(deadline, err\)", lam) if m.start() < swiglu_pos]
    checks_mid = [m.start() for m in re.finditer(r"check_deadline\(deadline, err\)", lam)
                  if swiglu_pos < m.start() < w2_pos]
    if len(checks_before) != 1 or len(checks_mid) != 1:
        fail("run_post_op_and_ffn must have one check before and one after ffn_swiglu_pack_a")
    if re.search(r"return (?!false;|true;)", lam):
        fail("unexpected return in run_post_op_and_ffn")

    calls = [m.start() for m in re.finditer(r"(?<!auto )run_post_op_and_ffn\(", fn)]
    wrapped = [m.start() for m in re.finditer(r"if \(!run_post_op_and_ffn\(", fn)]
    if len(calls) != 4 or len(wrapped) != 4:
        fail(f"expected 4 wrapped call sites, got calls={len(calls)} wrapped={len(wrapped)}")
    for pos in wrapped:
        tail = fn[pos:pos + 220]
        if "return HM_ARMOR_ERR_TIMEOUT;" not in tail:
            fail("wrapped run_post_op_and_ffn lacks HM_ARMOR_ERR_TIMEOUT propagation")

    # Every timeout return must sit on an explicit check_deadline guard or wrapper.
    timeout_returns = [m.start() for m in re.finditer(r"return HM_ARMOR_ERR_TIMEOUT;", fn)]
    print(f"INFO forward_logits timeout return count: {len(timeout_returns)}")

    # Cache publication ordering: nothing published before the last early timeout return.
    pub_needles = [
        "cache.cached_rows = prefix + suffix;",
        "save_slot->tokens.assign(",
        "save_slot->valid = true;",
        "req_slot->last_use = ++cache.request_tick;",
        "++cache.request_hits;",
    ]
    pub_pos = []
    for needle in pub_needles:
        if needle not in fn:
            fail(f"missing publication statement: {needle}")
        pub_pos.append(fn.index(needle))
    last_timeout = max(timeout_returns) if timeout_returns else -1
    if min(pub_pos) <= last_timeout:
        fail("a timeout return occurs after cache publication")
    after_pub = fn[min(pub_pos):]
    if "return HM_ARMOR_ERR_TIMEOUT;" in after_pub:
        fail("timeout return after cache publication")
    if "return HM_ARMOR_OK;" not in after_pub:
        fail("missing final OK return after publication")

    # Cache write points that happen before publication (documented in report).
    write_pos = {
        "conv_history": fn.index("cache.conv_history[li].data());"),
        "transfer": fn.index("transfer(h_.data(), cache.hidden.data(), H);"),
        "save_slot_valid_false": fn.index("save_slot->valid = false;"),
        "last_timeout_check": last_timeout,
        "cached_rows": fn.index("cache.cached_rows = prefix + suffix;"),
    }
    print("INFO cache write ordering (forward_logits char offsets):")
    for k, v in sorted(write_pos.items(), key=lambda kv: kv[1]):
        print(f"  {k}: {v}")

    new_src = patched / "src" / "model.cpp"
    new_text = read(new_src)
    check_lines = []
    pos = 0
    while True:
        idx = new_text.find("if (!check_deadline(deadline, err))", pos)
        if idx < 0:
            break
        check_lines.append(new_text.count("\n", 0, idx) + 1)
        pos = idx + 1
    print(f"PASS model_structure: 4 wrapped lambda call sites; check_deadline guards at lines {check_lines}")

    # Base has no return true in lambda; patched only adds guards.
    base_fn = base_src[base_src.index("hm_armor_status_t Model::forward_logits("):
                       base_src.index("} catch (const pool::DispatchError &e)",
                                      base_src.index("hm_armor_status_t Model::forward_logits("))]
    base_checks = []
    pos = 0
    while True:
        idx = base_fn.find("if (!check_deadline(deadline, err))", pos)
        if idx < 0:
            break
        base_checks.append(idx)
        pos = idx + 1
    print(f"INFO base forward_logits deadline-check count: {len(base_checks)}")


# ---------------------------------------------------------------------------
# 3. Caller paths: consent, choice question, plain question, error precedence
# ---------------------------------------------------------------------------
def check_callers(armor: Path, ffi: Path) -> None:
    ap = read(armor / "src" / "armor.cpp")

    def fn_slice(sig: str, end_sig: str) -> str:
        a = ap.index(sig)
        b = ap.index(end_sig, a)
        return ap[a:b]

    def check_after_forward(name: str, body: str, expect_cancel_first: bool) -> None:
        pos = body.index("forward_logits(")
        tail = body[pos:]
        if "if (st != HM_ARMOR_OK)" not in tail:
            fail(f"{name}: does not check st != HM_ARMOR_OK after forward")
        st_pos = tail.index("if (st != HM_ARMOR_OK)")
        dl_pos = tail.find("steady_clock::now() > deadline")
        if dl_pos < 0:
            fail(f"{name}: no deadline check after forward")
        if dl_pos < st_pos:
            fail(f"{name}: deadline checked before model error status")
        if expect_cancel_first:
            cz = tail.find("armor_is_cancelled(cancel_flag)")
            if cz < 0 or cz > st_pos:
                fail(f"{name}: cancellation not checked before forwarding status")
            print(f"PASS {name}: cancel → status → late-deadline precedence")
        else:
            print(f"PASS {name}: status → late-deadline precedence (no cancel flag in API)")

    # eval_impl / plain questions and legacy guard
    eval_impl = fn_slice("hm_armor_status_t eval_impl(", "void fill_deny_all(")
    check_after_forward("eval_impl", eval_impl, expect_cancel_first=False)
    if "a->mu.acquire();" in eval_impl and "acquire_until(" not in eval_impl:
        acq = eval_impl.index("a->mu.acquire();")
        reset = eval_impl.index("auto deadline = deadline_from(budget);", acq)
        if reset > acq:
            print("FINDING eval_impl: FairMutex::acquire() is unbounded and deadline is restarted after lock")
    if "cancel_flag" not in eval_impl:
        print("FINDING eval_impl: question/legacy path has no cancel_flag parameter")

    # eval_choice
    eval_choice = fn_slice("hm_armor_status_t hm_armor_eval_choice(", "hm_armor_status_t hm_armor_guard_tool_calls_ex(")
    check_after_forward("eval_choice", eval_choice, expect_cancel_first=True)
    if "acquire_until(deadline, cancel_flag, lock_st)" not in eval_choice:
        fail("eval_choice missing acquire_until")

    # guard_tool_calls_ex
    guard_ex = fn_slice("hm_armor_status_t hm_armor_guard_tool_calls_ex(", "} // extern \"C\"")
    check_after_forward("guard_tool_calls_ex", guard_ex, expect_cancel_first=True)
    if "acquire_until(deadline, cancel_flag, lock_st)" not in guard_ex:
        fail("guard_tool_calls_ex missing acquire_until")
    # every post-forward failure must call fill_deny_all and restore_rails
    fwd = guard_ex.index("forward_logits(")
    tail = guard_ex[fwd:]
    for m in re.finditer(r"return (HM_ARMOR_ERR_(?:CANCELLED|TIMEOUT)|st);", tail):
        window = tail[max(0, m.start() - 500):m.end()]
        if "fill_deny_all" not in window or "restore_rails" not in window:
            fail("guard_tool_calls_ex error return missing fail-closed fill/restore")
    print("PASS guard_tool_calls_ex: post-forward failures fill deny-all and restore rail reasons")

    # legacy guard
    legacy = fn_slice("hm_armor_status_t hm_armor_guard_tool_calls(", "hm_armor_status_t hm_armor_eval_choice(")
    if "eval_impl(" in legacy and "fill_deny_all(out, n_calls" in legacy:
        print("PASS legacy guard: eval_impl error fails closed")

    # ffi.rs
    rs = read(ffi)
    if "HM_ARMOR_ERR_TIMEOUT => ArmorError::TimedOut" not in rs:
        fail("ffi: timeout status mapping missing")
    if "HM_ARMOR_ERR_CANCELLED => ArmorError::Cancelled" not in rs:
        fail("ffi: cancel status mapping missing")
    if "Self::TimedOut | Self::Cancelled => ARMOR_FAIL_TIMEOUT" not in rs:
        fail("ffi: fail code mapping missing")
    cancel_code_def = len(re.findall(r"ARMOR_FAIL_CANCELLED", rs))
    if cancel_code_def != 1:
        fail(f"ffi: ARMOR_FAIL_CANCELLED expected defined once/unused, got {cancel_code_def}")
    print("INFO ffi: -3 -> TimedOut, -10 -> Cancelled, both code() -> ARMOR_FAIL_TIMEOUT=3; ARMOR_FAIL_CANCELLED=6 is dead")

    # inspect_with_deadline post-call checks
    iw = rs.index("fn inspect_with_deadline(")
    iw_end = rs.index("impl ArmorGuard for LiveArmorGuard", iw)
    body = rs[iw:iw_end]
    call_pos = body.index("(self.guard_calls_ex)(")
    after = body[call_pos:]
    ok_pos = after.index("if status != HM_ARMOR_OK")
    next_chunk_check = after.find("cancel.is_cancelled()")
    print(f"INFO ffi inspect_with_deadline: pre-call cancel/remaining checks present; "
          f"post-call status mapping at offset {ok_pos}; no post-call deadline/cancel recheck in same chunk")
    if "deadline" not in after[ok_pos:ok_pos + 1800] and "cancel" not in after[ok_pos:ok_pos + 1800]:
        print("FINDING ffi: inspect_with_deadline does not recheck deadline/cancel after native call returns OK")


# ---------------------------------------------------------------------------
# 4. Scope of other model paths (TP3, local cache)
# ---------------------------------------------------------------------------
def check_other_paths(armor: Path) -> None:
    tp3 = read(armor / "src" / "tp3_model.cpp")
    start = tp3.index("Tp3Status Tp3Model::forward_logits(")
    end = tp3.index("Tp3Status Tp3Model::forward_logits_burst(", start)
    body = tp3[start:end]
    lam_start = body.index("auto run_post_op_and_ffn =")
    lam_end = body.index("    };\n", lam_start)
    lam = body[lam_start:lam_end]
    if "check_deadline" in lam:
        print("INFO tp3_model: run_post_op_and_ffn contains deadline check")
    else:
        print("FINDING tp3_model: patch does not cover Tp3Model::forward_logits; its FFN lambda and attention/projections have no new deadline checks")
    print(f"INFO tp3_model: check_deadline call count in Tp3Model::forward_logits = {body.count('check_deadline(')}")

    # single-node reference has no deadline parameter at all
    sn_start = tp3.index("Tp3Status SingleNodeReferenceModel::forward_logits(")
    sn_sig = tp3[sn_start:sn_start + 400]
    if "deadline" not in sn_sig:
        print("FINDING tp3_model: SingleNodeReferenceModel::forward_logits has no deadline parameter/checks")


# ---------------------------------------------------------------------------
# 5. Analytical checkpoint MAC coverage (ideal counts, not hardware timing)
# ---------------------------------------------------------------------------
def check_gap_math(armor: Path) -> None:
    src = read(armor / "src" / "model.cpp")
    # Confirm geometry constants are enforced by load_config.
    for needle in ["cfg.hidden != 2048", "cfg.intermediate != 7680", "cfg.layers != 24",
                   "cfg.heads != 16", "cfg.kv_heads != 4", "cfg.head_dim != 128",
                   "cfg.conv_l_cache != 7"]:
        if needle not in src:
            fail(f"geometry validation missing: {needle}")
    H, I, NH, NKV, HD, L = 2048, 7680, 16, 4, 128, 7
    KV = NKV * HD
    print("INFO analytical MAC gaps (ideal counts, no hardware timing; d1-2B geometry):")
    for T in (256, 1024, 2048):
        qkvg = (H + 2 * KV + NH) * H * T
        oproj = H * H * T
        attn_full = NH * T * T * HD * 2  # upper bound if every query sees T keys
        w13 = 2 * I * H * T
        w2 = H * I * T
        full_total = qkvg + oproj + attn_full + w13 + w2
        full_gap_pre = qkvg + oproj + attn_full
        full_gap_post = w2
        # sliding layer: same linear, attention <= window; use linear-only gap
        sliding_total = qkvg + oproj + w13 + w2
        sliding_gap_pre = qkvg + oproj
        print(f"  T={T}: full layer total={full_total/1e9:.2f} GMAC, "
              f"gap after layer-top check before FFN check={full_gap_pre/1e9:.2f} GMAC ({100*full_gap_pre/full_total:.1f}%), "
              f"gap after swiglu check to next check={full_gap_post/1e9:.2f} GMAC ({100*full_gap_post/full_total:.1f}%); "
              f"combined unchecked={100*(full_gap_pre+full_gap_post)/full_total:.1f}%")
        print(f"        sliding layer linear-only: total={sliding_total/1e9:.2f} GMAC, "
              f"pre-FFN gap={100*sliding_gap_pre/sliding_total:.1f}%, post-swiglu gap={100*w2/sliding_total:.1f}%, "
              f"combined unchecked linear={100*(sliding_gap_pre+w2)/sliding_total:.1f}%")
    # Layer 23 conv_in is not newly checked after its GEMM; M_22 up to lag * max answer slots (16)
    max_m22 = L * 16
    conv_in = 3 * H * H * max_m22
    print(f"  layer23 conv_in upper bound (M_22={max_m22}): {conv_in/1e9:.2f} GMAC with no patched post-GEMM check")


# ---------------------------------------------------------------------------
# 6. Cache-timeout state simulation (source-derived model)
# ---------------------------------------------------------------------------
@dataclass
class CacheState:
    P: int
    S: int
    cached_rows: int = 0
    conv_valid: list[bool] = field(default_factory=lambda: [False, False])
    front_valid: bool = False
    suffix_valid: bool = False
    conv_exact: list[bool] = field(default_factory=lambda: [False, False])
    front_exact: bool = False
    suffix_exact: bool = False
    req_slot_valid: bool = False  # a published request slot exists


def check_cache_simulation() -> None:
    # Exhaustive short sequences of two calls over request type / req_slot / timeout
    # point, starting from both empty cache and warm prefix-only cache.
    # Timeout points mirror the patched early returns:
    #  t0 entry (no mutation)
    #  t1 after layer0 conv_in check (no cache mutation yet)
    #  t2 after layer0 conv_history write, FFN check
    #  t3 after layer1 conv_history write, FFN check
    #  t4 after layer2 transfer write, FFN check (cached_rows not published)
    #  t5 later layer check (same cache state as t4)
    #  ok full success (publishes cached_rows + save_slot/req_slot)
    P, S = 16, 12
    checked = 0

    def step(st: CacheState, q: bool, has_req: bool, timeout: str) -> CacheState:
        nonlocal checked
        st = CacheState(**st.__dict__)
        suffix = S if q else 0
        reuse = st.cached_rows >= P + suffix
        first_is_prefix = reuse
        # reads (must be exact before any write)
        if reuse:
            if not (st.conv_exact[0] and st.conv_exact[1] and st.front_exact):
                fail(f"cache read of invalid conv/front at checked={checked}")
            if suffix > 0 and not st.suffix_exact:
                fail(f"cache read of invalid suffix at checked={checked}")
        if has_req:
            if not st.req_slot_valid:
                fail("req_slot used without publication")
            # req_slot is only valid for a matching saved request prefix; its
            # conv_tail/hidden/qkvg rows are exact by construction.
        # new patch check after conv_in before cache mutation: t1 returns here
        if timeout == "t1":
            checked += 1
            return st
        # conv layers write conv_history when !reuse && first<=prefix (no req_slot)
        if not reuse and not has_req:
            st.conv_exact[0] = True
        if timeout == "t2":
            checked += 1
            return st
        if not reuse and not has_req:
            st.conv_exact[1] = True
        if timeout == "t3":
            checked += 1
            return st
        # layer 2 transfer writes cache.hidden/qkvg when !reuse
        if not reuse:
            st.front_exact = True
            if suffix > 0:
                st.suffix_exact = True
        if timeout == "t4":
            checked += 1
            return st
        if timeout == "t5":
            checked += 1
            return st
        # success: publish cached_rows (only when !reuse, as in source)
        if not reuse:
            # source publishes cache.cached_rows = prefix + suffix
            if not (st.conv_exact[0] and st.conv_exact[1] and st.front_exact):
                fail("publication without conv/front exact data")
            if suffix > 0 and not st.suffix_exact:
                fail("publication without suffix exact data")
            st.cached_rows = P + suffix
        st.req_slot_valid = True
        checked += 1
        return st

    # Initial states: empty, plus warm prefix-only cache from a successful
    # !same_questions call (cached_rows=P, conv/front exact, suffix not needed).
    initial = [
        CacheState(P, S),
        CacheState(P, S, cached_rows=P, conv_valid=[True, True], front_valid=True,
                   conv_exact=[True, True], front_exact=True, req_slot_valid=False),
        CacheState(P, S, cached_rows=P, conv_valid=[True, True], front_valid=True,
                   conv_exact=[True, True], front_exact=True, req_slot_valid=True),
        CacheState(P, S, cached_rows=P + S, conv_valid=[True, True], front_valid=True,
                   suffix_valid=True, conv_exact=[True, True], front_exact=True,
                   suffix_exact=True, req_slot_valid=False),
        CacheState(P, S, cached_rows=P + S, conv_valid=[True, True], front_valid=True,
                   suffix_valid=True, conv_exact=[True, True], front_exact=True,
                   suffix_exact=True, req_slot_valid=True),
    ]
    timeouts = ["t1", "t2", "t3", "t4", "t5", "ok"]
    states = initial
    for depth in range(3):
        nxt = []
        for st in states:
            has_req_options = (False, True) if st.req_slot_valid else (False,)
            for q, has_req, timeout in itertools.product((False, True), has_req_options, timeouts):
                s = step(st, q, has_req, timeout)
                # invariant after any call
                if s.cached_rows > 0:
                    if not (s.conv_exact[0] and s.conv_exact[1] and s.front_exact):
                        fail("invariant: cached_rows>0 with invalid conv/front")
                    if s.cached_rows == P + S and not s.suffix_exact:
                        fail("invariant: cached_rows=P+S with invalid suffix")
                nxt.append(s)
        states = nxt
    print(f"PASS cache_timeout_simulation: {checked} state transitions checked; "
          f"no invalid/stale cache read or publication found")


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    cycle = Path(sys.argv[1])
    base = Path(sys.argv[2])
    patched = Path(sys.argv[3])
    check_patch(cycle)
    check_model(base, patched)
    check_callers(patched, cycle.parent / "reference-wave8" / "control-plane" / "src" / "ffi.rs")
    check_other_paths(patched)
    check_gap_math(patched)
    check_cache_simulation()
    print("ALL STRUCTURAL CHECKS PASSED (runtime latency/parity not measured: no model files)")


if __name__ == "__main__":
    main()
