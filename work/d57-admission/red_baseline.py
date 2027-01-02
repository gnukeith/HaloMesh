#!/usr/bin/env python3
"""Red-first evidence against review/d46-residency/residency_model.py.

Each check states a corrected invariant. The old D46 model fails all six; the
corrected model in admission_model.py passes the matching green tests in
test_model.py. Run: python3 red_baseline.py (exit 1 expected).
"""
import importlib.util
import os
import sys

ROOT = os.environ.get("D46_RESIDENCY", "/tmp/hm-delivery-study.CoKUaGGX/review/d46-residency")
spec = importlib.util.spec_from_file_location("d46_model", os.path.join(ROOT, "residency_model.py"))
d46 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d46)
CFG = d46.ACTUAL_ARM1


def main() -> int:
    checks = []

    def check(name, fn):
        try:
            fn()
            checks.append((name, "PASS"))
        except AssertionError as exc:
            checks.append((name, f"RED: {exc}"))

    def hybrid_global_cap():
        old = d46.hybrid_extension_bounds(CFG, [1])["max_extensions"][0]
        assert old == 0, f"D46 local hybrid helper allows {old} extra drafts at 576 planned rows (global_room=0)"

    def hybrid_terminal_cap():
        old = d46.hybrid_extension_bounds(CFG, [1], remaining_margin=2)["max_extensions"][0]
        assert old == 0, f"D46 permits {old} extra drafts with remaining output 2 (max drafts 1, k_ds=1)"

    def mixed_occupancy():
        r = d46.effective_draft_caps(CFG, [d46.PredictionSpec("suffix_cp", match_len=10)] * 8,
                                     prefill_rows=512)
        assert len(r["effective"]) <= 7, (
            f"D46 accepts 8 decoders plus 1 prefill (9 requests): {len(r['effective'])} decoders"
        )

    def mixed_budget():
        r = d46.effective_draft_caps(CFG, [d46.PredictionSpec("suffix_cp", match_len=10)] * 8,
                                     prefill_rows=512)
        assert r["budget"] == 57, f"9-request table budget={r['budget']}, should be 7+1 budget 57"

    def http_validation():
        assert d46.first_hard_gate(CFG, 1, 0)["name"] is not None, "old gate accepts max_tokens=0"
        assert d46.first_hard_gate(CFG, 1, 384001)["name"] is not None, "old gate accepts max_tokens=384001"

    def rollback_split():
        s = d46.simulate_decode_pages(409600, 8192, [512] * 8191)
        assert isinstance(s, dict) and s["returned"] == 31488, (
            "old simulator accepts every row and exposes no rejection/rollback acquisition split"
        )

    for name, fn in [
        ("hybrid_global_row_cap", hybrid_global_cap),
        ("hybrid_terminal_cap", hybrid_terminal_cap),
        ("mixed_7_plus_1_occupancy", mixed_occupancy),
        ("mixed_draft_budget_57", mixed_budget),
        ("http_max_tokens_validation", http_validation),
        ("rollback_observations", rollback_split),
    ]:
        check(name, fn)
    for name, result in checks:
        print(f"{name}: {result}")
    failed = sum(result.startswith("RED") for _, result in checks)
    print(f"red checks: {failed}/{len(checks)} failed on D46")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
