#!/usr/bin/env python3
"""Negative-control mutants of the F14 telemetry header.

Each entry replaces one exact snippet of the F14 header with a defective one.
A mutant whose snippet is not found exactly once is reported and skipped, so a
stale or mis-specified mutant can never be used as a passing control.
"""
import os
import sys

SRC, OUT = sys.argv[1], sys.argv[2]
TEXT = open(SRC).read()

MUTANTS = {
    # third summary form emitted without its own bound check
    "m1_unchecked_third_form": [(
        "        if (!fits_split_frame(out)) return false;\n"
        "        buckets_deferred = true;\n"
        "        return true;",
        "        buckets_deferred = true;\n"
        "        return true;")],
    # deferred bucket frames not counted in the summary's detail_chunks
    "m2_unaccounted_deferral": [(
        "                                     include_complete, detail_chunks + kBucketCount, true, true);",
        "                                     include_complete, detail_chunks, true, true);")],
    # an unrepresentable summary reported as success, nothing in the ledger
    "m3_silent_success_on_unrepresentable": [(
        "        if (!summary_fits) {\n"
        "            sink.note_unbuilt_drop();\n"
        "            ++split.summary_missing;\n"
        "        } else {",
        "        if (!summary_fits) {\n"
        "            summary_ok = true;\n"
        "        } else {")],
    # summary says buckets moved to detail, but no bucket frame is written
    "m4_deferred_buckets_omitted": [(
        "        if (buckets_deferred) {\n"
        "            for (uint32_t b = 0; b < kBucketCount; ++b) {",
        "        if (false) {\n"
        "            for (uint32_t b = 0; b < kBucketCount; ++b) {")],
    # detail frames no longer bound-checked
    "m5_detail_gate_removed": [(
        "            ++detail_attempted;\n"
        "            if (!fits_split_frame(b)) {",
        "            ++detail_attempted;\n"
        "            if (b.overflow) {")],
    # terminator frame no longer bound-checked
    "m6_end_gate_removed": [(
        "        bool end_ok = false;\n"
        "        if (!fits_split_frame(work_buf)) {",
        "        bool end_ok = false;\n"
        "        if (work_buf.overflow) {")],
    # the reported F13 defect: compact re-render with no second bound check
    "m7_no_second_bound_check": [(
        "        if (fits_split_frame(out)) return true;\n"
        "        out.clear();\n"
        "        write_aggregate_summary_form(out, aggregate_id, engine_steps, event, complete,\n"
        "                                     include_complete, detail_chunks + kBucketCount, true, true);\n"
        "        if (!fits_split_frame(out)) return false;\n"
        "        buckets_deferred = true;\n"
        "        return true;",
        "        buckets_deferred = false;\n"
        "        return true;")],
}


def main() -> int:
    for name, edits in MUTANTS.items():
        body = TEXT
        ok = True
        for old, new in edits:
            if body.count(old) != 1:
                ok = False
                break
            body = body.replace(old, new)
        if not ok:
            print("MUTANT_NOT_APPLIED %s" % name)
            continue
        d = os.path.join(OUT, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "spec_telemetry.hpp"), "w") as fh:
            fh.write(body)
        print("mutant %s ready" % name)
    return 0


if __name__ == "__main__":
    sys.exit(main())