"""Command-line entry points for the matched comparison harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import answer_keys, parity, schema, workloads
from .controller_bridge import Matched20Bridge
from .harness import StudyConfig, default_synthetic_revision, run_study
from .runner import HARNESS_VERSION, NEMOCHONK_PAIRINGS, SamplingConfig, SyntheticRunner


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def cmd_answer_keys_selftest(args) -> int:
    report = answer_keys.self_test_answer_keys()
    if report.get("skipped"):
        if args.json:
            print(json.dumps(report, sort_keys=True))
        else:
            print(f"answer keys self-test: SKIPPED (unavailable: {report.get('reason') or 'sandbox unavailable'})")
        return 0
    ok = bool(report.get("available", True)) and report.get("passed") == report.get("tasks") and bool(report.get("tasks"))
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"answer keys self-test: {'PASS' if ok else 'FAIL'} ({report.get('passed')}/{report.get('tasks')} tasks)")
    return 0 if ok else 1


def cmd_export_schema(args) -> int:
    payload = schema.export_json_schema()
    path = Path(args.path)
    _write_json(path, payload)
    print(json.dumps({"path": str(path), "schema_version": schema.SCHEMA_VERSION, "revision": schema.SCHEMA_DOC_REVISION}, sort_keys=True))
    return 0


def cmd_suite_manifest(args) -> int:
    payload = workloads.suite_manifest()
    path = Path(args.path)
    _write_json(path, payload)
    print(json.dumps({"path": str(path), "suite_sha256": payload["summary"]["suite_sha256"], "tasks": payload["summary"]["tasks"]}, sort_keys=True))
    return 0


def cmd_validate_record(args) -> int:
    path = Path(args.path)
    record = json.loads(path.read_text(encoding="utf-8"))
    schema.validate_record(record)
    print(json.dumps({"valid": True, "pair_id": record["pair_id"], "digest": parity.record_digest(record)}, sort_keys=True))
    return 0


def cmd_bridge_capabilities(args) -> int:
    revision = {
        "manifest_sha256": "0" * 64,
        "runtime_git_tree_id": "0" * 40,
        "runtime_commit": None,
        "base_pin": "0" * 40,
        "base_pin_type": "unknown",
        "diff_sha256": "0" * 64,
        "runtime_tree_sha256": None,
        "overlay": "unrecorded",
    }
    bridge = Matched20Bridge(revision=revision)
    print(json.dumps(bridge.capabilities(), indent=2, sort_keys=True))
    return 0


def _build_synthetic_study_config(args) -> StudyConfig:
    revision = default_synthetic_revision()
    if args.revision_file:
        revision = json.loads(Path(args.revision_file).read_text(encoding="utf-8"))
    if args.target == "nemochonk":
        pairings = tuple(tuple(pair) for pair in NEMOCHONK_PAIRINGS)
    else:
        pairings = (("drafting_off", "suffix_only"),)
        if args.pairing == "suffix-vs-learned":
            pairings = (("suffix_only", "learned_dspine2_b8"),)
        elif args.pairing == "both":
            pairings = (("drafting_off", "suffix_only"), ("suffix_only", "learned_dspine2_b8"))
        elif args.pairing == "off-vs-suffix":
            pairings = (("drafting_off", "suffix_only"),)
        elif args.pairing == "off-vs-learned":
            raise ValueError("drafting_off vs learned_dspine2_b8 changes two settings; not a single-toggle pair")
    common = dict(
        study_id=args.study_id or f"synthetic-{args.sampling}-{args.pairing}",
        revision=revision,
        target=args.target,
        track=args.track,
        author_thread=args.author_thread,
        pairings=pairings,
        workload_ids=tuple(args.workload or ()),
        pair_count=args.pairs,
        warmup=not args.no_warmup,
        sampling_mode=args.sampling,
        instrument_steps=not args.no_steps,
        lane=args.lane,
        streams=args.streams,
        stream_index=args.stream_index,
        resamples=args.resamples,
        synthetic=True,
        identity={"model": f"synthetic-{args.target}", "synthetic": True},
    )
    if args.sampling == "positive_temp":
        spec = parity.pre_register_positive_temp(
            args.test_id or "synthetic-positive-temp",
            args.samples,
            args.sample_seed,
            alpha=args.alpha,
            equivalence_margin=args.margin,
            permutations=args.permutations,
            bootstrap=args.bootstrap,
            temperature=args.temperature,
            top_p=args.top_p,
            sampler="synthetic-categorical",
        )
        common["positive_temp_spec"] = spec
        common["sampling"] = SamplingConfig.positive_temp(
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.sample_seed,
            sampler="synthetic-categorical",
        )
    return StudyConfig(**common)


def cmd_synthetic_study(args) -> int:
    config = _build_synthetic_study_config(args)
    faults = None
    if args.fault:
        faults = json.loads(args.fault)
    runner = SyntheticRunner(faults=faults)
    summary = run_study(config, runner, outdir=Path(args.outdir))
    print(
        json.dumps(
            {
                "outdir": str(args.outdir),
                "record_count": summary["record_count"],
                "warmup_record_count": summary["warmup_record_count"],
                "dimensions": {key: value["status"] for key, value in summary["dimensions"].items()},
                "parity": summary["dimensions"]["parity"]["counts"],
                "all_four_dimensions_present": summary["all_four_dimensions_present"],
            },
            sort_keys=True,
        )
    )
    return 0


def cmd_version(args) -> int:
    print(json.dumps({"harness_version": HARNESS_VERSION, "schema_version": schema.SCHEMA_VERSION, "schema_doc_revision": schema.SCHEMA_DOC_REVISION}, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="matched-harness", description="Matched baseline comparison harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("version")
    p.set_defaults(func=cmd_version)

    p = sub.add_parser("answer-keys-selftest")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_answer_keys_selftest)

    p = sub.add_parser("export-schema")
    p.add_argument("path")
    p.set_defaults(func=cmd_export_schema)

    p = sub.add_parser("suite-manifest")
    p.add_argument("path")
    p.set_defaults(func=cmd_suite_manifest)

    p = sub.add_parser("validate-record")
    p.add_argument("path")
    p.set_defaults(func=cmd_validate_record)

    p = sub.add_parser("bridge-capabilities")
    p.set_defaults(func=cmd_bridge_capabilities)

    p = sub.add_parser("synthetic-study")
    p.add_argument("outdir")
    p.add_argument("--study-id", default=None)
    p.add_argument("--target", default="spellbreak")
    p.add_argument("--track", default="F")
    p.add_argument("--author-thread", default="HALO-12")
    p.add_argument("--pairing", default="off-vs-suffix", choices=["off-vs-suffix", "suffix-vs-learned", "both", "off-vs-learned"])
    p.add_argument("--workload", action="append", default=None)
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--no-steps", action="store_true")
    p.add_argument("--sampling", choices=["greedy", "positive_temp"], default="greedy")
    p.add_argument("--resamples", type=int, default=400)
    p.add_argument("--lane", type=int, default=0)
    p.add_argument("--streams", type=int, default=1)
    p.add_argument("--stream-index", type=int, default=0)
    p.add_argument("--revision-file", default=None)
    p.add_argument("--fault", default=None, help="JSON object of synthetic faults keyed by arm")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--sample-seed", type=int, default=20261231)
    p.add_argument("--test-id", default=None)
    p.add_argument("--alpha", type=float, default=0.01)
    p.add_argument("--margin", type=float, default=0.2)
    p.add_argument("--permutations", type=int, default=400)
    p.add_argument("--bootstrap", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.set_defaults(func=cmd_synthetic_study)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, KeyError, schema.RecordError, FileExistsError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
