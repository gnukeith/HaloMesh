#!/usr/bin/env python3
"""Download and verify TelegramMessenger/TinyASR models from Hugging Face.

Fetches published INT4 language packs (*.tzf.gz), Silero VAD (silero_vad.onnx.gz),
optional spoken language ID (tinylid.bin.gz), and optional paragraph formatter
(tinypar.tpar.gz). Authoritative SHA-256 checksums are fetched from Hugging Face's
models tree LFS metadata and cross-checked against checkpoints/manifest.json; any
missing checksum fails closed. Existing files on disk are re-hashed before skipping
so truncated or modified files are always detected and replaced.

Zero external Python dependencies (standard library only).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

HF_REPO = "TelegramMessenger/TinyASR"
HF_RAW_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
HF_API_MODELS = f"https://huggingface.co/api/models/{HF_REPO}/tree/main/models"
MANIFEST_URL = f"{HF_RAW_BASE}/checkpoints/manifest.json"
DEFAULT_PACKS = ["en-es-it-pt"]
AUX_VAD = "silero_vad.onnx.gz"
AUX_LID = "tinylid.bin.gz"
AUX_PARA = "tinypar.tpar.gz"


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "halomesh-tinyasr-downloader/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def load_authoritative_hashes() -> tuple[dict[str, str], list[str]]:
    """Return (filename_gz -> expected sha256, available pack stems).

    Combines Hugging Face's Git LFS SHA-256 OIDs for every file in `models/`
    with `checkpoints/manifest.json` (`runtime_sha256`), failing closed on any
    mismatch between the two sources.
    """
    tree = json.loads(fetch_bytes(HF_API_MODELS, timeout=60).decode("utf-8"))
    lfs_hashes: dict[str, str] = {}
    packs: list[str] = []
    for item in tree:
        path = item.get("path", "")
        if not path.startswith("models/"):
            continue
        name = path[len("models/") :]
        if name.endswith(".tzf.gz"):
            packs.append(name[: -len(".tzf.gz")])
        lfs = item.get("lfs")
        if isinstance(lfs, dict):
            oid = lfs.get("oid")
            if isinstance(oid, str) and len(oid) == 64:
                lfs_hashes[name] = oid.lower()

    manifest = json.loads(fetch_bytes(MANIFEST_URL, timeout=60).decode("utf-8"))
    for entry in manifest:
        model = entry.get("model")
        runtime_sha = entry.get("runtime_sha256")
        if isinstance(model, str) and isinstance(runtime_sha, str) and len(runtime_sha) == 64:
            runtime_sha = runtime_sha.lower()
            if model in lfs_hashes and lfs_hashes[model] != runtime_sha:
                raise RuntimeError(
                    f"checksum conflict for {model}: LFS={lfs_hashes[model]} vs manifest={runtime_sha}"
                )
            lfs_hashes[model] = runtime_sha

    return lfs_hashes, sorted(packs)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def load_marker(marker_path: Path) -> tuple[str | None, str | None]:
    if not marker_path.is_file():
        return None, None
    try:
        data = json.loads(marker_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            gz = data.get("gz_sha256")
            raw = data.get("raw_sha256")
            if isinstance(gz, str) and isinstance(raw, str):
                return gz.lower(), raw.lower()
    except (OSError, ValueError):
        pass
    return None, None


def download_and_extract(
    filename_gz: str,
    out_dir: Path,
    expected_gz_sha256: str,
    force: bool = False,
) -> Path:
    if not filename_gz.endswith(".gz"):
        raise ValueError(f"expected .gz filename, got {filename_gz!r}")
    if len(expected_gz_sha256) != 64:
        raise ValueError(f"missing authoritative SHA-256 for {filename_gz!r}")
    out_name = filename_gz[:-3]
    out_path = out_dir / out_name
    marker_path = out_dir / f".{out_name}.sha256"

    if not force and out_path.is_file() and out_path.stat().st_size > 0:
        marker_gz, marker_raw = load_marker(marker_path)
        if marker_gz == expected_gz_sha256 and marker_raw is not None:
            actual_raw = sha256_file(out_path)
            if actual_raw == marker_raw:
                print(f"[skip]  {out_name} verified (raw sha256={actual_raw[:12]}...)")
                return out_path
            print(f"[warn]  {out_name} failed on-disk hash check; re-downloading")

    url = f"{HF_RAW_BASE}/models/{filename_gz}"
    print(f"[fetch] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "halomesh-tinyasr-downloader/1.0"})

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix=f".{filename_gz}.", delete=False) as tmp_gz:
        tmp_gz_path = Path(tmp_gz.name)
    tmp_out_path = Path(f"{tmp_gz_path}.raw")

    try:
        gz_hasher = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(req, timeout=300) as resp, tmp_gz_path.open("wb") as dst:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                gz_hasher.update(buf)
                dst.write(buf)
                total += len(buf)
        got_gz_sha = gz_hasher.hexdigest().lower()
        if got_gz_sha != expected_gz_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename_gz}: expected {expected_gz_sha256}, got {got_gz_sha}"
            )
        print(f"[ok]    {filename_gz} ({total / (1024 * 1024):.2f} MiB, sha256={got_gz_sha[:12]}...)")

        raw_hasher = hashlib.sha256()
        with gzip.open(tmp_gz_path, "rb") as src, tmp_out_path.open("wb") as dst:
            while True:
                buf = src.read(1024 * 1024)
                if not buf:
                    break
                raw_hasher.update(buf)
                dst.write(buf)
        got_raw_sha = raw_hasher.hexdigest().lower()
        raw_size = tmp_out_path.stat().st_size
        if raw_size == 0:
            raise RuntimeError(f"decompressed {out_name} is empty")
        os.replace(tmp_out_path, out_path)
        marker_payload = json.dumps(
            {"gz_sha256": got_gz_sha, "raw_sha256": got_raw_sha},
            sort_keys=True,
        )
        marker_path.write_text(marker_payload + "\n", encoding="utf-8")
        print(
            f"[ready] {out_path.name} ({raw_size / (1024 * 1024):.2f} MiB, raw sha256={got_raw_sha[:12]}...)"
        )
        return out_path
    finally:
        for p in (tmp_gz_path, tmp_out_path):
            if p.exists():
                p.unlink()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify TelegramMessenger/TinyASR runtime packs for HaloMesh."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=False,
        help="Destination directory for uncompressed .tzf, silero_vad.onnx, tinylid.bin, tinypar.tpar.",
    )
    parser.add_argument(
        "--packs",
        nargs="+",
        default=DEFAULT_PACKS,
        help=f"Language pack stems to download (default: {' '.join(DEFAULT_PACKS)}).",
    )
    parser.add_argument(
        "--all-packs",
        action="store_true",
        help="Download all 38 published TinyASR language packs.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all published language packs on Hugging Face and exit.",
    )
    parser.add_argument(
        "--no-lid",
        action="store_true",
        help="Skip downloading tinylid.bin.gz (78-language spoken language ID).",
    )
    parser.add_argument(
        "--with-para",
        action="store_true",
        help="Also download tinypar.tpar.gz (optional paragraph formatter for file mode).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if already verified on disk.",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    hashes, available_packs = load_authoritative_hashes()
    if args.list:
        for pack in available_packs:
            print(pack)
        return 0

    if args.out_dir is None:
        print("error: --out-dir is required unless --list is given", file=sys.stderr)
        return 2

    packs = (
        available_packs
        if args.all_packs
        else [p.removesuffix(".tzf.gz").removesuffix(".tzf") for p in args.packs]
    )
    if not packs:
        print("error: at least one language pack is required", file=sys.stderr)
        return 2

    targets: list[str] = [AUX_VAD]
    if not args.no_lid:
        targets.append(AUX_LID)
    if args.with_para:
        targets.append(AUX_PARA)
    for pack in packs:
        if "/" in pack or "\\" in pack or ".." in pack or not pack:
            print(f"error: invalid pack name {pack!r}", file=sys.stderr)
            return 2
        gz_name = f"{pack}.tzf.gz"
        if gz_name not in hashes:
            print(
                f"error: unknown pack {pack!r} (not in {HF_REPO} metadata; run --list)",
                file=sys.stderr,
            )
            return 2
        targets.append(gz_name)

    for gz_name in targets:
        expected = hashes.get(gz_name)
        if expected is None:
            print(
                f"error: refusing to download {gz_name} without authoritative SHA-256",
                file=sys.stderr,
            )
            return 1
        download_and_extract(
            gz_name,
            args.out_dir,
            expected_gz_sha256=expected,
            force=args.force,
        )

    print(f"\nTinyASR models ready in {args.out_dir}")
    print("Note: TelegramMessenger/TinyASR models and runtime are licensed under GPL-3.0-or-later.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
