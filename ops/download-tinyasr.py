#!/usr/bin/env python3
"""Download and verify TelegramMessenger/TinyASR models from Hugging Face.

Fetches published INT4 language packs (*.tzf.gz), Silero VAD (silero_vad.onnx.gz),
optional spoken language ID (tinylid.bin.gz), and optional paragraph formatter
(tinypar.tpar.gz), verifies SHA-256 checksums against Hugging Face's
checkpoints/manifest.json where available, and decompresses once to disk for
instant zero-gunzip worker startup.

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
import urllib.error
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


def load_manifest_hashes() -> dict[str, str]:
    raw = fetch_bytes(MANIFEST_URL, timeout=60)
    entries = json.loads(raw.decode("utf-8"))
    hashes: dict[str, str] = {}
    for entry in entries:
        model = entry.get("model")
        runtime_sha = entry.get("runtime_sha256")
        if isinstance(model, str) and isinstance(runtime_sha, str) and len(runtime_sha) == 64:
            hashes[model] = runtime_sha.lower()
    return hashes


def list_available_packs() -> list[str]:
    raw = fetch_bytes(HF_API_MODELS, timeout=60)
    items = json.loads(raw.decode("utf-8"))
    packs = []
    for item in items:
        path = item.get("path", "")
        if path.startswith("models/") and path.endswith(".tzf.gz"):
            packs.append(path[len("models/") : -len(".tzf.gz")])
    return sorted(packs)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_and_extract(
    filename_gz: str,
    out_dir: Path,
    expected_gz_sha256: str | None,
    force: bool = False,
) -> Path:
    if not filename_gz.endswith(".gz"):
        raise ValueError(f"expected .gz filename, got {filename_gz!r}")
    out_name = filename_gz[:-3]
    out_path = out_dir / out_name
    marker_path = out_dir / f".{out_name}.sha256"

    if (
        not force
        and out_path.is_file()
        and out_path.stat().st_size > 0
        and (expected_gz_sha256 is None or (marker_path.is_file() and marker_path.read_text().strip() == expected_gz_sha256))
    ):
        print(f"[skip] {out_name} already present and verified")
        return out_path

    url = f"{HF_RAW_BASE}/models/{filename_gz}"
    print(f"[fetch] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "halomesh-tinyasr-downloader/1.0"})

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_dir, prefix=f".{filename_gz}.", delete=False) as tmp_gz:
        tmp_gz_path = Path(tmp_gz.name)
    tmp_out_path = Path(f"{tmp_gz_path}.raw")

    try:
        hasher = hashlib.sha256()
        total = 0
        with urllib.request.urlopen(req, timeout=300) as resp, tmp_gz_path.open("wb") as dst:
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                hasher.update(buf)
                dst.write(buf)
                total += len(buf)
        got_sha = hasher.hexdigest().lower()
        if expected_gz_sha256 is not None and got_sha != expected_gz_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename_gz}: expected {expected_gz_sha256}, got {got_sha}"
            )
        print(f"[ok]    {filename_gz} ({total / (1024 * 1024):.2f} MiB, sha256={got_sha[:12]}...)")

        with gzip.open(tmp_gz_path, "rb") as src, tmp_out_path.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        raw_size = tmp_out_path.stat().st_size
        os.replace(tmp_out_path, out_path)
        marker_path.write_text(got_sha + "\n", encoding="utf-8")
        print(f"[ready] {out_path.name} ({raw_size / (1024 * 1024):.2f} MiB uncompressed)")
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
    if args.list:
        for pack in list_available_packs():
            print(pack)
        return 0

    if args.out_dir is None:
        print("error: --out-dir is required unless --list is given", file=sys.stderr)
        return 2

    manifest = load_manifest_hashes()
    packs = list_available_packs() if args.all_packs else [p.removesuffix(".tzf.gz").removesuffix(".tzf") for p in args.packs]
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
        if gz_name not in manifest:
            print(
                f"error: unknown pack {pack!r} (not in {HF_REPO} manifest; run --list)",
                file=sys.stderr,
            )
            return 2
        targets.append(gz_name)

    for gz_name in targets:
        download_and_extract(
            gz_name,
            args.out_dir,
            expected_gz_sha256=manifest.get(gz_name),
            force=args.force,
        )

    print(f"\nTinyASR models ready in {args.out_dir}")
    print("Note: TelegramMessenger/TinyASR models and runtime are licensed under GPL-3.0-or-later.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
