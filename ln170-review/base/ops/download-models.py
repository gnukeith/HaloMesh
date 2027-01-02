#!/usr/bin/env python3
"""Resumable, SHA256-verified Hugging Face model downloader (stdlib + curl).

Downloads exact native repository files without modifying or re-quantizing weights.
Skips files whose size (and LFS sha256 when recorded in .sha256 sidecars) already match.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def fetch_repo_files(repo_id: str, token: str | None) -> list[dict]:
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    headers = {"User-Agent": "HaloMesh-Downloader/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = []
    for s in data.get("siblings", []):
        rfilename = s["rfilename"]
        lfs = s.get("lfs") or {}
        size = lfs.get("size") or s.get("size") or 0
        sha256 = lfs.get("oid") if lfs else None
        files.append({"path": rfilename, "size": int(size), "sha256": sha256})
    return files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(
    repo_id: str,
    entry: dict,
    repo_dir: Path,
    token: str | None,
    verify_sha: bool,
    max_retries: int = 5,
) -> tuple[str, str, int]:
    rel = Path(entry["path"])
    # Prevent path traversal from remote metadata.
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe remote path rejected: {entry['path']}")
    dest = repo_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected_size = entry["size"]
    expected_sha = entry["sha256"]
    marker = dest.with_name(dest.name + ".verified")

    if dest.exists() and (expected_size == 0 or dest.stat().st_size == expected_size):
        if not verify_sha or not expected_sha or marker.exists():
            return (entry["path"], "skipped", dest.stat().st_size)

    part = dest.with_name(dest.name + ".part")
    encoded_path = urllib.parse.quote(entry["path"], safe="/")
    url = f"https://huggingface.co/{repo_id}/resolve/main/{encoded_path}"

    for attempt in range(1, max_retries + 1):
        cmd = [
            "curl",
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--continue-at",
            "-",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "1024",
            "--speed-time",
            "60",
            "--output",
            str(part),
            url,
        ]
        if token:
            cmd.extend(["-H", f"Authorization: Bearer {token}"])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            actual_size = part.stat().st_size
            if expected_size > 0 and actual_size != expected_size:
                print(
                    f"[warn] {repo_id}/{entry['path']} size mismatch: got {actual_size}, expected {expected_size} (attempt {attempt})",
                    flush=True,
                )
                if actual_size > expected_size:
                    part.unlink(missing_ok=True)
                time.sleep(2 * attempt)
                continue
            if verify_sha and expected_sha:
                digest = sha256_file(part)
                if digest != expected_sha:
                    print(
                        f"[warn] {repo_id}/{entry['path']} sha256 mismatch: got {digest}, expected {expected_sha} (attempt {attempt})",
                        flush=True,
                    )
                    part.unlink(missing_ok=True)
                    time.sleep(2 * attempt)
                    continue
            part.replace(dest)
            if verify_sha and expected_sha:
                marker.write_text(expected_sha + "\n", encoding="utf-8")
            return (entry["path"], "downloaded", actual_size)
        print(
            f"[warn] {repo_id}/{entry['path']} curl rc={proc.returncode}: {proc.stderr.strip()} (attempt {attempt})",
            flush=True,
        )
        time.sleep(min(30, 3 * attempt))

    raise RuntimeError(f"Failed to download {repo_id}/{entry['path']} after {max_retries} attempts")


def download_repo(
    repo_id: str,
    out_root: Path,
    workers: int,
    token: str | None,
    verify_sha: bool,
) -> None:
    repo_dir = out_root / repo_id.replace("/", "__")
    repo_dir.mkdir(parents=True, exist_ok=True)
    entries = fetch_repo_files(repo_id, token)
    # Download small metadata/config files first, then weight shards in order.
    entries.sort(key=lambda e: (e["size"] > 50_000_000, e["path"]))
    total_bytes = sum(e["size"] for e in entries)
    print(
        f"=== Starting {repo_id}: {len(entries)} files, {total_bytes / 1e9:.2f} GB -> {repo_dir} ===",
        flush=True,
    )
    t0 = time.monotonic()
    done_bytes = 0
    done_files = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(download_one, repo_id, e, repo_dir, token, verify_sha): e
            for e in entries
        }
        for fut in concurrent.futures.as_completed(futs):
            path, status, sz = fut.result()
            done_files += 1
            done_bytes += sz
            elapsed = max(0.001, time.monotonic() - t0)
            mbps = (done_bytes / 1e6) / elapsed
            if status == "downloaded" or done_files == len(entries) or done_files % 10 == 0:
                print(
                    f"[{repo_id}] {done_files}/{len(entries)} {status} {path} ({sz/1e6:.1f} MB) | "
                    f"total {done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB ({mbps:.1f} MB/s)",
                    flush=True,
                )
    print(f"=== Finished {repo_id} in {time.monotonic() - t0:.1f}s ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Download native Hugging Face model repos cleanly.")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for downloaded repos")
    ap.add_argument("--workers", type=int, default=4, help="Parallel file downloads per repo")
    ap.add_argument("--no-sha256", action="store_true", help="Skip LFS SHA256 verification")
    ap.add_argument("repos", nargs="+", help="Hugging Face repo IDs (owner/name)")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    args.out.mkdir(parents=True, exist_ok=True)
    for repo in args.repos:
        download_repo(repo, args.out, args.workers, token, verify_sha=not args.no_sha256)
    return 0


if __name__ == "__main__":
    sys.exit(main())
