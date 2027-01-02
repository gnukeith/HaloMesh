#!/usr/bin/env bash
# Compose eval8 over eval7 postimage: order LD314, LD316, LD317, LD319, LD321.
set -euo pipefail
SRC=${1:?usage: compose.sh <eval7/host-a/src> <dest>}
DEST=${2:?usage: compose.sh <eval7/host-a/src> <dest>}
rm -rf "$DEST"; cp -a "$SRC" "$DEST"
cd "$DEST"
patch -p1 --no-backup-if-mismatch --forward < /workspace/HaloMesh-DSpine-study-20261228/lab/purge-314/fix.diff
patch -p1 --no-backup-if-mismatch --forward < /workspace/HaloMesh/.git/worktrees/workspace/ld316-kit/fix.patch
patch -p1 --no-backup-if-mismatch --forward < /workspace/HaloMesh/.git/worktrees/workspace/ld317-kit/p1_retire_sync.patch
patch -p1 --no-backup-if-mismatch --forward < /workspace/HaloMesh/.git/worktrees/workspace/ld319-kit/minimal_fix.patch
patch -p1 --no-backup-if-mismatch --forward < /workspace/HaloMesh/.git/worktrees/workspace/kit-ld321/minimal_fix.patch
