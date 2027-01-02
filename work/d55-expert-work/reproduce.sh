#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHONDONTWRITEBYTECODE=1 exec taskset -c 2 python3 -m unittest -v test_oracle.py
