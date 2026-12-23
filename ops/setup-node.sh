#!/usr/bin/env bash
# Configure a headless unified-memory Linux compute node for HaloMesh.
# Defaults to --dry-run (prints exact commands without modifying anything).
# Pass --apply to execute, and --reboot to reboot afterward.
set -euo pipefail

MODEL_RAM_GIB=""
APPLY=0
DO_REBOOT=0
STATE_DIR="/var/lib/halomesh-node"

usage() {
  cat <<'EOF'
Usage: setup-node.sh --model-ram-gib <GiB> [--apply] [--reboot]

Configures a headless compute node:
  1. Ensures default boot target is multi-user.target (no GUI)
  2. Permanently disables ZRAM via empty /etc/systemd/zram-generator.conf
  3. Sets ttm.pages_limit and ttm.page_pool_size via grubby (leaving IOMMU intact for NPU)

Options:
  --model-ram-gib <N>  Target unified GPU/GTT memory in GiB (e.g. 122 on a 128 GiB node)
  --apply              Run the commands (default is dry-run only)
  --reboot             Reboot immediately after applying (requires --apply)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-ram-gib)
      MODEL_RAM_GIB="${2:-}"
      shift 2
      ;;
    --apply)
      APPLY=1
      shift
      ;;
    --reboot)
      DO_REBOOT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MODEL_RAM_GIB" || ! "$MODEL_RAM_GIB" =~ ^[0-9]+$ || "$MODEL_RAM_GIB" -lt 1 ]]; then
  echo "Error: --model-ram-gib must be a positive integer (in GiB)." >&2
  exit 2
fi

if [[ "$DO_REBOOT" -eq 1 && "$APPLY" -eq 0 ]]; then
  echo "Error: --reboot requires --apply." >&2
  exit 2
fi

# Derive page count from the target kernel page size (expected 4 KiB).
PAGE_SIZE="$(getconf PAGESIZE 2>/dev/null || echo 4096)"
if [[ ! "$PAGE_SIZE" =~ ^[0-9]+$ ]] || (( 1073741824 % PAGE_SIZE != 0 )); then
  echo "Error: unsupported page size: ${PAGE_SIZE}." >&2
  exit 1
fi
PAGES_PER_GIB=$(( 1073741824 / PAGE_SIZE ))
PAGES=$(( MODEL_RAM_GIB * PAGES_PER_GIB ))
KERNEL_ARGS="ttm.pages_limit=${PAGES} ttm.page_pool_size=${PAGES}"

mem_total_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
if [[ "$mem_total_kb" =~ ^[0-9]+$ ]] && (( mem_total_kb > 0 )); then
  requested_bytes=$(( MODEL_RAM_GIB * 1073741824 ))
  total_bytes=$(( mem_total_kb * 1024 ))
  if (( requested_bytes > total_bytes )); then
    if [[ "$APPLY" -eq 1 ]]; then
      echo "Error: --model-ram-gib ${MODEL_RAM_GIB} exceeds physical RAM (${total_bytes} bytes)." >&2
      exit 1
    fi
    echo "Note: dry-run host RAM ${total_bytes} bytes is below the target ${MODEL_RAM_GIB} GiB; apply will refuse."
  fi
fi
for f in /sys/class/drm/card*/device/mem_info_gtt_total; do
  if [[ -r "$f" ]]; then
    gtt="$(cat "$f" 2>/dev/null || echo 0)"
    if [[ "$gtt" =~ ^[0-9]+$ ]] && (( MODEL_RAM_GIB * 1073741824 > gtt )); then
      echo "Note: current GTT ${gtt} bytes is below the requested ${MODEL_RAM_GIB} GiB; ttm args apply after reboot."
    fi
    break
  fi
done

run_cmd() {
  echo "+ $*"
  if [[ "$APPLY" -eq 1 ]]; then
    "$@"
  fi
}

run_shell() {
  printf '+ sudo sh -c %q\n' "$1"
  if [[ "$APPLY" -eq 1 ]]; then
    sudo sh -c "$1"
  fi
}

echo "HaloMesh node setup (model_ram_gib=${MODEL_RAM_GIB}, page_size=${PAGE_SIZE}, pages=${PAGES}, mode=$([[ $APPLY -eq 1 ]] && echo APPLY || echo DRY-RUN))"
echo "Note: amd_iommu is left untouched so XDNA/NPU access stays enabled."

# Preserve the original boot/ZRAM/TTM baseline once across repeated applies.
run_cmd sudo install -d -m 0755 "$STATE_DIR"
if [[ "$APPLY" -eq 1 ]]; then
  if [[ ! -f "${STATE_DIR}/default_target" ]]; then
    systemctl get-default 2>/dev/null > "${STATE_DIR}/default_target" || true
  fi
  if [[ ! -f "${STATE_DIR}/zram_saved" ]]; then
    if [[ -f /etc/systemd/zram-generator.conf ]]; then
      cp -a /etc/systemd/zram-generator.conf "${STATE_DIR}/zram-generator.conf.orig"
      echo present > "${STATE_DIR}/zram_saved"
    else
      echo absent > "${STATE_DIR}/zram_saved"
    fi
  fi
  if [[ ! -f "${STATE_DIR}/ttm_args" ]]; then
    grep -oE 'ttm\.(pages_limit|page_pool_size)=[0-9]+' /proc/cmdline 2>/dev/null \
      | tr '\n' ' ' | sed 's/ $//' > "${STATE_DIR}/ttm_args" || true
  fi
else
  echo "# Save original default target, ZRAM config, and TTM args once under ${STATE_DIR}"
fi

run_cmd sudo systemctl set-default multi-user.target
run_cmd sudo install -m 0644 /dev/null /etc/systemd/zram-generator.conf
run_cmd sudo grubby --update-kernel=ALL --args="$KERNEL_ARGS"

if [[ "$DO_REBOOT" -eq 1 ]]; then
  run_cmd sudo reboot
else
  echo "Done. Reboot the node to activate the new kernel arguments and ZRAM disable."
fi
