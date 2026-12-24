#!/usr/bin/env bash
# Configure a headless unified-memory Linux compute node for HaloMesh.
# Defaults to --dry-run (prints exact commands without modifying anything).
# Pass --apply to execute, and --reboot to reboot afterward.
set -euo pipefail

MODEL_RAM_GIB=""
APPLY=0
DO_REBOOT=0
ENGRAM_DEV=""
STATE_DIR="/var/lib/halomesh-node"
UDEV_RULE="/etc/udev/rules.d/60-halomesh-engram-nvme.rules"
SYSCTL_FILE="/etc/sysctl.d/99-halomesh-vm.conf"
TMPFILES_FILE="/etc/tmpfiles.d/halomesh-thp.conf"

usage() {
  cat <<'EOF'
Usage: setup-node.sh --model-ram-gib <GiB> [--engram-dev <dev>] [--apply] [--reboot]

Configures a headless compute node:
  1. Ensures default boot target is multi-user.target (no GUI)
  2. Permanently disables ZRAM via empty /etc/systemd/zram-generator.conf
  3. Sets ttm.pages_limit, ttm.page_pool_size, iommu=pt, pci=realloc,
     pcie_aspm=off, and amdgpu.wbrf=0 via grubby (never amd_iommu=off)
  4. Persists vm.swappiness=0, vm.compaction_proactiveness=0, and
     kernel.numa_balancing=0 in /etc/sysctl.d/99-halomesh-vm.conf
  5. Persists THP madvise + khugepaged/defrag=0 via /etc/tmpfiles.d/halomesh-thp.conf
  6. With --engram-dev, installs a Drive 2 only udev rule disabling NVMe APST
     sleep (power/pm_qos_latency_tolerance_us=0) and setting queue/scheduler=none

Options:
  --model-ram-gib <N>  Target unified GPU/GTT memory in GiB (e.g. 122 on a 128 GiB node)
  --engram-dev <dev>   Dedicated Engram NVMe block device (e.g. /dev/nvme1n1)
  --apply              Run the commands (default is dry-run only)
  --reboot             Reboot immediately after applying (requires --apply)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-ram-gib)
      [[ $# -ge 2 ]] || { echo "Error: --model-ram-gib needs a value" >&2; exit 2; }
      MODEL_RAM_GIB="$2"
      shift 2
      ;;
    --engram-dev)
      [[ $# -ge 2 ]] || { echo "Error: --engram-dev needs a value" >&2; exit 2; }
      ENGRAM_DEV="$2"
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

ENGRAM_DISK=""
ENGRAM_CTRL=""
if [[ -n "$ENGRAM_DEV" ]]; then
  if [[ ! "$ENGRAM_DEV" =~ ^/dev/[A-Za-z0-9._-]+$ ]]; then
    echo "Error: --engram-dev must be a block device path under /dev/ (got: ${ENGRAM_DEV})." >&2
    exit 2
  fi
  resolved_engram="$ENGRAM_DEV"
  if [[ -e "$ENGRAM_DEV" ]]; then
    resolved_engram="$(readlink -f "$ENGRAM_DEV")"
  fi
  engram_name="$(basename "$resolved_engram")"
  if [[ "$engram_name" =~ ^(nvme[0-9]+n[0-9]+)p[0-9]+$ ]]; then
    ENGRAM_DISK="${BASH_REMATCH[1]}"
  elif [[ "$engram_name" =~ ^(nvme[0-9]+n[0-9]+)$ ]]; then
    ENGRAM_DISK="${BASH_REMATCH[1]}"
  elif [[ -e "/sys/class/block/${engram_name}/partition" ]]; then
    ENGRAM_DISK="$(lsblk -no PKNAME "$resolved_engram" 2>/dev/null | head -n 1 || true)"
  else
    ENGRAM_DISK="$engram_name"
  fi
  if [[ -n "$ENGRAM_DISK" && "$ENGRAM_DISK" =~ ^(nvme[0-9]+)n[0-9]+$ ]]; then
    ENGRAM_CTRL="${BASH_REMATCH[1]}"
  else
    echo "Error: --engram-dev ${ENGRAM_DEV} does not resolve to an NVMe block device." >&2
    exit 2
  fi
fi

# Derive page count from the target kernel page size (expected 4 KiB).
PAGE_SIZE="$(getconf PAGESIZE 2>/dev/null || echo 4096)"
if [[ ! "$PAGE_SIZE" =~ ^[0-9]+$ ]] || (( 1073741824 % PAGE_SIZE != 0 )); then
  echo "Error: unsupported page size: ${PAGE_SIZE}." >&2
  exit 1
fi
PAGES_PER_GIB=$(( 1073741824 / PAGE_SIZE ))
PAGES=$(( MODEL_RAM_GIB * PAGES_PER_GIB ))
KERNEL_ARGS="ttm.pages_limit=${PAGES} ttm.page_pool_size=${PAGES} iommu=pt pci=realloc pcie_aspm=off amdgpu.wbrf=0"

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
echo "Note: amd_iommu=off is never used; iommu=pt keeps XDNA2 NPU SVA/PASID and E810 interrupt remapping enabled."
if [[ -n "$ENGRAM_DEV" ]]; then
  echo "Engram NVMe: dev=${ENGRAM_DEV} disk=${ENGRAM_DISK} controller=${ENGRAM_CTRL} rule=${UDEV_RULE}"
else
  echo "Note: no --engram-dev supplied; skipping Drive 2 NVMe APST udev rule."
fi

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

echo "# Persistent VM sysctls (avoid swap/compaction/NUMA balancing stalls)"
run_shell "cat > '${SYSCTL_FILE}' <<'EOF'
# Managed by HaloMesh ops/setup-node.sh
vm.swappiness=0
vm.compaction_proactiveness=0
kernel.numa_balancing=0
EOF
chmod 0644 '${SYSCTL_FILE}'"
run_cmd sudo sysctl -p "$SYSCTL_FILE"

echo "# Persistent THP madvise + khugepaged/defrag=0"
run_shell "cat > '${TMPFILES_FILE}' <<'EOF'
# Managed by HaloMesh ops/setup-node.sh
w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise
w /sys/kernel/mm/transparent_hugepage/khugepaged/defrag - - - - 0
EOF
chmod 0644 '${TMPFILES_FILE}'"
run_cmd sudo systemd-tmpfiles --create "$TMPFILES_FILE"

if [[ -n "$ENGRAM_DEV" ]]; then
  echo "# Drive 2 Engram NVMe: disable APST sleep + set no-op scheduler via udev"
  run_shell "cat > '${UDEV_RULE}' <<EOF
# Managed by HaloMesh ops/setup-node.sh (Drive 2 Engram NVMe only)
ACTION==\"add|change\", SUBSYSTEM==\"block\", KERNEL==\"${ENGRAM_DISK}\", ATTR{queue/scheduler}=\"none\"
ACTION==\"add|change\", SUBSYSTEM==\"nvme\", KERNEL==\"${ENGRAM_CTRL}\", ATTR{power/pm_qos_latency_tolerance_us}=\"0\"
EOF
chmod 0644 '${UDEV_RULE}'"
  run_cmd sudo udevadm control --reload-rules
  run_cmd sudo udevadm trigger --action=change --subsystem-match=block --sysname-match="$ENGRAM_DISK"
  run_cmd sudo udevadm trigger --action=change --subsystem-match=nvme --sysname-match="$ENGRAM_CTRL"
  engram_pmqos="/sys/class/block/${ENGRAM_DISK}/device/power/pm_qos_latency_tolerance_us"
  if [[ -e "/sys/class/block/${ENGRAM_DISK}/queue/scheduler" ]]; then
    run_shell "echo none > '/sys/class/block/${ENGRAM_DISK}/queue/scheduler'"
  else
    echo "# ${ENGRAM_DISK} not present on this host; udev rule applies when attached."
  fi
  if [[ -e "$engram_pmqos" ]]; then
    run_shell "echo 0 > '${engram_pmqos}'"
  else
    echo "# ${engram_pmqos} not present on this host; udev rule applies when attached."
  fi
fi

if [[ "$DO_REBOOT" -eq 1 ]]; then
  run_cmd sudo reboot
else
  echo "Done. Reboot the node to activate the new kernel arguments and ZRAM disable."
fi
