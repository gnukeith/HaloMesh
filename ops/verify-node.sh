#!/usr/bin/env bash
# Read-only verification of HaloMesh node readiness (headless, ZRAM, GTT/TTM,
# NPU, RDMA, storage) with a non-zero exit when a prerequisite or the dedicated
# Drive 2 (Engram NVMe) isolation check fails.
set -uo pipefail

DRIVE2_MOUNT="${HALOMESH_ENGRAM_MOUNT:-}"
FAILURES=0

usage() {
  cat <<'EOF'
Usage: verify-node.sh [--drive2 <mountpoint>]

Read-only node check. Exits non-zero if a prerequisite fails:
  * default target is multi-user.target (headless)
  * ZRAM and swap are not active
  * an ACTIVE RDMA link exists
  * Drive 2 is mounted read-write on a distinct physical disk, with no swap
    and no /var/log traffic on it

Options:
  --drive2 <mountpoint>  Dedicated Engram NVMe mount (default: env
                         HALOMESH_ENGRAM_MOUNT, else auto-detect)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --drive2)
      [[ $# -ge 2 ]] || { echo "Error: --drive2 needs a value" >&2; exit 2; }
      DRIVE2_MOUNT="$2"
      shift 2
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

fail() {
  echo "FAIL: $*" >&2
  FAILURES=$((FAILURES + 1))
}

note() {
  echo "OK:   $*"
}

echo "=== Host & OS ==="
echo "hostname: $(hostname)"
grep '^PRETTY_NAME=' /etc/os-release || true
echo "kernel:   $(uname -r)"
default_target="$(systemctl get-default 2>/dev/null || true)"
echo "target:   ${default_target:-<unknown>}"
if [[ "$default_target" == "multi-user.target" ]]; then
  note "headless default target is multi-user.target"
else
  fail "default target is '${default_target:-unknown}', expected multi-user.target"
fi

echo "=== ZRAM & Swap (both must be empty) ==="
zram_out="$(zramctl 2>/dev/null || true)"
swap_out="$(swapon --show 2>/dev/null || true)"
echo "zramctl:  ${zram_out:-<none>}"
echo "swapon:   ${swap_out:-<none>}"
if [[ -n "${zram_out//[[:space:]]/}" ]]; then
  fail "ZRAM is active"
else
  note "ZRAM is off"
fi
if [[ -n "${swap_out//[[:space:]]/}" ]]; then
  fail "swap is active"
else
  note "swap is off"
fi

echo "=== Kernel Cmdline ==="
cat /proc/cmdline || true

echo "=== Memory & Unified GTT ==="
free -h || true
for p in /sys/module/ttm/parameters/pages_limit /sys/module/ttm/parameters/page_pool_size; do
  [[ -r "$p" ]] && echo "$p = $(cat "$p")"
done
for f in /sys/class/drm/card*/device/mem_info_gtt_total /sys/class/drm/card*/device/mem_info_vram_total; do
  if [[ -r "$f" ]]; then
    bytes="$(cat "$f")"
    gib="$(awk -v b="$bytes" 'BEGIN { printf "%.2f", b / 1073741824 }')"
    echo "$f = $bytes (${gib} GiB)"
  fi
done

echo "=== NPU / Accel Devices ==="
ls -la /dev/accel* 2>/dev/null || echo "<no /dev/accel* devices>"

echo "=== Network & RDMA ==="
ip -brief addr || true
rdma_links="$(rdma link show 2>/dev/null || true)"
if [[ -n "$rdma_links" ]]; then
  printf '%s\n' "$rdma_links"
else
  echo "<no rdma links>"
fi
if printf '%s\n' "$rdma_links" | grep -qi 'state ACTIVE'; then
  note "RDMA link is ACTIVE"
else
  fail "no ACTIVE RDMA link (run configure-rdma.sh and verify irdma)"
fi
if command -v ibv_devinfo >/dev/null 2>&1; then
  ibv_devinfo -l || true
else
  echo "ibv_devinfo: not installed (install ibverbs-utils / perftest)"
fi

echo "=== Storage ==="
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINT,MODEL || true

disk_of() {
  local dev="$1" pk=""
  [[ -n "$dev" ]] || { echo ""; return; }
  pk="$(lsblk -no PKNAME "$dev" 2>/dev/null | head -n 1 || true)"
  if [[ -n "$pk" ]]; then
    echo "$pk"
  else
    basename "$dev"
  fi
}

resolve_dev() {
  local dev="$1"
  if [[ -e "$dev" ]]; then
    readlink -f "$dev"
  else
    printf '%s\n' "$dev"
  fi
}

root_source="$(findmnt -n -o SOURCE / 2>/dev/null || true)"
root_source="${root_source%%\[*}"
root_source="$(resolve_dev "$root_source")"
root_disk="$(disk_of "$root_source")"

if [[ -z "$DRIVE2_MOUNT" ]]; then
  while IFS= read -r cand; do
    [[ -n "$cand" ]] || continue
    if [[ "$cand" == "/" || "$cand" == /boot* || "$cand" == /proc* ||
          "$cand" == /sys* || "$cand" == /run* ]]; then
      continue
    fi
    src="$(findmnt -n -o SOURCE -T "$cand" 2>/dev/null || true)"
    src="$(resolve_dev "$src")"
    if [[ "$src" == /dev/nvme* && "$src" != "$root_source" ]]; then
      DRIVE2_MOUNT="$cand"
      break
    fi
  done < <(findmnt -rn -o TARGET 2>/dev/null || true)
fi

if [[ -z "$DRIVE2_MOUNT" ]]; then
  fail "Drive 2 mount not found (pass --drive2 <mountpoint>)"
else
  echo "=== Drive 2 Isolation (${DRIVE2_MOUNT}) ==="
  d2_source="$(findmnt -n -o SOURCE -T "$DRIVE2_MOUNT" 2>/dev/null || true)"
  d2_source="${d2_source%%\[*}"
  d2_fstype="$(findmnt -n -o FSTYPE -T "$DRIVE2_MOUNT" 2>/dev/null || true)"
  d2_options="$(findmnt -n -o OPTIONS -T "$DRIVE2_MOUNT" 2>/dev/null || true)"
  if [[ -z "$d2_source" ]]; then
    fail "Drive 2 mountpoint ${DRIVE2_MOUNT} is not mounted"
  else
    d2_source="$(resolve_dev "$d2_source")"
    d2_disk="$(disk_of "$d2_source")"
    echo "source=${d2_source} disk=${d2_disk} fstype=${d2_fstype} options=${d2_options}"
    if [[ -z "$root_disk" || "$d2_disk" == "$root_disk" ]]; then
      fail "Drive 2 (${d2_disk:-unknown}) shares a physical disk with root (${root_disk:-unknown})"
    else
      note "Drive 2 is on a distinct physical disk (${d2_disk} != ${root_disk})"
    fi
    if [[ ",${d2_options}," != *",rw,"* ]]; then
      fail "Drive 2 is not mounted read-write"
    else
      note "Drive 2 is mounted read-write"
    fi
    # Swap must not live on Drive 2.
    swap_on_d2=0
    while IFS= read -r sdev; do
      [[ -n "$sdev" ]] || continue
      sres="$(resolve_dev "$sdev")"
      sdisk="$(disk_of "$sres")"
      if [[ "$sdisk" == "$d2_disk" || "$sres" == "$d2_source" ]]; then
        swap_on_d2=1
      fi
    done < <(swapon --show=NAME --noheadings 2>/dev/null || true)
    if [[ "$swap_on_d2" -eq 1 ]]; then
      fail "swap is configured on Drive 2"
    else
      note "no swap on Drive 2"
    fi
    # Logs/metrics must not share Drive 2.
    log_source="$(findmnt -n -o SOURCE /var/log 2>/dev/null || true)"
    log_source="${log_source%%\[*}"
    log_source="$(resolve_dev "$log_source")"
    log_disk="$(disk_of "$log_source")"
    if [[ -n "$log_source" && ( "$log_source" == "$d2_source" || "$log_disk" == "$d2_disk" ) ]]; then
      fail "/var/log traffic shares Drive 2"
    else
      note "/var/log is on a separate filesystem"
    fi
    if [[ "$d2_fstype" == "xfs" && "$d2_options" == *noatime* ]]; then
      note "Drive 2 is XFS with noatime"
    else
      echo "WARN: Drive 2 expected XFS noatime, found ${d2_fstype:-unknown} ${d2_options:-unknown}"
    fi
  fi
fi

if [[ "$FAILURES" -ne 0 ]]; then
  echo "verify-node: ${FAILURES} check(s) failed" >&2
  exit 1
fi
echo "verify-node: all checks passed"
