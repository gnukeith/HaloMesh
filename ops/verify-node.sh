#!/usr/bin/env bash
# Read-only verification of HaloMesh node readiness (headless, ZRAM, GTT/TTM,
# NPU, RDMA, storage) with a non-zero exit when a prerequisite or the dedicated
# Drive 2 (Engram NVMe) isolation check fails.
set -uo pipefail

DRIVE2_MOUNT="${HALOMESH_ENGRAM_MOUNT:-}"
FAILURES=0
WARNINGS=0
PASSES=0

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

warn() {
  echo "WARN: $*"
  WARNINGS=$((WARNINGS + 1))
}

note() {
  echo "OK:   $*"
  PASSES=$((PASSES + 1))
}

expand_cpu_list() {
  local list="$1" token a b c parts
  [[ -n "$list" ]] || return 0
  IFS=',' read -r -a parts <<< "$list"
  for token in "${parts[@]}"; do
    if [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      a="${token%-*}"
      b="${token#*-}"
      for ((c=a; c<=b; c++)); do echo "$c"; done
    elif [[ "$token" =~ ^[0-9]+$ ]]; then
      echo "$token"
    fi
  done
}

in_csv() {
  [[ ",${2}," == *",${1},"* ]]
}

sibling_cpus_csv() {
  local base="$1" cpu sib sibfile
  {
    for cpu in $(expand_cpu_list "$base"); do
      sibfile="/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list"
      if [[ -r "$sibfile" ]]; then
        sib="$(cat "$sibfile" 2>/dev/null || true)"
        if [[ -n "$sib" ]]; then
          expand_cpu_list "$sib"
        else
          echo "$cpu"
        fi
      else
        echo "$cpu"
      fi
    done
  } | sort -n -u | paste -sd, -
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
kernel_cmdline="$(cat /proc/cmdline 2>/dev/null || true)"
echo "$kernel_cmdline"
if [[ " ${kernel_cmdline} " == *" amd_iommu=off "* ]]; then
  fail "amd_iommu=off is set; it breaks XDNA2 NPU SVA/PASID and E810 interrupt remapping (use iommu=pt)"
else
  note "amd_iommu=off is not set"
fi
if [[ " ${kernel_cmdline} " == *" iommu=pt "* ]]; then
  note "boot arg iommu=pt is set"
else
  warn "boot arg iommu=pt is missing (use setup-node.sh --apply)"
fi
if [[ " ${kernel_cmdline} " == *" pcie_aspm=off "* ]]; then
  note "boot arg pcie_aspm=off is set"
else
  warn "boot arg pcie_aspm=off is missing"
fi
if [[ " ${kernel_cmdline} " == *" pci=realloc "* ]]; then
  note "boot arg pci=realloc is set"
else
  warn "boot arg pci=realloc is missing"
fi
if [[ " ${kernel_cmdline} " == *" amdgpu.wbrf=0 "* ]]; then
  note "boot arg amdgpu.wbrf=0 is set"
else
  warn "boot arg amdgpu.wbrf=0 is missing"
fi
if [[ -r /sys/module/pcie_aspm/parameters/policy ]]; then
  echo "pcie_aspm policy: $(cat /sys/module/pcie_aspm/parameters/policy)"
fi

echo "=== VM / THP / Sysctl Tuning ==="
for kv in "vm.swappiness:0" "vm.compaction_proactiveness:0" "kernel.numa_balancing:0"; do
  key="${kv%%:*}"
  want="${kv##*:}"
  sysctl_path="/proc/sys/${key//./\/}"
  if [[ -r "$sysctl_path" ]]; then
    val="$(cat "$sysctl_path" 2>/dev/null || true)"
    if [[ "$val" == "$want" ]]; then
      note "${key}=${val}"
    else
      warn "${key}=${val} (expected ${want})"
    fi
  else
    warn "${key} not readable at ${sysctl_path}"
  fi
done
if [[ -f /etc/sysctl.d/99-halomesh-vm.conf ]]; then
  note "persisted /etc/sysctl.d/99-halomesh-vm.conf"
else
  warn "missing /etc/sysctl.d/99-halomesh-vm.conf"
fi
if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
  thp_line="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || true)"
  echo "THP enabled: ${thp_line}"
  if [[ "$thp_line" == *"[madvise]"* ]]; then
    note "THP enabled=madvise"
  else
    warn "THP enabled is not madvise"
  fi
else
  warn "THP enabled control not present"
fi
if [[ -r /sys/kernel/mm/transparent_hugepage/khugepaged/defrag ]]; then
  khuge_defrag="$(cat /sys/kernel/mm/transparent_hugepage/khugepaged/defrag 2>/dev/null || true)"
  if [[ "$khuge_defrag" == "0" ]]; then
    note "khugepaged/defrag=0"
  else
    warn "khugepaged/defrag=${khuge_defrag} (expected 0)"
  fi
else
  warn "khugepaged/defrag control not present"
fi
if [[ -f /etc/tmpfiles.d/halomesh-thp.conf ]]; then
  note "persisted /etc/tmpfiles.d/halomesh-thp.conf"
else
  warn "missing /etc/tmpfiles.d/halomesh-thp.conf"
fi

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

echo "=== GPU Fan / Platform Profile ==="
if command -v fw-ectool >/dev/null 2>&1; then
  note "fw-ectool available: $(command -v fw-ectool)"
else
  warn "fw-ectool not installed (gpu-fan-watch monitors thermal cap only)"
fi
pp_file="/sys/firmware/acpi/platform_profile"
if [[ -r "$pp_file" ]]; then
  note "platform_profile=$(cat "$pp_file" 2>/dev/null | tr -d '[:space:]')"
else
  warn "platform_profile not exposed at ${pp_file}"
fi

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
  warn "ibv_devinfo not installed (install ibverbs-utils / perftest)"
fi

echo "=== NIC IRQ Affinity ==="
if systemctl is-active --quiet irqbalance.service 2>/dev/null; then
  warn "irqbalance is active and may overwrite NIC MSI-X IRQ affinity"
elif command -v irqbalance >/dev/null 2>&1; then
  note "irqbalance is inactive"
else
  note "irqbalance not installed"
fi
declare -A irq_cpu_set=()
ice_iface_count=0
msi_irq_count=0
for netdir in /sys/class/net/*; do
  [[ -e "$netdir/device/driver" ]] || continue
  drv="$(basename "$(readlink -f "$netdir/device/driver" 2>/dev/null || true)")"
  [[ "$drv" == "ice" ]] || continue
  ice_iface_count=$((ice_iface_count + 1))
  iface="$(basename "$netdir")"
  bdf="$(basename "$(readlink -f "$netdir/device" 2>/dev/null || true)")"
  msi_dir="/sys/bus/pci/devices/${bdf}/msi_irqs"
  if [[ ! -d "$msi_dir" ]]; then
    warn "no MSI-X irq directory for ${iface} (${bdf})"
    continue
  fi
  for irqpath in "$msi_dir"/*; do
    [[ -e "$irqpath" ]] || continue
    irq="$(basename "$irqpath")"
    [[ "$irq" =~ ^[0-9]+$ ]] || continue
    aff_file="/proc/irq/${irq}/smp_affinity_list"
    [[ -r "$aff_file" ]] || aff_file="/proc/irq/${irq}/effective_affinity_list"
    [[ -r "$aff_file" ]] || continue
    msi_irq_count=$((msi_irq_count + 1))
    aff_line="$(cat "$aff_file" 2>/dev/null || true)"
    while IFS= read -r c; do
      [[ -n "$c" ]] && irq_cpu_set[$c]=1
    done < <(expand_cpu_list "$aff_line")
  done
done
if [[ "$ice_iface_count" -eq 0 ]]; then
  warn "no ice NIC found for MSI-X IRQ affinity check"
elif [[ "$msi_irq_count" -eq 0 ]]; then
  warn "no readable MSI-X IRQ affinity for ice NICs"
else
  irq_cpus_csv="$(printf '%s\n' "${!irq_cpu_set[@]}" | sort -n | paste -sd, -)"
  echo "NIC MSI-X IRQ CPUs: ${irq_cpus_csv:-<none>}"
  if [[ -n "${HALOMESH_IRQ_CPUS:-}" ]]; then
    expected_irq_csv="$(expand_cpu_list "$HALOMESH_IRQ_CPUS" | sort -n -u | paste -sd, -)"
  else
    if [[ "${HALOMESH_ROLE:-gateway}" == "worker" ]]; then
      expected_irq_base="0,1"
    else
      expected_irq_base="0"
    fi
    expected_irq_csv="$(sibling_cpus_csv "$expected_irq_base")"
  fi
  unexpected_irq_cpus=""
  for c in "${!irq_cpu_set[@]}"; do
    if ! in_csv "$c" "$expected_irq_csv"; then
      unexpected_irq_cpus="${unexpected_irq_cpus:+${unexpected_irq_cpus},}${c}"
    fi
  done
  if [[ -z "$unexpected_irq_cpus" ]]; then
    note "NIC MSI-X IRQs confined to housekeeping CPUs (${expected_irq_csv})"
  else
    warn "NIC MSI-X IRQ CPUs (${irq_cpus_csv}) include CPUs outside housekeeping set (${expected_irq_csv}): ${unexpected_irq_cpus}"
  fi
  if [[ -n "${HALOMESH_RDMA_CPU:-}" ]]; then
    if in_csv "$HALOMESH_RDMA_CPU" "$irq_cpus_csv"; then
      warn "HALOMESH_RDMA_CPU=${HALOMESH_RDMA_CPU} overlaps NIC MSI-X IRQ CPUs"
    else
      note "HALOMESH_RDMA_CPU=${HALOMESH_RDMA_CPU} is disjoint from NIC IRQ CPUs"
    fi
  fi
  if [[ -n "${HALOMESH_PIN_CPUS:-}" ]]; then
    pin_overlap=0
    for c in $(expand_cpu_list "$HALOMESH_PIN_CPUS"); do
      if in_csv "$c" "$irq_cpus_csv"; then pin_overlap=1; fi
    done
    if [[ "$pin_overlap" -eq 1 ]]; then
      warn "HALOMESH_PIN_CPUS=${HALOMESH_PIN_CPUS} overlaps NIC MSI-X IRQ CPUs"
    else
      note "HALOMESH_PIN_CPUS=${HALOMESH_PIN_CPUS} is disjoint from NIC IRQ CPUs"
    fi
  fi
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
      warn "Drive 2 expected XFS noatime, found ${d2_fstype:-unknown} ${d2_options:-unknown}"
    fi
    d2_dev="$(basename "$d2_source")"
    pmqos_file=""
    for cand in \
      "/sys/class/block/${d2_disk}/device/power/pm_qos_latency_tolerance_us" \
      "/sys/class/block/${d2_dev}/device/power/pm_qos_latency_tolerance_us"; do
      if [[ -e "$cand" ]]; then pmqos_file="$cand"; break; fi
    done
    if [[ -z "$pmqos_file" && -n "$d2_disk" ]]; then
      devlink="$(readlink -f "/sys/class/block/${d2_disk}/device" 2>/dev/null || true)"
      if [[ -n "$devlink" && -e "${devlink}/power/pm_qos_latency_tolerance_us" ]]; then
        pmqos_file="${devlink}/power/pm_qos_latency_tolerance_us"
      fi
    fi
    if [[ -n "$pmqos_file" && -r "$pmqos_file" ]]; then
      pmqos_val="$(cat "$pmqos_file" 2>/dev/null || true)"
      if [[ "$pmqos_val" == "0" ]]; then
        note "Drive 2 NVMe pm_qos_latency_tolerance_us=0 (APST sleep disabled)"
      else
        warn "Drive 2 NVMe pm_qos_latency_tolerance_us=${pmqos_val} (expected 0)"
      fi
    else
      warn "Drive 2 NVMe pm_qos_latency_tolerance_us not exposed"
    fi
    if [[ -f /etc/udev/rules.d/60-halomesh-engram-nvme.rules ]]; then
      note "persisted Drive 2 udev rule /etc/udev/rules.d/60-halomesh-engram-nvme.rules"
    else
      warn "missing /etc/udev/rules.d/60-halomesh-engram-nvme.rules"
    fi
  fi
fi

if [[ "$FAILURES" -ne 0 ]]; then
  echo "verify-node: FAIL (PASS=${PASSES} WARN=${WARNINGS} FAIL=${FAILURES})" >&2
  exit 1
fi
echo "verify-node: all checks passed (PASS=${PASSES} WARN=${WARNINGS} FAIL=0)"
