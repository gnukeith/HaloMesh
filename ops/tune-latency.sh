#!/usr/bin/env bash
# HaloMesh compute-node latency tuning.
#
# Dry-run by default. --apply applies runtime knobs; --rollback --apply restores
# saved values. Covers only:
#   * per-CPU pm_qos_resume_latency_us = C1 latency + 1 on hot RDMA/gateway CPUs
#     (runtime now, plus persistent systemd oneshot halomesh-latency-tune.service)
#   * transparent_hugepage = madvise
#   * service-scoped GPU DPM (high on ExecStartPre, saved value on ExecStopPost)
set -euo pipefail

APPLY=0
ROLLBACK=0
SERVICE="halomesh-infer.service"
HOT_CPUS="${HALOMESH_HOT_CPUS:-1,2,3,4}"
GPU_MODE="high"
STATE_DIR="/var/lib/halomesh-latency"
HELPER="/usr/local/sbin/halomesh-gpu-dpm"
DROPIN_DIR=""
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
SCRIPT_DIR=$(dirname "$SCRIPT_PATH")
SYSTEMD_SRC_DIR="${SCRIPT_DIR}/systemd"
LATENCY_HELPER="/usr/local/sbin/halomesh-latency-tune"
LATENCY_UNIT="/etc/systemd/system/halomesh-latency-tune.service"
LATENCY_DEFAULTS="/etc/default/halomesh-latency"

usage() {
  cat <<'EOF'
Usage: tune-latency.sh [--apply] [--rollback] [--hot-cpus LIST]
                       [--service UNIT] [--gpu-mode high|floor]

Options:
  --apply          Execute changes (default is dry-run only)
  --rollback       Restore saved values / remove helper and drop-in
  --hot-cpus LIST  Comma-separated hot CPU IDs (default: HALOMESH_HOT_CPUS or 1,2,3,4)
  --service UNIT   Inference unit for the GPU DPM drop-in (default halomesh-infer.service)
  --gpu-mode MODE  high (default) or floor
  -h, --help       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) APPLY=1; shift ;;
    --rollback) ROLLBACK=1; shift ;;
    --hot-cpus)
      [[ $# -ge 2 ]] || { echo "Error: --hot-cpus needs a value" >&2; exit 2; }
      HOT_CPUS="$2"
      shift 2
      ;;
    --service)
      [[ $# -ge 2 ]] || { echo "Error: --service needs a value" >&2; exit 2; }
      SERVICE="$2"
      shift 2
      ;;
    --gpu-mode)
      [[ $# -ge 2 ]] || { echo "Error: --gpu-mode needs a value" >&2; exit 2; }
      GPU_MODE="$2"
      shift 2
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ "$GPU_MODE" == "high" || "$GPU_MODE" == "floor" ]] || { echo "Error: invalid --gpu-mode" >&2; exit 2; }
[[ "$SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*$ ]] || { echo "Error: invalid service" >&2; exit 2; }
[[ "$HOT_CPUS" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] || { echo "Error: invalid --hot-cpus list" >&2; exit 2; }

MODE=$([[ "$APPLY" -eq 1 ]] && echo APPLY || echo DRY-RUN)
DROPIN_DIR="/etc/systemd/system/${SERVICE}.d"

run_cmd() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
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

expand_cpus() {
  local token a b c
  IFS=',' read -r -a parts <<< "$1"
  for token in "${parts[@]}"; do
    if [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      a="${token%-*}"
      b="${token#*-}"
      for ((c=a; c<=b; c++)); do echo "$c"; done
    else
      echo "$token"
    fi
  done
}

find_gpu() {
  local d
  for d in /sys/class/drm/card*/device; do
    [[ -r "$d/pp_dpm_sclk" ]] || continue
    if [[ "$(cat "$d/vendor" 2>/dev/null || true)" == "0x1002" ]]; then
      echo "$d"
      return 0
    fi
  done
  return 1
}

apply_plan() {
  echo "HaloMesh latency tuning (mode=${MODE}, service=${SERVICE}, gpu_mode=${GPU_MODE})"
  run_cmd sudo install -d -m 0755 "$STATE_DIR"

  echo "# THP madvise"
  if [[ -r /sys/kernel/mm/transparent_hugepage/enabled ]]; then
    run_shell "awk '{for(i=1;i<=NF;i++) if(\$i ~ /^\[/) {gsub(/[\\[\\]]/,\"\",\$i); print \$i; exit}}' /sys/kernel/mm/transparent_hugepage/enabled > '${STATE_DIR}/thp_enabled' 2>/dev/null || true"
    run_cmd sudo sh -c "echo madvise > /sys/kernel/mm/transparent_hugepage/enabled"
  else
    echo "# transparent_hugepage not present; skip"
  fi

  echo "# Per-CPU PM QoS (C1 latency + 1, capped at 10 us)"
  local cpu c1 lat pmfile
  for cpu in $(expand_cpus "$HOT_CPUS"); do
    pmfile="/sys/devices/system/cpu/cpu${cpu}/power/pm_qos_resume_latency_us"
    if [[ ! -w "$pmfile" && ! -e "$pmfile" ]]; then
      echo "# cpu${cpu}: pm_qos unavailable; skip"
      continue
    fi
    c1=1
    if [[ -r "/sys/devices/system/cpu/cpu${cpu}/cpuidle/state1/latency" ]]; then
      c1=$(cat "/sys/devices/system/cpu/cpu${cpu}/cpuidle/state1/latency" 2>/dev/null || echo 1)
      [[ "$c1" =~ ^[0-9]+$ ]] || c1=1
    fi
    lat=$((c1 + 1))
    (( lat > 10 )) && lat=10
    run_shell "if [ ! -e '${STATE_DIR}/pm_qos_cpu${cpu}' ]; then cat '${pmfile}' > '${STATE_DIR}/pm_qos_cpu${cpu}' 2>/dev/null || true; fi"
    run_cmd sudo sh -c "echo ${lat} > '${pmfile}'"
    echo "# cpu${cpu}: pm_qos_resume_latency_us=${lat} (C1=${c1}us)"
  done

  echo "# Persistent per-CPU PM QoS systemd oneshot"
  if [[ ! -f "${SYSTEMD_SRC_DIR}/halomesh-latency-tune.sh" ||
        ! -f "${SYSTEMD_SRC_DIR}/halomesh-latency-tune.service" ]]; then
    echo "Error: missing systemd sources under ${SYSTEMD_SRC_DIR}" >&2
    exit 1
  fi
  run_cmd sudo install -m 0755 "${SYSTEMD_SRC_DIR}/halomesh-latency-tune.sh" "$LATENCY_HELPER"
  run_cmd sudo install -m 0644 "${SYSTEMD_SRC_DIR}/halomesh-latency-tune.service" "$LATENCY_UNIT"
  run_shell "printf 'HALOMESH_HOT_CPUS=%s\n' '${HOT_CPUS}' > '${LATENCY_DEFAULTS}' && chmod 0644 '${LATENCY_DEFAULTS}'"
  run_cmd sudo systemctl daemon-reload
  run_cmd sudo systemctl enable halomesh-latency-tune.service
  run_cmd sudo systemctl restart halomesh-latency-tune.service

  echo "# Service-scoped GPU DPM"
  local gpu="" original=""
  gpu=$(find_gpu || true)
  if [[ -z "$gpu" ]]; then
    echo "# no amdgpu card found; GPU DPM hook skipped"
    return 0
  fi
  original=$(cat "$gpu/power_dpm_force_performance_level" 2>/dev/null || echo auto)
  run_shell "printf '%s\n' '${original}' > '${STATE_DIR}/gpu_dpm_original'"
  local on_action off_action
  if [[ "$GPU_MODE" == "high" ]]; then
    on_action="echo high > '${gpu}/power_dpm_force_performance_level'"
  else
    on_action="echo manual > '${gpu}/power_dpm_force_performance_level'; echo '${GPU_FLOOR_LEVELS:-1 2}' > '${gpu}/pp_dpm_sclk'"
  fi
  off_action="v=\$(cat '${STATE_DIR}/gpu_dpm_original' 2>/dev/null || echo auto); echo \"\$v\" > '${gpu}/power_dpm_force_performance_level'"
  run_shell "cat > '${HELPER}' <<'HELPER'
#!/bin/sh
set -eu
case \"\${1:-}\" in
  on) ${on_action} ;;
  off) ${off_action} ;;
  *) echo 'usage: halomesh-gpu-dpm on|off' >&2; exit 2 ;;
esac
HELPER
chmod 0755 '${HELPER}'"
  run_cmd sudo install -d -m 0755 "$DROPIN_DIR"
  run_shell "cat > '${DROPIN_DIR}/20-latency-gpu.conf' <<UNIT
[Service]
ExecStartPre=+${HELPER} on
ExecStopPost=+${HELPER} off
UNIT
chmod 0644 '${DROPIN_DIR}/20-latency-gpu.conf'"
  if [[ "$APPLY" -eq 1 ]]; then
    sudo systemctl daemon-reload
  else
    echo "+ sudo systemctl daemon-reload"
  fi
  echo "# Saved GPU DPM original='${original}' (restored by ExecStopPost)"
}

rollback_plan() {
  echo "HaloMesh latency rollback (mode=${MODE})"
  echo "# Disable and remove persistent PM QoS oneshot"
  run_cmd sudo systemctl disable --now halomesh-latency-tune.service 2>/dev/null || true
  run_cmd sudo rm -f "$LATENCY_UNIT" "$LATENCY_HELPER" "$LATENCY_DEFAULTS"
  if [[ "$APPLY" -eq 1 ]]; then
    sudo systemctl daemon-reload
  else
    echo "+ sudo systemctl daemon-reload"
  fi
  echo "# Restore per-CPU PM QoS"
  local cpu pmfile
  for cpu in $(expand_cpus "$HOT_CPUS"); do
    pmfile="/sys/devices/system/cpu/cpu${cpu}/power/pm_qos_resume_latency_us"
    [[ -e "$pmfile" ]] || continue
    if [[ -f "${STATE_DIR}/pm_qos_cpu${cpu}" ]]; then
      local saved
      saved=$(cat "${STATE_DIR}/pm_qos_cpu${cpu}")
      run_cmd sudo sh -c "echo '${saved}' > '${pmfile}'"
    else
      run_cmd sudo sh -c "echo 'n/a' > '${pmfile}'"
    fi
    run_cmd sudo rm -f "${STATE_DIR}/pm_qos_cpu${cpu}" 2>/dev/null || true
  done
  if [[ -f "${STATE_DIR}/thp_enabled" ]]; then
    local thp
    thp=$(cat "${STATE_DIR}/thp_enabled")
    run_cmd sudo sh -c "echo '${thp}' > /sys/kernel/mm/transparent_hugepage/enabled"
    run_cmd sudo rm -f "${STATE_DIR}/thp_enabled" 2>/dev/null || true
  fi
  local gpu=""
  gpu=$(find_gpu || true)
  if [[ -n "$gpu" && -f "${STATE_DIR}/gpu_dpm_original" ]]; then
    local orig
    orig=$(cat "${STATE_DIR}/gpu_dpm_original")
    run_cmd sudo sh -c "echo '${orig}' > '${gpu}/power_dpm_force_performance_level'"
    run_cmd sudo rm -f "${STATE_DIR}/gpu_dpm_original" 2>/dev/null || true
  fi
  run_cmd sudo rm -f "${DROPIN_DIR}/20-latency-gpu.conf"
  run_cmd sudo rm -f "$HELPER"
  if [[ "$APPLY" -eq 1 ]]; then
    sudo rmdir --ignore-fail-on-non-empty "$DROPIN_DIR" 2>/dev/null || true
    sudo systemctl daemon-reload
  else
    echo "+ sudo rmdir --ignore-fail-on-non-empty ${DROPIN_DIR}"
    echo "+ sudo systemctl daemon-reload"
  fi
}

if [[ "$ROLLBACK" -eq 1 ]]; then
  rollback_plan
else
  apply_plan
  echo
  echo "=== Rollback plan (run with --rollback --apply to execute) ==="
  SAVED_APPLY=$APPLY
  APPLY=0
  MODE=DRY-RUN
  rollback_plan
  APPLY=$SAVED_APPLY
fi
