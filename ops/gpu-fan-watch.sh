#!/usr/bin/env bash
# HaloMesh thermal, acoustic fan-curve, and idle/active power watcher.
#
# Replaces binary 100% fan blasting with a stepped acoustic curve + asymmetric
# hysteresis across APU (amdgpu, k10temp, cros_ec cpu) and board/peripheral
# sensors (cros_ec VRM/DDR/ambient, Intel E810 ice hwmon, NVMe Composite).
# Optionally manages ACPI platform_profile (default balanced active / low-power
# idle) and dynamic idle power-down (GPU DPM auto<->high, CPU powersave + EPP,
# and per-CPU pm_qos C-state unlocking).
#
# Install as /usr/local/sbin/halomesh-gpu-fan-watch with
# ops/systemd/halomesh-gpu-fan-watch.service.
set -euo pipefail

DRY_RUN=0
ONCE=0
INTERVAL=1
ACTIVE_BUSY_PCT=15
IDLE_BUSY_PCT=5
IDLE_DELAY_SEC=10
IDLE_FAN_DUTY="25"
FAN_TEMP_C=62
HYSTERESIS_C=6
THERMAL_CAP_C=86
BOARD_WARN_C=68
BOARD_HIGH_C=76
BOARD_CRIT_C=82
MANAGE_PROFILE=0
ACTIVE_PROFILE="balanced"
IDLE_PROFILE="low-power"
MANAGE_IDLE_POWER=0
HOT_CPUS="${HALOMESH_HOT_CPUS:-1,2,3,4}"
MAX_TICKS="${HALOMESH_MAX_TICKS:-0}"
SYSFS_ROOT="${HALOMESH_SYSFS_ROOT:-/sys}"
FW_ECTOOL="${HALOMESH_FW_ECTOOL:-fw-ectool}"
PROFILE_PATH="${SYSFS_ROOT}/firmware/acpi/platform_profile"
PROFILE_CHOICES_PATH="${SYSFS_ROOT}/firmware/acpi/platform_profile_choices"

usage() {
  cat <<'EOF'
Usage: gpu-fan-watch.sh [options]

Options:
  --once                  Evaluate one sample and exit (cleanup restores defaults)
  --dry-run               Print planned commands without changing hardware state
  --interval SEC          Poll interval in seconds (default 1)
  --active-busy-pct N     Enter active state at/above this gpu_busy_percent (default 15)
  --idle-busy-pct N       Count toward idle below this busy percent (default 5)
  --idle-delay-sec N      Consecutive idle seconds before deep idle power-down (default 10)
  --idle-fan-duty N|auto  Idle fan duty % floor (default 25) or 'auto' for EC autofanctrl
  --fan-temp-c C          APU temp to step above idle fan duty (default 62)
  --thermal-cap-c C       APU temp to back off active platform_profile (default 86)
  --hysteresis-c C        Temp hysteresis for step-down / backoff release (default 6)
  --board-warn-c C        Board/VRM/DDR/NIC/NVMe temp for >=55% fan (default 68)
  --board-high-c C        Board/VRM/DDR/NIC/NVMe temp for >=70% fan (default 76)
  --board-crit-c C        Board/VRM/DDR/NIC/NVMe temp for 100% failsafe (default 82)
  --set-profile           Manage /sys/firmware/acpi/platform_profile
  --active-profile NAME   Active platform_profile: low-power|balanced|performance (default balanced)
  --idle-profile NAME     Idle platform_profile: low-power|balanced (default low-power)
  --manage-idle-power     Dynamically manage GPU DPM, CPU governor/EPP, and per-CPU pm_qos
  --hot-cpus LIST         Comma/range CPU list to cap pm_qos when active (default 1,2,3,4)
  -h, --help              Show this help
EOF
}

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --once) ONCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --set-profile) MANAGE_PROFILE=1; shift ;;
    --manage-idle-power) MANAGE_IDLE_POWER=1; shift ;;
    --interval)
      [[ $# -ge 2 ]] || { echo "Error: --interval needs a value" >&2; exit 2; }
      INTERVAL="$2"; shift 2 ;;
    --active-busy-pct)
      [[ $# -ge 2 ]] || { echo "Error: --active-busy-pct needs a value" >&2; exit 2; }
      ACTIVE_BUSY_PCT="$2"; shift 2 ;;
    --idle-busy-pct)
      [[ $# -ge 2 ]] || { echo "Error: --idle-busy-pct needs a value" >&2; exit 2; }
      IDLE_BUSY_PCT="$2"; shift 2 ;;
    --idle-delay-sec)
      [[ $# -ge 2 ]] || { echo "Error: --idle-delay-sec needs a value" >&2; exit 2; }
      IDLE_DELAY_SEC="$2"; shift 2 ;;
    --idle-fan-duty)
      [[ $# -ge 2 ]] || { echo "Error: --idle-fan-duty needs a value" >&2; exit 2; }
      IDLE_FAN_DUTY="$2"; shift 2 ;;
    --fan-temp-c)
      [[ $# -ge 2 ]] || { echo "Error: --fan-temp-c needs a value" >&2; exit 2; }
      FAN_TEMP_C="$2"; shift 2 ;;
    --thermal-cap-c)
      [[ $# -ge 2 ]] || { echo "Error: --thermal-cap-c needs a value" >&2; exit 2; }
      THERMAL_CAP_C="$2"; shift 2 ;;
    --hysteresis-c)
      [[ $# -ge 2 ]] || { echo "Error: --hysteresis-c needs a value" >&2; exit 2; }
      HYSTERESIS_C="$2"; shift 2 ;;
    --board-warn-c)
      [[ $# -ge 2 ]] || { echo "Error: --board-warn-c needs a value" >&2; exit 2; }
      BOARD_WARN_C="$2"; shift 2 ;;
    --board-high-c)
      [[ $# -ge 2 ]] || { echo "Error: --board-high-c needs a value" >&2; exit 2; }
      BOARD_HIGH_C="$2"; shift 2 ;;
    --board-crit-c)
      [[ $# -ge 2 ]] || { echo "Error: --board-crit-c needs a value" >&2; exit 2; }
      BOARD_CRIT_C="$2"; shift 2 ;;
    --active-profile)
      [[ $# -ge 2 ]] || { echo "Error: --active-profile needs a value" >&2; exit 2; }
      ACTIVE_PROFILE="$2"; shift 2 ;;
    --idle-profile)
      [[ $# -ge 2 ]] || { echo "Error: --idle-profile needs a value" >&2; exit 2; }
      IDLE_PROFILE="$2"; shift 2 ;;
    --hot-cpus)
      [[ $# -ge 2 ]] || { echo "Error: --hot-cpus needs a value" >&2; exit 2; }
      HOT_CPUS="$2"; shift 2 ;;
    -h|--help)
      usage
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

for kv in \
  "interval:${INTERVAL}" \
  "active_busy_pct:${ACTIVE_BUSY_PCT}" \
  "idle_busy_pct:${IDLE_BUSY_PCT}" \
  "idle_delay_sec:${IDLE_DELAY_SEC}" \
  "fan_temp_c:${FAN_TEMP_C}" \
  "thermal_cap_c:${THERMAL_CAP_C}" \
  "hysteresis_c:${HYSTERESIS_C}" \
  "board_warn_c:${BOARD_WARN_C}" \
  "board_high_c:${BOARD_HIGH_C}" \
  "board_crit_c:${BOARD_CRIT_C}" \
  "max_ticks:${MAX_TICKS}"; do
  name="${kv%%:*}"
  val="${kv#*:}"
  is_uint "$val" || { echo "Error: ${name} must be a non-negative integer" >&2; exit 2; }
done
if [[ "$IDLE_FAN_DUTY" != "auto" ]]; then
  is_uint "$IDLE_FAN_DUTY" && (( IDLE_FAN_DUTY >= 10 && IDLE_FAN_DUTY <= 60 )) \
    || { echo "Error: --idle-fan-duty must be 'auto' or an integer in 10..60" >&2; exit 2; }
fi
[[ "$ACTIVE_PROFILE" == "low-power" || "$ACTIVE_PROFILE" == "balanced" || "$ACTIVE_PROFILE" == "performance" ]] \
  || { echo "Error: invalid --active-profile (${ACTIVE_PROFILE})" >&2; exit 2; }
[[ "$IDLE_PROFILE" == "low-power" || "$IDLE_PROFILE" == "balanced" ]] \
  || { echo "Error: invalid --idle-profile (${IDLE_PROFILE})" >&2; exit 2; }
[[ "$HOT_CPUS" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]] \
  || { echo "Error: invalid --hot-cpus (${HOT_CPUS})" >&2; exit 2; }
(( INTERVAL >= 1 || MAX_TICKS > 0 )) || { echo "Error: --interval must be >= 1" >&2; exit 2; }
(( ACTIVE_BUSY_PCT <= 100 && IDLE_BUSY_PCT <= ACTIVE_BUSY_PCT )) \
  || { echo "Error: busy thresholds must satisfy 0 <= idle <= active <= 100" >&2; exit 2; }
(( THERMAL_CAP_C > FAN_TEMP_C && HYSTERESIS_C < FAN_TEMP_C )) \
  || { echo "Error: need thermal_cap_c > fan_temp_c > hysteresis_c" >&2; exit 2; }
(( BOARD_CRIT_C > BOARD_HIGH_C && BOARD_HIGH_C > BOARD_WARN_C )) \
  || { echo "Error: need board_crit_c > board_high_c > board_warn_c" >&2; exit 2; }

declare -A NOTICED=()
declare -A HOT_CPU_SET=()
log_msg() { printf 'halomesh-gpu-fan-watch: %s\n' "$*"; }
notice_once() {
  local key="$1"; shift
  if [[ -z "${NOTICED[$key]:-}" ]]; then
    NOTICED[$key]=1
    printf 'NOTICE: %s\n' "$*"
  fi
}

expand_hot_cpus() {
  local token a b c
  local -a parts=()
  IFS=',' read -r -a parts <<< "$1"
  for token in "${parts[@]}"; do
    if [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      a="${BASH_REMATCH[1]}"
      b="${BASH_REMATCH[2]}"
      for ((c=a; c<=b; c++)); do HOT_CPU_SET["$c"]=1; done
    elif [[ "$token" =~ ^[0-9]+$ ]]; then
      HOT_CPU_SET["$token"]=1
    fi
  done
}
expand_hot_cpus "$HOT_CPUS"

read_int() {
  local v=""
  if [[ -r "$1" ]]; then v="$(cat "$1" 2>/dev/null || true)"; fi
  if [[ "$v" =~ ^-?[0-9]+$ ]]; then printf '%s\n' "$v"; fi
}

sample_busy() {
  local f v max=""
  for f in "$SYSFS_ROOT"/class/drm/card*/device/gpu_busy_percent; do
    [[ -r "$f" ]] || continue
    v="$(read_int "$f")"
    [[ -n "$v" ]] || continue
    if [[ -z "$max" || "$v" -gt "$max" ]]; then max="$v"; fi
  done
  printf '%s\n' "${max:-}"
}

# Reads max APU temperature (amdgpu edge, k10temp Tctl, cros_ec cpu@*) and
# max board/peripheral temperature (cros_ec VRM/DDR/ambient, ice E810, nvme Composite)
# in millidegrees C, setting globals SAMPLE_APU_MC and SAMPLE_BOARD_MC.
SAMPLE_APU_MC=""
SAMPLE_BOARD_MC=""
sample_temps_mc() {
  local f d name label v apu="" board=""
  for f in "$SYSFS_ROOT"/class/drm/card*/device/hwmon/hwmon*/temp*_input; do
    [[ -r "$f" ]] || continue
    v="$(read_int "$f")"
    [[ -n "$v" ]] || continue
    if [[ -z "$apu" || "$v" -gt "$apu" ]]; then apu="$v"; fi
  done
  for d in "$SYSFS_ROOT"/class/hwmon/hwmon*; do
    [[ -r "$d/name" ]] || continue
    name="$(cat "$d/name" 2>/dev/null || true)"
    case "$name" in
      k10temp)
        for f in "$d"/temp*_input; do
          [[ -r "$f" ]] || continue
          v="$(read_int "$f")"
          [[ -n "$v" ]] || continue
          if [[ -z "$apu" || "$v" -gt "$apu" ]]; then apu="$v"; fi
        done
        ;;
      ice)
        for f in "$d"/temp*_input; do
          [[ -r "$f" ]] || continue
          v="$(read_int "$f")"
          [[ -n "$v" ]] || continue
          if [[ -z "$board" || "$v" -gt "$board" ]]; then board="$v"; fi
        done
        ;;
      nvme)
        for f in "$d"/temp*_input; do
          [[ -r "$f" ]] || continue
          label=""
          if [[ -r "${f%_input}_label" ]]; then
            label="$(cat "${f%_input}_label" 2>/dev/null || true)"
          fi
          # Only track Composite (or unlabeled temp1) to avoid vendor sensors with odd scales.
          if [[ -n "$label" && "$label" != "Composite" ]]; then continue; fi
          v="$(read_int "$f")"
          [[ -n "$v" ]] || continue
          if [[ -z "$board" || "$v" -gt "$board" ]]; then board="$v"; fi
        done
        ;;
      cros_ec)
        for f in "$d"/temp*_input; do
          [[ -r "$f" ]] || continue
          v="$(read_int "$f")"
          [[ -n "$v" ]] || continue
          label=""
          if [[ -r "${f%_input}_label" ]]; then
            label="$(cat "${f%_input}_label" 2>/dev/null || true)"
          fi
          case "$label" in
            cpu@*|cpu_virtual@*)
              if [[ -z "$apu" || "$v" -gt "$apu" ]]; then apu="$v"; fi
              ;;
            *)
              if [[ -z "$board" || "$v" -gt "$board" ]]; then board="$v"; fi
              ;;
          esac
        done
        ;;
    esac
  done
  SAMPLE_APU_MC="$apu"
  SAMPLE_BOARD_MC="$board"
}

find_gpu_dpm_path() {
  local d
  for d in "$SYSFS_ROOT"/class/drm/card*/device; do
    [[ -r "$d/pp_dpm_sclk" && -e "$d/power_dpm_force_performance_level" ]] || continue
    if [[ ! -r "$d/vendor" || "$(cat "$d/vendor" 2>/dev/null || true)" == "0x1002" ]]; then
      printf '%s\n' "$d/power_dpm_force_performance_level"
      return 0
    fi
  done
  return 1
}

fw_ok=1
if ! command -v "$FW_ECTOOL" >/dev/null 2>&1; then
  fw_ok=0
  notice_once fw_absent "fw-ectool not available; fan control disabled, monitoring power/thermal caps only"
fi

profile_ok=0
profile_choices=""
if [[ "$MANAGE_PROFILE" -eq 1 ]]; then
  if [[ -e "$PROFILE_PATH" ]]; then
    if [[ -w "$PROFILE_PATH" || "$DRY_RUN" -eq 1 ]]; then
      if [[ -r "$PROFILE_CHOICES_PATH" ]]; then
        profile_choices="$(cat "$PROFILE_CHOICES_PATH" 2>/dev/null || true)"
        if [[ " ${profile_choices} " == *" ${ACTIVE_PROFILE} "* ]]; then
          profile_ok=1
        else
          notice_once profile_choices "platform_profile lacks ${ACTIVE_PROFILE} (${profile_choices}); profile control disabled"
        fi
      else
        profile_ok=1
      fi
    else
      notice_once profile_ro "platform_profile at ${PROFILE_PATH} is not writable; profile control disabled"
    fi
  else
    notice_once profile_absent "platform_profile not exposed at ${PROFILE_PATH}; profile control disabled"
  fi
fi

profile_has_choice() {
  [[ -z "$profile_choices" || " ${profile_choices} " == *" ${1} "* ]]
}

GPU_DPM_PATH="$(find_gpu_dpm_path || true)"

fan_duty_current="auto"
fan_tier=0
fan_touched=0
profile_touched=0
idle_power_touched=0
power_mode=""
thermal_backoff=0
idle_streak=0

write_sysfs_if_changed() {
  local path="$1" desired="$2" current=""
  [[ -e "$path" ]] || return 1
  if [[ -r "$path" ]]; then current="$(cat "$path" 2>/dev/null || true)"; fi
  if [[ -n "$current" && "$current" == "$desired" ]]; then return 0; fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'DRY-RUN: echo %q > %q\n' "$desired" "$path"
    return 0
  fi
  if [[ ! -w "$path" ]]; then return 1; fi
  printf '%s\n' "$desired" > "$path" 2>/dev/null || return 1
}

run_fw() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'DRY-RUN:'
    printf ' %q' "$FW_ECTOOL" "$@"
    printf '\n'
    return 0
  fi
  printf '+'
  printf ' %q' "$FW_ECTOOL" "$@"
  printf '\n'
  "$FW_ECTOOL" "$@"
}

apply_fan_duty() {
  local desired="$1"
  [[ "$fw_ok" -eq 1 ]] || return 0
  [[ "$desired" == "$fan_duty_current" ]] && return 0
  if [[ "$desired" == "auto" ]]; then
    if run_fw autofanctrl; then
      fan_duty_current="auto"
      fan_touched=0
      return 0
    fi
    fw_ok=0
    notice_once fw_fail "fw-ectool autofanctrl failed; disabling fan control"
    return 1
  fi
  if run_fw fanduty "$desired"; then
    fan_duty_current="$desired"
    fan_touched=1
    return 0
  fi
  # If a manual fanduty call fails, try returning control to EC so fans never stay stuck low.
  run_fw autofanctrl >/dev/null 2>&1 || true
  fan_duty_current="auto"
  fan_touched=0
  fw_ok=0
  notice_once fw_fail "fw-ectool fanduty ${desired} failed; reverted to autofanctrl and disabled fan control"
  return 1
}

write_profile() {
  local desired="$1"
  [[ "$profile_ok" -eq 1 ]] || return 0
  profile_has_choice "$desired" || return 0
  local current=""
  if [[ -r "$PROFILE_PATH" ]]; then current="$(cat "$PROFILE_PATH" 2>/dev/null || true)"; fi
  if [[ -n "$current" && "$current" == "$desired" ]]; then return 0; fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'DRY-RUN: echo %q > %q\n' "$desired" "$PROFILE_PATH"
    profile_touched=1
    return 0
  fi
  printf '+ echo %q > %q\n' "$desired" "$PROFILE_PATH"
  if printf '%s\n' "$desired" > "$PROFILE_PATH"; then
    profile_touched=1
    return 0
  fi
  return 1
}

apply_cpu_power_state() {
  local mode="$1" cpu_dir cpu gov_path epp_path pmqos_path latfile c1 lat target_epp
  [[ "$MANAGE_IDLE_POWER" -eq 1 ]] || return 0
  if [[ "$mode" == "active" ]]; then
    target_epp="balance_performance"
  else
    target_epp="balance_power"
  fi
  for cpu_dir in "$SYSFS_ROOT"/devices/system/cpu/cpu[0-9]*; do
    [[ -d "$cpu_dir" ]] || continue
    cpu="${cpu_dir##*/cpu}"
    [[ "$cpu" =~ ^[0-9]+$ ]] || continue
    gov_path="${cpu_dir}/cpufreq/scaling_governor"
    epp_path="${cpu_dir}/cpufreq/energy_performance_preference"
    pmqos_path="${cpu_dir}/power/pm_qos_resume_latency_us"
    # Always use powersave under amd-pstate-epp so EPP controls frequency scaling.
    if [[ -e "$gov_path" ]]; then
      write_sysfs_if_changed "$gov_path" "powersave" || true
    fi
    if [[ -e "$epp_path" ]]; then
      write_sysfs_if_changed "$epp_path" "$target_epp" || true
    fi
    if [[ -e "$pmqos_path" ]]; then
      if [[ "$mode" == "active" && -n "${HOT_CPU_SET[$cpu]:-}" ]]; then
        c1=1
        latfile="${cpu_dir}/cpuidle/state1/latency"
        if [[ -r "$latfile" ]]; then
          c1="$(read_int "$latfile")"
          [[ -n "$c1" ]] || c1=1
        fi
        lat=$(( c1 + 1 ))
        (( lat > 10 )) && lat=10
        write_sysfs_if_changed "$pmqos_path" "$lat" || true
      else
        write_sysfs_if_changed "$pmqos_path" "n/a" || true
      fi
    fi
  done
  idle_power_touched=1
}

apply_power_mode() {
  local desired="$1"
  [[ "$MANAGE_IDLE_POWER" -eq 1 ]] || return 0
  [[ "$desired" == "$power_mode" ]] && return 0
  if [[ "$desired" == "active" ]]; then
    if [[ -n "$GPU_DPM_PATH" ]]; then
      write_sysfs_if_changed "$GPU_DPM_PATH" "high" || notice_once dpm_fail "failed to write GPU DPM ${GPU_DPM_PATH}"
    fi
    apply_cpu_power_state active
    power_mode="active"
    log_msg "power mode -> active (gpu_dpm=high, cpu_epp=balance_performance, hot_cpus=${HOT_CPUS})"
  else
    if [[ -n "$GPU_DPM_PATH" ]]; then
      write_sysfs_if_changed "$GPU_DPM_PATH" "auto" || notice_once dpm_fail "failed to write GPU DPM ${GPU_DPM_PATH}"
    fi
    apply_cpu_power_state idle
    power_mode="idle"
    log_msg "power mode -> idle (gpu_dpm=auto, cpu_epp=balance_power, pm_qos=n/a)"
  fi
}

# Stepped acoustic fan tiers (defaults with fan_temp_c=62):
#   tier 0: idle floor (default 25% or auto)
#   tier 1: 40% (active GPU or APU >= t1 [62 C])
#   tier 2: 55% (APU >= t2 [70 C] or board >= board_warn_c [68 C])
#   tier 3: 70% (APU >= t3 [76 C] or board >= board_high_c [76 C])
#   tier 4: 85% (APU >= t4 [82 C])
#   tier 5: 100% emergency failsafe (APU >= t5 [88 C, capped <=90 C] or board >= board_crit_c [82 C])
T1_C=$FAN_TEMP_C
T2_C=$(( FAN_TEMP_C + 8 ))
T3_C=$(( FAN_TEMP_C + 14 ))
T4_C=$(( FAN_TEMP_C + 20 ))
T5_C=$(( FAN_TEMP_C + 26 ))
(( T5_C > 90 )) && T5_C=90
(( T4_C >= T5_C )) && T4_C=$(( T5_C - 4 ))
(( T3_C >= T4_C )) && T3_C=$(( T4_C - 4 ))
(( T2_C >= T3_C )) && T2_C=$(( T3_C - 4 ))
(( T1_C >= T2_C )) && T1_C=$(( T2_C - 4 ))

compute_target_fan_tier() {
  local is_active="$1" apu_c="$2" board_c="$3"
  local up_tier=0 down_floor=0

  # Immediate step-up thresholds.
  if [[ -n "$apu_c" ]]; then
    if (( apu_c >= T5_C )); then up_tier=5
    elif (( apu_c >= T4_C )); then up_tier=4
    elif (( apu_c >= T3_C )); then up_tier=3
    elif (( apu_c >= T2_C )); then up_tier=2
    elif (( apu_c >= T1_C )); then up_tier=1
    fi
  fi
  if [[ "$is_active" -eq 1 && "$up_tier" -lt 1 ]]; then
    up_tier=1
  fi
  if [[ -n "$board_c" ]]; then
    if (( board_c >= BOARD_CRIT_C && up_tier < 5 )); then up_tier=5
    elif (( board_c >= BOARD_HIGH_C && up_tier < 3 )); then up_tier=3
    elif (( board_c >= BOARD_WARN_C && up_tier < 2 )); then up_tier=2
    fi
  fi

  if (( up_tier >= fan_tier )); then
    printf '%s\n' "$up_tier"
    return 0
  fi

  # Hysteresis on step-down prevents acoustic hunting; never exceeds current fan_tier.
  if [[ -n "$apu_c" ]]; then
    if (( apu_c > T5_C - HYSTERESIS_C )); then down_floor=5
    elif (( apu_c > T4_C - HYSTERESIS_C )); then down_floor=4
    elif (( apu_c > T3_C - HYSTERESIS_C )); then down_floor=3
    elif (( apu_c > T2_C - HYSTERESIS_C )); then down_floor=2
    elif (( apu_c > T1_C - HYSTERESIS_C )); then down_floor=1
    fi
  fi
  if [[ "$is_active" -eq 1 && "$down_floor" -lt 1 ]]; then
    down_floor=1
  fi
  if [[ -n "$board_c" ]]; then
    if (( board_c > BOARD_CRIT_C - HYSTERESIS_C && down_floor < 5 )); then down_floor=5
    elif (( board_c > BOARD_HIGH_C - HYSTERESIS_C && down_floor < 3 )); then down_floor=3
    elif (( board_c > BOARD_WARN_C - HYSTERESIS_C && down_floor < 2 )); then down_floor=2
    fi
  fi
  (( down_floor > fan_tier )) && down_floor=$fan_tier

  if (( down_floor > up_tier )); then
    printf '%s\n' "$down_floor"
  else
    printf '%s\n' "$up_tier"
  fi
}

tier_to_duty() {
  case "$1" in
    0) printf '%s\n' "$IDLE_FAN_DUTY" ;;
    1) printf '40\n' ;;
    2) printf '55\n' ;;
    3) printf '70\n' ;;
    4) printf '85\n' ;;
    *) printf '100\n' ;;
  esac
}

backoff_profile_for() {
  case "$1" in
    performance) printf 'balanced\n' ;;
    balanced)
      if profile_has_choice "low-power"; then
        printf 'low-power\n'
      else
        printf 'balanced\n'
      fi
      ;;
    *) printf 'low-power\n' ;;
  esac
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ "$fan_touched" -eq 1 && "$fw_ok" -eq 1 ]]; then
    if ! run_fw autofanctrl; then
      notice_once fw_restore_fail "fw-ectool autofanctrl failed during cleanup"
    fi
    fan_duty_current="auto"
  fi
  if [[ "$profile_ok" -eq 1 && "$profile_touched" -eq 1 ]]; then
    write_profile balanced || notice_once profile_restore_fail "failed to restore platform_profile=balanced during cleanup"
  fi
  if [[ "$MANAGE_IDLE_POWER" -eq 1 && "$idle_power_touched" -eq 1 ]]; then
    if [[ -n "$GPU_DPM_PATH" ]]; then
      write_sysfs_if_changed "$GPU_DPM_PATH" "auto" || true
    fi
    apply_cpu_power_state active
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

evaluate_tick() {
  local busy apu_c="" board_c="" is_active=0 is_idle_sample=0
  local new_tier desired_duty backoff_prof

  busy="$(sample_busy)"
  sample_temps_mc
  if [[ -z "$busy" && -z "$SAMPLE_APU_MC" && -z "$SAMPLE_BOARD_MC" ]]; then
    notice_once no_sysfs "no GPU busy/thermal sysfs found under ${SYSFS_ROOT}; nothing to monitor"
    return 1
  fi

  if [[ -n "$SAMPLE_APU_MC" ]]; then apu_c=$(( SAMPLE_APU_MC / 1000 )); fi
  if [[ -n "$SAMPLE_BOARD_MC" ]]; then board_c=$(( SAMPLE_BOARD_MC / 1000 )); fi
  if [[ "$ONCE" -eq 1 ]]; then
    log_msg "sample busy=${busy:-?}% apu=${apu_c:-?}C board=${board_c:-?}C"
  fi

  if [[ -n "$busy" && "$busy" -ge "$ACTIVE_BUSY_PCT" ]]; then
    is_active=1
  elif [[ "$power_mode" == "active" && -n "$busy" && "$busy" -ge "$IDLE_BUSY_PCT" ]]; then
    is_active=1
  fi

  # Power-down idle tracks GPU busy only so a warm idle APU still drops DPM/profile
  # to cool down faster while the fan curve keeps cooling it until temps drop.
  if [[ "$is_active" -eq 0 && ( -z "$busy" || "$busy" -lt "$IDLE_BUSY_PCT" ) ]]; then
    is_idle_sample=1
  fi

  # Track idle grace window before entering deep idle power-down.
  if [[ "$is_active" -eq 1 ]]; then
    idle_streak=0
    apply_power_mode active
  elif [[ "$is_idle_sample" -eq 1 ]]; then
    idle_streak=$(( idle_streak + (INTERVAL > 0 ? INTERVAL : 1) ))
    if (( idle_streak >= IDLE_DELAY_SEC || ONCE == 1 )); then
      apply_power_mode idle
      thermal_backoff=0
      if [[ "$profile_ok" -eq 1 ]]; then
        write_profile "$IDLE_PROFILE" || true
      fi
    fi
  else
    idle_streak=0
  fi

  # Manage active thermal profile cap (with hysteresis).
  if [[ "$profile_ok" -eq 1 && "$power_mode" != "idle" ]]; then
    if [[ -n "$apu_c" && "$apu_c" -ge "$THERMAL_CAP_C" ]]; then
      if [[ "$thermal_backoff" -eq 0 ]]; then
        thermal_backoff=1
        backoff_prof="$(backoff_profile_for "$ACTIVE_PROFILE")"
        log_msg "APU temp ${apu_c}C >= cap ${THERMAL_CAP_C}C: backing platform_profile to ${backoff_prof}"
        write_profile "$backoff_prof" || true
      fi
    elif [[ "$thermal_backoff" -eq 1 && -n "$apu_c" && "$apu_c" -le $(( THERMAL_CAP_C - HYSTERESIS_C )) ]]; then
      thermal_backoff=0
      log_msg "APU temp ${apu_c}C <= $(( THERMAL_CAP_C - HYSTERESIS_C ))C: restoring platform_profile=${ACTIVE_PROFILE}"
      write_profile "$ACTIVE_PROFILE" || true
    elif [[ "$thermal_backoff" -eq 0 && "$is_active" -eq 1 ]]; then
      write_profile "$ACTIVE_PROFILE" || true
    fi
  fi

  # Apply stepped fan curve across APU + board/NIC/NVMe sensors.
  new_tier="$(compute_target_fan_tier "$is_active" "$apu_c" "$board_c")"
  if [[ "$new_tier" != "$fan_tier" || ( "$new_tier" -eq 0 && "$fan_duty_current" == "auto" && "$IDLE_FAN_DUTY" != "auto" ) ]]; then
    desired_duty="$(tier_to_duty "$new_tier")"
    if apply_fan_duty "$desired_duty"; then
      fan_tier="$new_tier"
      log_msg "fan tier ${fan_tier} -> duty=${desired_duty}% (busy=${busy:-?}% apu=${apu_c:-?}C board=${board_c:-?}C)"
    fi
  fi
  return 0
}

if [[ "$ONCE" -eq 1 ]]; then
  evaluate_tick || true
  exit 0
fi

ticks=0
while :; do
  evaluate_tick || true
  ticks=$(( ticks + 1 ))
  if (( MAX_TICKS > 0 && ticks >= MAX_TICKS )); then
    break
  fi
  if (( INTERVAL > 0 )); then
    sleep "$INTERVAL"
  fi
done
