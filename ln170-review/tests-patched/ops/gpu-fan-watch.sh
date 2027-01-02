#!/usr/bin/env bash
# HaloMesh GPU workload fan and platform-profile watcher (Strix Halo / Framework EC).
#
# Ramps fw-ectool fan to 100% when GPU workload is active (gpu_busy_percent >= 20
# or hwmon temp >= 70 C), optionally sets platform_profile=performance, backs off
# to balanced if temp reaches --thermal-cap-c (default 90 C), and restores
# fw-ectool autofanctrl + balanced on idle or clean exit/SIGTERM.
#
# If fw-ectool is absent or fails, fan control is disabled with a single notice
# and the watcher keeps monitoring the thermal cap only.
# Install as /usr/local/sbin/halomesh-gpu-fan-watch with
# ops/systemd/halomesh-gpu-fan-watch.service.
set -euo pipefail

DRY_RUN=0
ONCE=0
INTERVAL=2
ACTIVE_BUSY_PCT=20
IDLE_BUSY_PCT=10
FAN_TEMP_C=70
HYSTERESIS_C=5
THERMAL_CAP_C=90
MANAGE_PROFILE=0
SYSFS_ROOT="${HALOMESH_SYSFS_ROOT:-/sys}"
FW_ECTOOL="${HALOMESH_FW_ECTOOL:-fw-ectool}"
PROFILE_PATH="${SYSFS_ROOT}/firmware/acpi/platform_profile"
PROFILE_CHOICES_PATH="${SYSFS_ROOT}/firmware/acpi/platform_profile_choices"

usage() {
  cat <<'EOF'
Usage: gpu-fan-watch.sh [--once] [--dry-run] [--interval SEC]
                        [--active-busy-pct N] [--idle-busy-pct N]
                        [--fan-temp-c C] [--thermal-cap-c C]
                        [--hysteresis-c C] [--set-profile]

Options:
  --once               Evaluate one sample and exit (cleanup restores defaults)
  --dry-run            Print planned commands without changing hardware state
  --interval SEC       Poll interval in seconds (default 2)
  --active-busy-pct N  Ramp fan at or above this gpu_busy_percent (default 20)
  --idle-busy-pct N    Return to idle below this busy percent (default 10)
  --fan-temp-c C       Ramp fan at or above this temperature (default 70)
  --thermal-cap-c C    Back platform_profile off to balanced at/above this temp
                       (default 90)
  --hysteresis-c C     Temperature hysteresis around thresholds (default 5)
  --set-profile        Also manage /sys/firmware/acpi/platform_profile
  -h, --help           Show this help
EOF
}

is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --once) ONCE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --set-profile) MANAGE_PROFILE=1; shift ;;
    --interval)
      [[ $# -ge 2 ]] || { echo "Error: --interval needs a value" >&2; exit 2; }
      INTERVAL="$2"; shift 2 ;;
    --active-busy-pct)
      [[ $# -ge 2 ]] || { echo "Error: --active-busy-pct needs a value" >&2; exit 2; }
      ACTIVE_BUSY_PCT="$2"; shift 2 ;;
    --idle-busy-pct)
      [[ $# -ge 2 ]] || { echo "Error: --idle-busy-pct needs a value" >&2; exit 2; }
      IDLE_BUSY_PCT="$2"; shift 2 ;;
    --fan-temp-c)
      [[ $# -ge 2 ]] || { echo "Error: --fan-temp-c needs a value" >&2; exit 2; }
      FAN_TEMP_C="$2"; shift 2 ;;
    --thermal-cap-c)
      [[ $# -ge 2 ]] || { echo "Error: --thermal-cap-c needs a value" >&2; exit 2; }
      THERMAL_CAP_C="$2"; shift 2 ;;
    --hysteresis-c)
      [[ $# -ge 2 ]] || { echo "Error: --hysteresis-c needs a value" >&2; exit 2; }
      HYSTERESIS_C="$2"; shift 2 ;;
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
  "fan_temp_c:${FAN_TEMP_C}" \
  "thermal_cap_c:${THERMAL_CAP_C}" \
  "hysteresis_c:${HYSTERESIS_C}"; do
  name="${kv%%:*}"
  val="${kv#*:}"
  is_uint "$val" || { echo "Error: ${name} must be a non-negative integer" >&2; exit 2; }
done
(( INTERVAL >= 1 )) || { echo "Error: --interval must be >= 1" >&2; exit 2; }
(( ACTIVE_BUSY_PCT <= 100 && IDLE_BUSY_PCT <= ACTIVE_BUSY_PCT )) \
  || { echo "Error: busy thresholds must satisfy 0 <= idle <= active <= 100" >&2; exit 2; }
(( THERMAL_CAP_C > FAN_TEMP_C && HYSTERESIS_C < FAN_TEMP_C )) \
  || { echo "Error: need thermal_cap_c > fan_temp_c > hysteresis_c" >&2; exit 2; }

declare -A NOTICED=()
log_msg() { printf 'halomesh-gpu-fan-watch: %s\n' "$*"; }
notice_once() {
  local key="$1"; shift
  if [[ -z "${NOTICED[$key]:-}" ]]; then
    NOTICED[$key]=1
    printf 'NOTICE: %s\n' "$*"
  fi
}

read_int() {
  local v=""
  if [[ -r "$1" ]]; then v="$(cat "$1" 2>/dev/null || true)"; fi
  if [[ "$v" =~ ^[0-9]+$ ]]; then printf '%s\n' "$v"; fi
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

sample_temp_mc() {
  local f d name v max=""
  for f in "$SYSFS_ROOT"/class/drm/card*/device/hwmon/hwmon*/temp*_input; do
    [[ -r "$f" ]] || continue
    v="$(read_int "$f")"
    [[ -n "$v" ]] || continue
    if [[ -z "$max" || "$v" -gt "$max" ]]; then max="$v"; fi
  done
  for d in "$SYSFS_ROOT"/class/hwmon/hwmon*; do
    [[ -r "$d/name" ]] || continue
    name="$(cat "$d/name" 2>/dev/null || true)"
    [[ "$name" == "k10temp" ]] || continue
    for f in "$d"/temp*_input; do
      [[ -r "$f" ]] || continue
      v="$(read_int "$f")"
      [[ -n "$v" ]] || continue
      if [[ -z "$max" || "$v" -gt "$max" ]]; then max="$v"; fi
    done
  done
  printf '%s\n' "${max:-}"
}

fw_ok=1
if command -v "$FW_ECTOOL" >/dev/null 2>&1; then
  :
else
  fw_ok=0
  notice_once fw_absent "fw-ectool not available; fan control disabled, monitoring thermal cap only"
fi

profile_ok=0
if [[ "$MANAGE_PROFILE" -eq 1 ]]; then
  if [[ -e "$PROFILE_PATH" ]]; then
    if [[ -w "$PROFILE_PATH" || "$DRY_RUN" -eq 1 ]]; then
      if [[ -r "$PROFILE_CHOICES_PATH" ]]; then
        choices="$(cat "$PROFILE_CHOICES_PATH" 2>/dev/null || true)"
        if [[ "$choices" == *balanced* && "$choices" == *performance* ]]; then
          profile_ok=1
        else
          notice_once profile_choices "platform_profile lacks balanced/performance choices (${choices}); profile control disabled"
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

fan_engaged=0
fan_touched=0
profile_touched=0
workload_active=0
thermal_backoff=0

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

write_profile() {
  local desired="$1" current=""
  if [[ -r "$PROFILE_PATH" ]]; then current="$(cat "$PROFILE_PATH" 2>/dev/null || true)"; fi
  if [[ -n "$current" && "$current" == "$desired" ]]; then return 0; fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf 'DRY-RUN: echo %q > %q\n' "$desired" "$PROFILE_PATH"
    return 0
  fi
  printf '+ echo %q > %q\n' "$desired" "$PROFILE_PATH"
  printf '%s\n' "$desired" > "$PROFILE_PATH"
}

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  if [[ "$fan_touched" -eq 1 && "$fw_ok" -eq 1 ]]; then
    if ! run_fw autofanctrl; then
      notice_once fw_restore_fail "fw-ectool autofanctrl failed during cleanup"
    fi
    fan_engaged=0
  fi
  if [[ "$profile_ok" -eq 1 && "$profile_touched" -eq 1 ]]; then
    if ! write_profile balanced; then
      notice_once profile_restore_fail "failed to restore platform_profile=balanced during cleanup"
    fi
  fi
  exit "$rc"
}
trap cleanup EXIT INT TERM

evaluate_tick() {
  local busy temp temp_c status
  local is_active=0 is_idle=0
  local fan_threshold_mc=$(( FAN_TEMP_C * 1000 ))
  local idle_temp_mc=$(( (FAN_TEMP_C - HYSTERESIS_C) * 1000 ))
  local cap_mc=$(( THERMAL_CAP_C * 1000 ))
  local cap_hyst_mc=$(( (THERMAL_CAP_C - HYSTERESIS_C) * 1000 ))

  busy="$(sample_busy)"
  temp="$(sample_temp_mc)"
  if [[ -z "$busy" && -z "$temp" ]]; then
    notice_once no_sysfs "no GPU busy/thermal sysfs found under ${SYSFS_ROOT}/class/drm; nothing to monitor"
    return 1
  fi

  temp_c=""
  if [[ -n "$temp" ]]; then temp_c=$(( temp / 1000 )); fi
  if [[ "$ONCE" -eq 1 ]]; then
    log_msg "sample busy=${busy:-?}% temp=${temp_c:-?}C"
  fi

  if [[ -n "$busy" && "$busy" -ge "$ACTIVE_BUSY_PCT" ]]; then is_active=1; fi
  if [[ -n "$temp" && "$temp" -ge "$fan_threshold_mc" ]]; then is_active=1; fi
  if [[ "$is_active" -eq 0 ]]; then
    if [[ ( -z "$busy" || "$busy" -lt "$IDLE_BUSY_PCT" ) && ( -z "$temp" || "$temp" -lt "$idle_temp_mc" ) ]]; then
      is_idle=1
    fi
  fi

  if [[ "$is_active" -eq 1 ]]; then
    workload_active=1
    if [[ "$fw_ok" -eq 1 && "$fan_engaged" -eq 0 ]]; then
      if run_fw fanduty 100; then
        fan_engaged=1
        fan_touched=1
        log_msg "GPU active (busy=${busy:-?}% temp=${temp_c:-?}C): fw-ectool fanduty 100"
      else
        fw_ok=0
        notice_once fw_fail "fw-ectool failed; fan control disabled, monitoring thermal cap only"
      fi
    fi
    if [[ -n "$temp" && "$temp" -ge "$cap_mc" ]]; then
      if [[ "$thermal_backoff" -eq 0 ]]; then
        thermal_backoff=1
        log_msg "GPU temp ${temp_c}C >= thermal cap ${THERMAL_CAP_C}C: backing platform_profile to balanced"
        if [[ "$profile_ok" -eq 1 ]]; then
          if write_profile balanced; then profile_touched=1; fi
        fi
      fi
    elif [[ "$thermal_backoff" -eq 1 && -n "$temp" && "$temp" -le "$cap_hyst_mc" ]]; then
      thermal_backoff=0
      log_msg "GPU temp ${temp_c}C <= $(( THERMAL_CAP_C - HYSTERESIS_C ))C: restoring platform_profile=performance"
      if [[ "$profile_ok" -eq 1 ]]; then
        if write_profile performance; then profile_touched=1; fi
      fi
    elif [[ "$profile_ok" -eq 1 && "$thermal_backoff" -eq 0 ]]; then
      if write_profile performance; then profile_touched=1; fi
    fi
  elif [[ "$is_idle" -eq 1 ]]; then
    if [[ "$workload_active" -eq 1 || "$fan_engaged" -eq 1 || "$profile_touched" -eq 1 || "$thermal_backoff" -eq 1 ]]; then
      status="GPU idle (busy=${busy:-?}% temp=${temp_c:-?}C): restoring defaults"
      if [[ "$fw_ok" -eq 1 && "$fan_engaged" -eq 1 ]]; then
        if run_fw autofanctrl; then
          fan_engaged=0
          fan_touched=0
          status="${status}, fw-ectool autofanctrl"
        else
          fw_ok=0
        fi
      fi
      if [[ "$profile_ok" -eq 1 ]]; then
        if write_profile balanced; then profile_touched=0; fi
      fi
      workload_active=0
      thermal_backoff=0
      log_msg "$status"
    fi
  fi
  return 0
}

if [[ "$ONCE" -eq 1 ]]; then
  evaluate_tick || true
  exit 0
fi

while :; do
  evaluate_tick || true
  sleep "$INTERVAL"
done
