#!/bin/sh
# Apply HaloMesh per-CPU PM QoS resume latency caps (C1 latency + 1 us, max 10 us).
# Installed to /usr/local/sbin/halomesh-latency-tune and run by
# halomesh-latency-tune.service so the caps survive reboots.
set -eu

HOT_CPUS="${HALOMESH_HOT_CPUS:-1,2,3,4}"
MAX_US="${HALOMESH_PMQOS_MAX_US:-10}"

case "$HOT_CPUS" in
  ''|*[!0-9,-]*)
    echo "halomesh-latency-tune: invalid HALOMESH_HOT_CPUS=$HOT_CPUS" >&2
    exit 2
    ;;
esac
case "$MAX_US" in
  ''|*[!0-9]*)
    echo "halomesh-latency-tune: invalid HALOMESH_PMQOS_MAX_US=$MAX_US" >&2
    exit 2
    ;;
esac

expand_cpus() {
  old_ifs=$IFS
  IFS=,
  for token in $1; do
    case "$token" in
      *-*)
        a=${token%%-*}
        b=${token##*-}
        if [ -n "$a" ] && [ -n "$b" ]; then
          c=$a
          while [ "$c" -le "$b" ]; do
            echo "$c"
            c=$((c + 1))
          done
        fi
        ;;
      *)
        if [ -n "$token" ]; then echo "$token"; fi
        ;;
    esac
  done
  IFS=$old_ifs
}

for cpu in $(expand_cpus "$HOT_CPUS"); do
  case "$cpu" in ''|*[!0-9]*) continue ;; esac
  pmfile="/sys/devices/system/cpu/cpu${cpu}/power/pm_qos_resume_latency_us"
  [ -e "$pmfile" ] || continue
  latfile="/sys/devices/system/cpu/cpu${cpu}/cpuidle/state1/latency"
  c1=1
  if [ -r "$latfile" ]; then
    raw=$(cat "$latfile" 2>/dev/null || echo 1)
    case "$raw" in
      ''|*[!0-9]*) c1=1 ;;
      *) c1=$raw ;;
    esac
  fi
  lat=$((c1 + 1))
  if [ "$lat" -gt "$MAX_US" ]; then lat=$MAX_US; fi
  echo "$lat" > "$pmfile"
  echo "halomesh-latency-tune: cpu${cpu} pm_qos_resume_latency_us=${lat} (C1=${c1}us)"
done
