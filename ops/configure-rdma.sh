#!/usr/bin/env bash
# Configure Intel E810-CAM2 RoCE v2 fabric ports for HaloMesh.
#
# Dry-run by default: prints the exact commands and does not touch the host.
# Pass --apply to execute. Use --rollback [--apply] to undo the RDMA host config.
#
# Ordering is idempotent: fw-lldp-agent off, PFC off, then LFC off, then
# DSCP/PFC/ETS. ice rejects ethtool -A while PFC is enabled.
set -euo pipefail

APPLY=0
ROLLBACK=0
NO_STOP_SERVICE=0
SERVICE="halomesh-infer.service"
BOOTSTRAP_PORT=29500
INTERFACES=()
PEER_IPS=()
PEER_MACS=()
LAN_IFACE=""
API_PORT=""
ROLE="gateway"
IRQ_CPUS=""
DISABLE_IRQBALANCE=0
RXE_LOW_LATENCY=0
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
STATE_DIR="/var/lib/halomesh/rdma"
UNIT_FILE="/etc/systemd/system/halomesh-rdma.service"

usage() {
  cat <<'EOF'
Usage: configure-rdma.sh --iface <netdev> [--iface <netdev> ...]
                         [--peer-ip <ip> ...] [--peer-mac <mac> ...]
                         [--lan-iface <netdev>] [--bootstrap-port N]
                         [--service <systemd-unit>] [--role gateway|worker]
                         [--irq-cpus LIST] [--disable-irqbalance]
                         [--rxe-low-latency] [--rollback] [--apply]
                         [--no-stop-service]

Options:
  --iface <netdev>       Fabric netdev (repeatable; one per E810 port)
  --peer-ip <ipv4>       Fabric peer address for static ARP pinning (repeatable)
  --peer-mac <mac>       Fabric peer MAC paired with --peer-ip (repeatable)
  --lan-iface <netdev>   Optional management/LAN netdev for firewall hardening
  --bootstrap-port <N>   Authenticated bootstrap TCP port (default 29500)
  --api-port <N>         LAN API port to explicitly preserve (never blocked)
  --service <unit>       Inference systemd unit for LimitMEMLOCK + ordering
  --role <role>          gateway (default): pin NIC IRQs to Core 0 + SMT sibling;
                         worker: Cores 0-1 + their SMT siblings
  --irq-cpus LIST        Explicit comma-separated IRQ housekeeping CPUs (overrides role default)
  --disable-irqbalance   Stop and disable irqbalance so IRQ affinity pinning sticks
  --rxe-low-latency      Soft-RoCE (rxe) only: apply ethtool -C <iface> adaptive-rx off
                         rx-usecs 0 (no effect on hardware irdma polling)
  --no-stop-service      Boot mode: do not stop the inference unit
  --rollback             Show/execute the rollback plan instead of apply
  --apply                Execute the commands (default is dry-run only)
  -h, --help             Show this help

No IP addresses or MACs are hardcoded. Preflight refuses non-ice devices
(unless --rxe-low-latency is used with an rxe Soft-RoCE link), loopback,
and any netdev that owns a default route.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface)
      [[ $# -ge 2 ]] || { echo "Error: --iface needs a value" >&2; exit 2; }
      INTERFACES+=("$2")
      shift 2
      ;;
    --peer-ip)
      [[ $# -ge 2 ]] || { echo "Error: --peer-ip needs a value" >&2; exit 2; }
      PEER_IPS+=("$2")
      shift 2
      ;;
    --peer-mac)
      [[ $# -ge 2 ]] || { echo "Error: --peer-mac needs a value" >&2; exit 2; }
      PEER_MACS+=("$2")
      shift 2
      ;;
    --lan-iface)
      [[ $# -ge 2 ]] || { echo "Error: --lan-iface needs a value" >&2; exit 2; }
      LAN_IFACE="$2"
      shift 2
      ;;
    --bootstrap-port)
      [[ $# -ge 2 ]] || { echo "Error: --bootstrap-port needs a value" >&2; exit 2; }
      BOOTSTRAP_PORT="$2"
      shift 2
      ;;
    --api-port)
      [[ $# -ge 2 ]] || { echo "Error: --api-port needs a value" >&2; exit 2; }
      API_PORT="$2"
      shift 2
      ;;
    --service)
      [[ $# -ge 2 ]] || { echo "Error: --service needs a value" >&2; exit 2; }
      SERVICE="$2"
      shift 2
      ;;
    --role)
      [[ $# -ge 2 ]] || { echo "Error: --role needs a value" >&2; exit 2; }
      ROLE="$2"
      shift 2
      ;;
    --irq-cpus)
      [[ $# -ge 2 ]] || { echo "Error: --irq-cpus needs a value" >&2; exit 2; }
      IRQ_CPUS="$2"
      shift 2
      ;;
    --disable-irqbalance)
      DISABLE_IRQBALANCE=1
      shift
      ;;
    --rxe-low-latency)
      RXE_LOW_LATENCY=1
      shift
      ;;
    --no-stop-service)
      NO_STOP_SERVICE=1
      shift
      ;;
    --rollback)
      ROLLBACK=1
      shift
      ;;
    --apply)
      APPLY=1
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

if [[ ${#INTERFACES[@]} -eq 0 ]]; then
  echo "Error: at least one --iface <netdev> is required." >&2
  usage >&2
  exit 2
fi

if [[ ! "$SERVICE" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*$ ]]; then
  echo "Error: invalid service name: $SERVICE" >&2
  exit 2
fi
if [[ "$ROLE" != "gateway" && "$ROLE" != "worker" ]]; then
  echo "Error: --role must be 'gateway' or 'worker'." >&2
  exit 2
fi
if [[ -n "$IRQ_CPUS" && ! "$IRQ_CPUS" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
  echo "Error: invalid --irq-cpus list: $IRQ_CPUS" >&2
  exit 2
fi

valid_iface() {
  local n="$1"
  [[ "$n" =~ ^[A-Za-z][A-Za-z0-9_.:-]*$ ]] && [[ "$n" != "-"* ]]
}
valid_ipv4() {
  local ip="$1" o
  [[ "$ip" =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || return 1
  IFS='.' read -r -a o <<< "$ip"
  for part in "${o[@]}"; do
    (( 10#$part <= 255 )) || return 1
  done
}
valid_mac() {
  [[ "$1" =~ ^([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}$ ]]
}
valid_port() {
  [[ "$1" =~ ^[0-9]+$ ]] && (( $1 >= 1 && $1 <= 65535 ))
}

for iface in "${INTERFACES[@]}"; do
  valid_iface "$iface" || { echo "Error: invalid interface name: $iface" >&2; exit 2; }
done
if [[ -n "$LAN_IFACE" ]]; then
  valid_iface "$LAN_IFACE" || { echo "Error: invalid LAN interface: $LAN_IFACE" >&2; exit 2; }
  for iface in "${INTERFACES[@]}"; do
    [[ "$iface" != "$LAN_IFACE" ]] || { echo "Error: LAN interface cannot be a fabric interface" >&2; exit 2; }
  done
fi
if [[ ${#PEER_IPS[@]} -ne ${#PEER_MACS[@]} ]]; then
  echo "Error: --peer-ip and --peer-mac must be supplied in pairs." >&2
  exit 2
fi
if [[ ${#PEER_IPS[@]} -gt 0 && ${#PEER_IPS[@]} -ne ${#INTERFACES[@]} ]]; then
  echo "Error: peer pairs must match the number of fabric interfaces." >&2
  exit 2
fi
for ip in "${PEER_IPS[@]}"; do
  valid_ipv4 "$ip" || { echo "Error: invalid peer IPv4: $ip" >&2; exit 2; }
done
for mac in "${PEER_MACS[@]}"; do
  valid_mac "$mac" || { echo "Error: invalid peer MAC: $mac" >&2; exit 2; }
done
valid_port "$BOOTSTRAP_PORT" || { echo "Error: invalid bootstrap port: $BOOTSTRAP_PORT" >&2; exit 2; }
if [[ -n "$API_PORT" ]]; then
  valid_port "$API_PORT" || { echo "Error: invalid API port: $API_PORT" >&2; exit 2; }
fi

DROPIN_DIR="/etc/systemd/system/${SERVICE}.d"
DROPIN_FILE="${DROPIN_DIR}/limits.conf"
MODE=$([[ "$APPLY" -eq 1 ]] && echo APPLY || echo DRY-RUN)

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

print_note() {
  printf '# %s\n' "$*"
}

disable_if_unit() {
  local unit="$1"
  if systemctl list-unit-files --no-legend "$unit" 2>/dev/null | grep -q "^${unit}"; then
    run_cmd sudo systemctl disable --now "$unit"
  else
    print_note "unit ${unit} not installed; skip"
  fi
}

expand_cpus() {
  local token a b c parts
  IFS=',' read -r -a parts <<< "$1"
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

driver_of() {
  local iface="$1"
  if [[ -L "/sys/class/net/${iface}/device/driver" ]]; then
    basename "$(readlink -f "/sys/class/net/${iface}/device/driver")"
  fi
}

is_rxe_over_iface() {
  local iface="$1" drv
  drv="$(driver_of "$iface" || true)"
  [[ "$drv" == "rxe" ]] && return 0
  rdma link show 2>/dev/null | awk -v n="$iface" '
    /rxe/ && $0 ~ ("netdev " n "($| )") { found = 1 }
    END { exit found ? 0 : 1 }
  '
}

iface_bdf() {
  local iface="$1" dev
  [[ -e "/sys/class/net/${iface}/device" ]] || return 1
  dev="$(readlink -f "/sys/class/net/${iface}/device" 2>/dev/null || true)"
  [[ -n "$dev" ]] || return 1
  basename "$dev"
}

resolve_irq_cpus() {
  local base="$1" cpu sibtext sibfile
  for cpu in $(expand_cpus "$base"); do
    sibfile="/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list"
    if [[ -r "$sibfile" ]]; then
      sibtext="$(cat "$sibfile" 2>/dev/null || true)"
      if [[ -n "$sibtext" ]]; then
        expand_cpus "$sibtext"
      else
        printf '%s\n' "$cpu"
      fi
    else
      printf '%s\n' "$cpu"
    fi
  done | sort -n -u
}

in_csv() {
  [[ ",${2}," == *",${1},"* ]]
}

recommend_pins() {
  local irq_csv="$1" online c sibfile sib sc picked=0 selected_all=" "
  RECOMMENDED_RDMA_CPU=""
  RECOMMENDED_PIN_CPUS=""
  online="$(cat /sys/devices/system/cpu/online 2>/dev/null || echo 0)"
  for c in $(expand_cpus "$online" | sort -n -u); do
    in_csv "$c" "$irq_csv" && continue
    case " ${selected_all} " in *" ${c} "*) continue ;; esac
    if [[ -z "$RECOMMENDED_RDMA_CPU" ]]; then RECOMMENDED_RDMA_CPU="$c"; fi
    RECOMMENDED_PIN_CPUS="${RECOMMENDED_PIN_CPUS:+${RECOMMENDED_PIN_CPUS},}${c}"
    selected_all="${selected_all}${c} "
    sibfile="/sys/devices/system/cpu/cpu${c}/topology/thread_siblings_list"
    if [[ -r "$sibfile" ]]; then
      sib="$(cat "$sibfile" 2>/dev/null || true)"
      if [[ -n "$sib" ]]; then
        for sc in $(expand_cpus "$sib"); do selected_all="${selected_all}${sc} "; done
      fi
    fi
    picked=$((picked + 1))
    (( picked >= 3 )) && break
  done
}

IRQ_CPUS_BASE="$IRQ_CPUS"
if [[ -z "$IRQ_CPUS_BASE" ]]; then
  if [[ "$ROLE" == "worker" ]]; then
    IRQ_CPUS_BASE="0,1"
  else
    IRQ_CPUS_BASE="0"
  fi
  IRQ_CPUS_RESOLVED="$(resolve_irq_cpus "$IRQ_CPUS_BASE" | paste -sd, -)"
else
  IRQ_CPUS_RESOLVED="$(expand_cpus "$IRQ_CPUS" | sort -n -u | paste -sd, -)"
fi

pin_nic_irqs() {
  local iface bdf irqdir irq found
  echo "# NIC MSI-X IRQ pinning: role=${ROLE}, housekeeping CPUs=${IRQ_CPUS_RESOLVED}"
  for iface in "${INTERFACES[@]}"; do
    if [[ ! -e "/sys/class/net/${iface}" ]]; then
      print_note "preflight: ${iface} not present; apply will pin /sys/bus/pci/devices/<BDF>/msi_irqs/* to ${IRQ_CPUS_RESOLVED}"
      continue
    fi
    bdf="$(iface_bdf "$iface" || true)"
    if [[ -z "$bdf" || ! -d "/sys/bus/pci/devices/${bdf}/msi_irqs" ]]; then
      if [[ "$RXE_LOW_LATENCY" -eq 1 && -z "$bdf" ]]; then
        print_note "Interface ${iface}: soft-rxe netdev has no PCI MSI-X IRQs; skipping IRQ pinning."
        continue
      fi
      if [[ "$APPLY" -eq 1 ]]; then
        echo "Error: no MSI-X irq directory for ${iface} (bdf=${bdf:-unknown})." >&2
        exit 1
      fi
      print_note "preflight: no MSI-X irq directory for ${iface} (bdf=${bdf:-unknown})"
      continue
    fi
    found=0
    for irqdir in "/sys/bus/pci/devices/${bdf}/msi_irqs"/*; do
      [[ -e "$irqdir" ]] || continue
      irq="$(basename "$irqdir")"
      [[ "$irq" =~ ^[0-9]+$ ]] || continue
      found=$((found + 1))
      run_shell "if [ ! -e '${STATE_DIR}/irq_${irq}.affinity' ] && [ -r '/proc/irq/${irq}/smp_affinity_list' ]; then cat '/proc/irq/${irq}/smp_affinity_list' > '${STATE_DIR}/irq_${irq}.affinity'; fi"
      run_cmd sudo sh -c "echo '${IRQ_CPUS_RESOLVED}' > '/proc/irq/${irq}/smp_affinity_list'"
    done
    if [[ "$found" -eq 0 ]]; then
      if [[ "$APPLY" -eq 1 ]]; then
        echo "Error: no MSI-X IRQs found for ${iface} (${bdf})." >&2
        exit 1
      fi
      print_note "preflight: no MSI-X IRQs found for ${iface} (${bdf}) on this host"
    else
      print_note "Pinned ${found} MSI-X IRQs for ${iface} (${bdf}) to CPUs ${IRQ_CPUS_RESOLVED}"
    fi
  done
}

preflight() {
  local failed=0
  for iface in "${INTERFACES[@]}"; do
    if [[ ! -e "/sys/class/net/${iface}" ]]; then
      if [[ "$APPLY" -eq 1 ]]; then
        echo "Error: interface ${iface} does not exist on this host." >&2
        failed=1
      else
        if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
          print_note "preflight: ${iface} not present on this host; apply will require an rxe Soft-RoCE link and no default route"
        else
          print_note "preflight: ${iface} not present on this host; apply will require driver=ice and no default route"
        fi
      fi
      continue
    fi
    local driver=""
    if [[ -L "/sys/class/net/${iface}/device/driver" ]]; then
      driver=$(basename "$(readlink -f "/sys/class/net/${iface}/device/driver")")
    fi
    if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
      if [[ "$driver" == "ice" ]]; then
        if ! is_rxe_over_iface "$iface"; then
          echo "Error: ${iface} is hardware ice without an rxe Soft-RoCE link; --rxe-low-latency is rxe-only and does not affect irdma polling." >&2
          failed=1
        fi
      elif [[ "$driver" == "rxe" ]] || is_rxe_over_iface "$iface"; then
        :
      else
        echo "Error: ${iface} driver is '${driver:-none}' with no rxe Soft-RoCE link; required 'ice' or rxe." >&2
        failed=1
      fi
    elif [[ "$driver" != "ice" ]]; then
      echo "Error: ${iface} driver is '${driver:-none}', required 'ice'." >&2
      failed=1
    fi
    if [[ "$iface" == "lo" ]]; then
      echo "Error: refusing loopback interface." >&2
      failed=1
    fi
    if ip route show default 2>/dev/null | grep -Eq "(^| )dev ${iface}( |$)"; then
      echo "Error: refusing ${iface}: it owns a default route (LAN/SSH protection)." >&2
      failed=1
    fi
  done
  return "$failed"
}

apply_plan() {
  echo "HaloMesh RoCE v2 host setup (mode=${MODE}, dscp=24, tos=96, prio=3, mtu=9000, role=${ROLE}, irq_cpus=${IRQ_CPUS_RESOLVED})"
  if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
    print_note "rxe low-latency mode: ethtool -C affects only Soft-RoCE NAPI RX, never hardware irdma polling."
  fi
  preflight
  print_note "Stop consumers; unload irdma before changing DCB/MTU."
  local stopped=0
  if [[ "$NO_STOP_SERVICE" -eq 0 ]]; then
    run_cmd sudo install -d -m 0700 "$STATE_DIR"
    if systemctl is-active --quiet "$SERVICE"; then
      run_shell "if [ ! -f '${STATE_DIR}/service.active' ]; then systemctl is-active '${SERVICE}' > '${STATE_DIR}/service.active'; fi"
      run_cmd sudo systemctl stop "$SERVICE"
      stopped=1
    fi
    if [[ "$APPLY" -eq 1 && "$stopped" -eq 1 ]] && systemctl is-active --quiet "$SERVICE"; then
      echo "Error: ${SERVICE} is still active." >&2
      exit 1
    fi
  fi
  local irdma_was_loaded=0
  if lsmod | grep -q '^irdma '; then
    irdma_was_loaded=1
    run_cmd sudo modprobe -r irdma
  fi
  if [[ "$APPLY" -eq 1 && "$irdma_was_loaded" -eq 1 ]] && lsmod | grep -q '^irdma '; then
    echo "Error: module irdma still loaded after unload." >&2
    exit 1
  fi
  print_note "Stop LLDP agents; LFC and PFC cannot coexist."
  if [[ "$NO_STOP_SERVICE" -eq 0 ]]; then
    if [[ "$APPLY" -eq 1 ]]; then
      run_shell "if [ ! -f '${STATE_DIR}/lldp_units.active' ]; then for u in lldpad.service lldpad.socket lldpd.service; do if systemctl is-active --quiet \"\$u\"; then echo \"\$u\"; fi; done > '${STATE_DIR}/lldp_units.active'; fi"
    else
      print_note "Save active LLDP units once to ${STATE_DIR}/lldp_units.active"
    fi
  fi
  disable_if_unit lldpad.service
  disable_if_unit lldpad.socket
  disable_if_unit lldpd.service
  run_cmd sudo install -d -m 0700 "$STATE_DIR"
  for idx in "${!INTERFACES[@]}"; do
    iface="${INTERFACES[$idx]}"
    if [[ -e "/sys/class/net/${iface}" ]]; then
      saved_mtu=$(cat "/sys/class/net/${iface}/mtu" 2>/dev/null || echo 1500)
      run_shell "if [ ! -f '${STATE_DIR}/${iface}.mtu' ]; then printf '%s\n' '${saved_mtu}' > '${STATE_DIR}/${iface}.mtu'; fi"
    fi
    iface_driver="$(driver_of "$iface" || true)"
    do_ice_config=1
    if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
      if [[ ! -e "/sys/class/net/${iface}" || "$iface_driver" != "ice" ]]; then
        do_ice_config=0
      fi
    fi
    run_cmd sudo ip link set dev "$iface" mtu 9000 up
    if [[ "$do_ice_config" -eq 1 ]]; then
      print_note "Interface ${iface}: idempotent order fw-lldp off -> PFC off -> LFC off -> DSCP/PFC/ETS."
      run_cmd sudo ethtool --set-priv-flags "$iface" fw-lldp-agent off
      run_cmd sudo dcb pfc set dev "$iface" prio-pfc 0:off 1:off 2:off 3:off 4:off 5:off 6:off 7:off
      run_cmd sudo ethtool -A "$iface" rx off tx off
      run_cmd sudo dcb app flush dev "$iface" dscp-prio
      run_cmd sudo dcb app add dev "$iface" dscp-prio 24:3
      run_cmd sudo dcb ets set dev "$iface" willing off \
        tc-tsa 0:ets 1:ets 2:ets 3:ets 4:strict 5:strict 6:strict 7:strict \
        tc-bw 0:1 1:0 2:0 3:99 4:0 5:0 6:0 7:0 \
        reco-tc-bw 0:1 1:0 2:0 3:99 4:0 5:0 6:0 7:0
      run_cmd sudo dcb pfc set dev "$iface" prio-pfc 0:off 1:off 2:off 3:on 4:off 5:off 6:off 7:off
    else
      print_note "Interface ${iface}: non-ice rxe Soft-RoCE path; skipping ice DCB/LLDP configuration."
    fi
    if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
      print_note "Interface ${iface}: rxe only: ethtool -C adaptive-rx off rx-usecs 0 (does not affect hardware irdma polling)."
      run_cmd sudo ethtool -C "$iface" adaptive-rx off rx-usecs 0
    fi
    if [[ ${#PEER_IPS[@]} -gt 0 ]]; then
      print_note "Interface ${iface}: permanent neighbor ${PEER_IPS[$idx]} -> ${PEER_MACS[$idx]}."
      run_cmd sudo ip neigh replace "${PEER_IPS[$idx]}" dev "$iface" lladdr "${PEER_MACS[$idx]}" nud permanent
    fi
  done
  if [[ "$NO_STOP_SERVICE" -eq 0 ]]; then
    print_note "Allow libibverbs memory pinning for ${SERVICE}."
    run_cmd sudo install -d -m 0755 "$DROPIN_DIR"
    run_shell "printf '[Service]\nLimitMEMLOCK=infinity\n' > '${DROPIN_FILE}' && chmod 0644 '${DROPIN_FILE}'"
    print_note "Install reboot-persistent oneshot unit ${UNIT_FILE}."
    local unit_ifaces="" unit_never=" --no-stop-service" unit_extra=""
    unit_extra+=" --role ${ROLE}"
    if [[ -n "$IRQ_CPUS" ]]; then
      unit_extra+=" --irq-cpus ${IRQ_CPUS}"
    fi
    if [[ "$DISABLE_IRQBALANCE" -eq 1 ]]; then
      unit_extra+=" --disable-irqbalance"
    fi
    if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
      unit_extra+=" --rxe-low-latency"
    fi
    for iface in "${INTERFACES[@]}"; do
      unit_ifaces+=" --iface ${iface}"
    done
    for idx in "${!PEER_IPS[@]}"; do
      unit_ifaces+=" --peer-ip ${PEER_IPS[$idx]} --peer-mac ${PEER_MACS[$idx]}"
    done
    run_shell "cat > '${UNIT_FILE}' <<UNIT
[Unit]
Description=HaloMesh RoCE v2 fabric configuration
After=network-online.target
Wants=network-online.target
Before=${SERVICE}

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=${SCRIPT_PATH} --apply${unit_never} --service ${SERVICE}${unit_extra}${unit_ifaces}

[Install]
WantedBy=multi-user.target
UNIT
chmod 0644 '${UNIT_FILE}'"
    run_cmd sudo systemctl daemon-reload
    run_cmd sudo systemctl enable halomesh-rdma.service
  else
    print_note "Boot mode: keep existing unit/drop-in and original baseline unchanged."
  fi
  if [[ -n "$LAN_IFACE" ]]; then
    print_note "Firewall hardening: block UDP 4791 on LAN ${LAN_IFACE}; allow fabric only; never touch SSH or API port."
    run_cmd sudo firewall-cmd --permanent --new-zone=halomesh-fabric
    run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric --set-target=DROP
    for iface in "${INTERFACES[@]}"; do
      run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric --add-interface="$iface"
    done
    run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric \
      --add-rich-rule="rule family='ipv4' port port='4791' protocol='udp' accept"
    run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric \
      --add-rich-rule="rule family='ipv4' port port='${BOOTSTRAP_PORT}' protocol='tcp' accept"
    LAN_ZONE=$(firewall-cmd --get-zone-of-interface="$LAN_IFACE" 2>/dev/null || echo public)
    LAN_ZONE=${LAN_ZONE:-public}
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" \
      --add-rich-rule="rule family='ipv4' port port='4791' protocol='udp' drop"
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" \
      --add-rich-rule="rule family='ipv6' port port='4791' protocol='udp' drop"
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" \
      --add-rich-rule="rule family='ipv4' port port='${BOOTSTRAP_PORT}' protocol='tcp' drop"
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" \
      --add-rich-rule="rule family='ipv6' port port='${BOOTSTRAP_PORT}' protocol='tcp' drop"
    if [[ -n "$API_PORT" ]]; then
      run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" \
        --add-rich-rule="rule family='ipv4' port port='${API_PORT}' protocol='tcp' accept"
    fi
    run_cmd sudo firewall-cmd --reload
  else
    print_note "LAN firewall snippet (optional; pass --lan-iface):"
    print_note "  firewall-cmd --permanent --zone=<lan-zone> --add-rich-rule='rule family=\"ipv4\" port port=\"4791\" protocol=\"udp\" drop'"
    print_note "  firewall-cmd --permanent --zone=<lan-zone> --add-rich-rule='rule family=\"ipv4\" port port=\"${BOOTSTRAP_PORT}\" protocol=\"tcp\" drop'"
    print_note "  firewall-cmd --permanent --zone=halomesh-fabric --set-target=DROP"
    print_note "  Never remove SSH or LAN API port accepts."
  fi
  print_note "Reload irdma; E810 exposes RoCEv2 through ice.roce by default."
  run_cmd sudo modprobe irdma
  echo "# NIC MSI-X IRQ pinning"
  if [[ "$DISABLE_IRQBALANCE" -eq 1 ]]; then
    print_note "Stop and disable irqbalance so NIC IRQ affinity pinning persists."
    run_shell "if [ ! -f '${STATE_DIR}/irqbalance.was_enabled' ]; then if systemctl is-enabled --quiet irqbalance.service 2>/dev/null; then echo yes > '${STATE_DIR}/irqbalance.was_enabled'; else echo no > '${STATE_DIR}/irqbalance.was_enabled'; fi; fi"
    if systemctl list-unit-files --no-legend irqbalance.service 2>/dev/null | grep -q '^irqbalance.service'; then
      run_cmd sudo systemctl disable --now irqbalance.service
    else
      print_note "unit irqbalance.service not installed; skip"
    fi
  else
    if systemctl is-active --quiet irqbalance.service 2>/dev/null; then
      print_note "WARNING: irqbalance is active and may override pinned NIC IRQ affinity; pass --disable-irqbalance."
    fi
  fi
  pin_nic_irqs
  recommend_pins "$IRQ_CPUS_RESOLVED"
  print_note "Recommended disjoint inference pinning (excludes NIC IRQ CPUs ${IRQ_CPUS_RESOLVED}):"
  print_note "  export HALOMESH_RDMA_CPU=${RECOMMENDED_RDMA_CPU}"
  print_note "  export HALOMESH_PIN_CPUS=${RECOMMENDED_PIN_CPUS}"
  if [[ "$APPLY" -eq 1 ]]; then
    echo "Verifying applied state..."
    for vidx in "${!INTERFACES[@]}"; do
      iface="${INTERFACES[$vidx]}"
      [[ -e "/sys/class/net/${iface}" ]] || { echo "Error: ${iface} disappeared" >&2; exit 1; }
      [[ "$(cat "/sys/class/net/${iface}/mtu")" == "9000" ]] || { echo "Error: ${iface} MTU not 9000" >&2; exit 1; }
      iface_driver="$(driver_of "$iface" || true)"
      if [[ "$iface_driver" == "ice" ]]; then
        ethtool -a "$iface" | grep -Eqi 'rx: *off' || { echo "Error: ${iface} LFC not off" >&2; exit 1; }
        ethtool --show-priv-flags "$iface" | grep -Eqi 'fw-lldp-agent: *off' || { echo "Error: ${iface} fw-lldp-agent not off" >&2; exit 1; }
        dcb -N app show dev "$iface" dscp-prio | grep -q '24:3' || { echo "Error: ${iface} DSCP 24:3 missing" >&2; exit 1; }
        dcb pfc show dev "$iface" | grep -Eq '3:on|prio 3[^:]*on' || { echo "Error: ${iface} PFC priority 3 not on" >&2; exit 1; }
        dcb ets show dev "$iface" | grep -Eqi 'willing[: ]+off' || { echo "Error: ${iface} ETS not unwilling" >&2; exit 1; }
      else
        echo "Skipping ice DCB/LFC checks for non-ice rxe interface ${iface} (driver=${iface_driver:-none})."
      fi
      if [[ "$RXE_LOW_LATENCY" -eq 1 ]]; then
        ethtool -c "$iface" | grep -Eqi 'adaptive-rx: *off' || { echo "Error: ${iface} adaptive-rx not off" >&2; exit 1; }
        ethtool -c "$iface" | grep -Eqi 'rx-usecs: *0([^0-9]|$)' || { echo "Error: ${iface} rx-usecs not 0" >&2; exit 1; }
      fi
      if [[ ${#PEER_IPS[@]} -gt 0 ]]; then
        ip neigh show "${PEER_IPS[$vidx]}" dev "$iface" | grep -q 'PERMANENT' || { echo "Error: ${iface} ARP pin missing" >&2; exit 1; }
      fi
    done
    rdma link show | grep -qi 'state ACTIVE' || { echo "Error: no ACTIVE RDMA link" >&2; exit 1; }
    echo "RDMA verification passed."
  fi
}

rollback_plan() {
  echo "HaloMesh RoCE v2 host rollback (mode=${MODE}, non-destructive state restore)"
  if [[ "$APPLY" -eq 1 && "$NO_STOP_SERVICE" -eq 0 ]] && systemctl is-active --quiet "$SERVICE"; then
    run_cmd sudo systemctl stop "$SERVICE"
  fi
  if lsmod | grep -q '^irdma '; then
    run_cmd sudo modprobe -r irdma
  fi
  print_note "Remove the ${SERVICE} LimitMEMLOCK drop-in and boot unit."
  run_cmd sudo rm -f "$DROPIN_FILE"
  run_cmd sudo rmdir --ignore-fail-on-non-empty "$DROPIN_DIR" 2>/dev/null || true
  run_cmd sudo rm -f "$UNIT_FILE"
  run_cmd sudo systemctl daemon-reload
  run_cmd sudo systemctl disable halomesh-rdma.service 2>/dev/null || true
  local state_sudo=""
  local state_unreadable=0
  if [[ "$EUID" -ne 0 ]]; then
    if [[ "$APPLY" -eq 1 ]]; then
      state_sudo="sudo"
    elif [[ ! -r "$STATE_DIR" ]]; then
      if sudo -n true 2>/dev/null; then
        state_sudo="sudo -n"
      else
        state_unreadable=1
      fi
    fi
  fi
  if [[ "$state_unreadable" -eq 1 ]]; then
    print_note "Note: ${STATE_DIR} is root-only (0700) and non-interactive sudo is unavailable; saved baseline values cannot be previewed (run with sudo or --rollback --apply)."
  fi
  state_dir_exists() {
    if [[ -n "$state_sudo" ]]; then $state_sudo test -d "$STATE_DIR"
    else [[ -r "$STATE_DIR" && -d "$STATE_DIR" ]]; fi
  }
  state_file_exists() {
    if [[ -n "$state_sudo" ]]; then $state_sudo test -f "$1"
    else [[ -r "$1" && -f "$1" ]]; fi
  }
  state_read_file() {
    if [[ -n "$state_sudo" ]]; then $state_sudo cat "$1" 2>/dev/null || true
    else cat "$1" 2>/dev/null || true; fi
  }
  state_list_irq_files() {
    if [[ -n "$state_sudo" ]]; then $state_sudo find "$STATE_DIR" -maxdepth 1 -type f -name 'irq_*.affinity' 2>/dev/null | sort
    else find "$STATE_DIR" -maxdepth 1 -type f -name 'irq_*.affinity' 2>/dev/null | sort; fi
  }
  print_note "Restore saved NIC MSI-X IRQ affinities and irqbalance state."
  if state_dir_exists; then
    while IFS= read -r f; do
      [[ -n "$f" ]] || continue
      irq="${f##*/irq_}"
      irq="${irq%.affinity}"
      [[ "$irq" =~ ^[0-9]+$ ]] || continue
      saved_aff="$(state_read_file "$f")"
      if [[ "$saved_aff" =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
        run_cmd sudo sh -c "echo '${saved_aff}' > '/proc/irq/${irq}/smp_affinity_list'"
      fi
      run_cmd sudo rm -f "$f"
    done < <(state_list_irq_files)
    if state_file_exists "${STATE_DIR}/irqbalance.was_enabled"; then
      if [[ "$(state_read_file "${STATE_DIR}/irqbalance.was_enabled")" == "yes" ]]; then
        run_cmd sudo systemctl enable --now irqbalance.service
      fi
      run_cmd sudo rm -f "${STATE_DIR}/irqbalance.was_enabled"
    fi
  fi
  for idx in "${!INTERFACES[@]}"; do
    iface="${INTERFACES[$idx]}"
    iface_driver="$(driver_of "$iface" || true)"
    do_ice_rollback=1
    if [[ "$RXE_LOW_LATENCY" -eq 1 && -e "/sys/class/net/${iface}" && "$iface_driver" != "ice" ]]; then
      do_ice_rollback=0
    fi
    if [[ "$do_ice_rollback" -eq 1 ]]; then
      print_note "Interface ${iface}: flush DSCP mapping, disable PFC, make ETS willing, restore MTU."
      run_cmd sudo dcb pfc set dev "$iface" prio-pfc 0:off 1:off 2:off 3:off 4:off 5:off 6:off 7:off
      run_cmd sudo ethtool -A "$iface" rx off tx off
      run_cmd sudo dcb app flush dev "$iface" dscp-prio
      run_cmd sudo dcb ets set dev "$iface" willing on
      run_cmd sudo ethtool --set-priv-flags "$iface" fw-lldp-agent on
    else
      print_note "Interface ${iface}: non-ice rxe interface; restore MTU and ARP only."
    fi
    if state_file_exists "${STATE_DIR}/${iface}.mtu"; then
      local mtu
      mtu="$(state_read_file "${STATE_DIR}/${iface}.mtu")"
      run_cmd sudo ip link set dev "$iface" mtu "$mtu"
      run_cmd sudo rm -f "${STATE_DIR}/${iface}.mtu"
    else
      run_cmd sudo ip link set dev "$iface" mtu 1500
    fi
    if [[ ${#PEER_IPS[@]} -gt 0 ]]; then
      run_cmd sudo ip neigh del "${PEER_IPS[$idx]}" dev "$iface" 2>/dev/null || true
    fi
  done
  if [[ -n "$LAN_IFACE" ]]; then
    print_note "Firewall rollback: remove halomesh-fabric zone and LAN 4791/bootstrap drops."
    run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric --remove-rich-rule="rule family='ipv4' port port='4791' protocol='udp' accept" 2>/dev/null || true
    run_cmd sudo firewall-cmd --permanent --zone=halomesh-fabric --remove-rich-rule="rule family='ipv4' port port='${BOOTSTRAP_PORT}' protocol='tcp' accept" 2>/dev/null || true
    run_cmd sudo firewall-cmd --permanent --delete-zone=halomesh-fabric 2>/dev/null || true
    LAN_ZONE=$(firewall-cmd --get-zone-of-interface="$LAN_IFACE" 2>/dev/null || echo public)
    LAN_ZONE=${LAN_ZONE:-public}
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" --remove-rich-rule="rule family='ipv4' port port='4791' protocol='udp' drop" 2>/dev/null || true
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" --remove-rich-rule="rule family='ipv6' port port='4791' protocol='udp' drop" 2>/dev/null || true
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" --remove-rich-rule="rule family='ipv4' port port='${BOOTSTRAP_PORT}' protocol='tcp' drop" 2>/dev/null || true
    run_cmd sudo firewall-cmd --permanent --zone="$LAN_ZONE" --remove-rich-rule="rule family='ipv6' port port='${BOOTSTRAP_PORT}' protocol='tcp' drop" 2>/dev/null || true
    run_cmd sudo firewall-cmd --reload
  fi
  run_cmd sudo modprobe irdma
  if [[ "$NO_STOP_SERVICE" -eq 0 ]] && state_file_exists "${STATE_DIR}/service.active"; then
    if [[ "$(state_read_file "${STATE_DIR}/service.active")" == "active" ]]; then
      run_cmd sudo systemctl start "$SERVICE"
    fi
    run_cmd sudo rm -f "${STATE_DIR}/service.active"
  fi
  if [[ "$NO_STOP_SERVICE" -eq 0 ]] && state_file_exists "${STATE_DIR}/lldp_units.active"; then
    print_note "Restore active LLDP services saved in the original baseline."
    while IFS= read -r lldp_unit; do
      [[ -n "$lldp_unit" ]] || continue
      run_cmd sudo systemctl start "$lldp_unit"
    done < <(state_read_file "${STATE_DIR}/lldp_units.active")
    run_cmd sudo rm -f "${STATE_DIR}/lldp_units.active"
  else
    print_note "No saved LLDP baseline; restore LLDP services manually if this host needs them."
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
