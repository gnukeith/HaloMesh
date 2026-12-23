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
SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
STATE_DIR="/var/lib/halomesh/rdma"
UNIT_FILE="/etc/systemd/system/halomesh-rdma.service"

usage() {
  cat <<'EOF'
Usage: configure-rdma.sh --iface <netdev> [--iface <netdev> ...]
                         [--peer-ip <ip> ...] [--peer-mac <mac> ...]
                         [--lan-iface <netdev>] [--bootstrap-port N]
                         [--service <systemd-unit>] [--rollback] [--apply]
                         [--no-stop-service]

Options:
  --iface <netdev>       Fabric netdev (repeatable; one per E810 port)
  --peer-ip <ipv4>       Fabric peer address for static ARP pinning (repeatable)
  --peer-mac <mac>       Fabric peer MAC paired with --peer-ip (repeatable)
  --lan-iface <netdev>   Optional management/LAN netdev for firewall hardening
  --bootstrap-port <N>   Authenticated bootstrap TCP port (default 29500)
  --api-port <N>         LAN API port to explicitly preserve (never blocked)
  --service <unit>       Inference systemd unit for LimitMEMLOCK + ordering
  --no-stop-service      Boot mode: do not stop the inference unit
  --rollback             Show/execute the rollback plan instead of apply
  --apply                Execute the commands (default is dry-run only)
  -h, --help             Show this help

No IP addresses or MACs are hardcoded. Preflight refuses non-ice devices,
loopback, and any netdev that owns a default route.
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

preflight() {
  local failed=0
  for iface in "${INTERFACES[@]}"; do
    if [[ ! -e "/sys/class/net/${iface}" ]]; then
      if [[ "$APPLY" -eq 1 ]]; then
        echo "Error: interface ${iface} does not exist on this host." >&2
        failed=1
      else
        print_note "preflight: ${iface} not present on this host; apply will require driver=ice and no default route"
      fi
      continue
    fi
    local driver=""
    if [[ -L "/sys/class/net/${iface}/device/driver" ]]; then
      driver=$(basename "$(readlink -f "/sys/class/net/${iface}/device/driver")")
    fi
    if [[ "$driver" != "ice" ]]; then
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
  echo "HaloMesh RoCE v2 host setup (mode=${MODE}, dscp=24, tos=96, prio=3, mtu=9000)"
  preflight
  print_note "Stop consumers; unload irdma before changing DCB/MTU."
  local stopped=0
  if [[ "$NO_STOP_SERVICE" -eq 0 ]]; then
    run_cmd sudo install -d -m 0700 "$STATE_DIR"
    if systemctl is-active --quiet "$SERVICE"; then
      if [[ ! -f "${STATE_DIR}/service.active" ]]; then
        run_shell "systemctl is-active '${SERVICE}' > '${STATE_DIR}/service.active'"
      fi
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
  if [[ "$NO_STOP_SERVICE" -eq 0 && ! -f "${STATE_DIR}/lldp_units.active" ]]; then
    if [[ "$APPLY" -eq 1 ]]; then
      run_shell "for u in lldpad.service lldpad.socket lldpd.service; do if systemctl is-active --quiet \"\$u\"; then echo \"\$u\"; fi; done > '${STATE_DIR}/lldp_units.active'"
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
      if [[ ! -f "${STATE_DIR}/${iface}.mtu" ]]; then
        run_shell "printf '%s\n' '${saved_mtu}' > '${STATE_DIR}/${iface}.mtu'"
      fi
    fi
    print_note "Interface ${iface}: idempotent order fw-lldp off -> PFC off -> LFC off -> DSCP/PFC/ETS."
    run_cmd sudo ip link set dev "$iface" mtu 9000 up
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
    local unit_ifaces="" unit_never=" --no-stop-service"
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
ExecStart=${SCRIPT_PATH} --apply${unit_never} --service ${SERVICE}${unit_ifaces}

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
  if [[ "$APPLY" -eq 1 ]]; then
    echo "Verifying applied state..."
    for vidx in "${!INTERFACES[@]}"; do
      iface="${INTERFACES[$vidx]}"
      [[ -e "/sys/class/net/${iface}" ]] || { echo "Error: ${iface} disappeared" >&2; exit 1; }
      [[ "$(cat "/sys/class/net/${iface}/mtu")" == "9000" ]] || { echo "Error: ${iface} MTU not 9000" >&2; exit 1; }
      ethtool -a "$iface" | grep -Eqi 'rx: *off' || { echo "Error: ${iface} LFC not off" >&2; exit 1; }
      ethtool --show-priv-flags "$iface" | grep -Eqi 'fw-lldp-agent: *off' || { echo "Error: ${iface} fw-lldp-agent not off" >&2; exit 1; }
      dcb -N app show dev "$iface" dscp-prio | grep -q '24:3' || { echo "Error: ${iface} DSCP 24:3 missing" >&2; exit 1; }
      dcb pfc show dev "$iface" | grep -Eq '3:on|prio 3[^:]*on' || { echo "Error: ${iface} PFC priority 3 not on" >&2; exit 1; }
      dcb ets show dev "$iface" | grep -Eqi 'willing[: ]+off' || { echo "Error: ${iface} ETS not unwilling" >&2; exit 1; }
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
  for idx in "${!INTERFACES[@]}"; do
    iface="${INTERFACES[$idx]}"
    print_note "Interface ${iface}: flush DSCP mapping, disable PFC, make ETS willing, restore MTU."
    run_cmd sudo dcb pfc set dev "$iface" prio-pfc 0:off 1:off 2:off 3:off 4:off 5:off 6:off 7:off
    run_cmd sudo ethtool -A "$iface" rx off tx off
    run_cmd sudo dcb app flush dev "$iface" dscp-prio
    run_cmd sudo dcb ets set dev "$iface" willing on
    run_cmd sudo ethtool --set-priv-flags "$iface" fw-lldp-agent on
    if [[ -f "${STATE_DIR}/${iface}.mtu" ]]; then
      local mtu
      mtu=$(cat "${STATE_DIR}/${iface}.mtu")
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
  if [[ "$NO_STOP_SERVICE" -eq 0 && -f "${STATE_DIR}/service.active" ]]; then
    if [[ "$(cat "${STATE_DIR}/service.active")" == "active" ]]; then
      run_cmd sudo systemctl start "$SERVICE"
    fi
    run_cmd sudo rm -f "${STATE_DIR}/service.active"
  fi
  if [[ "$NO_STOP_SERVICE" -eq 0 && -f "${STATE_DIR}/lldp_units.active" ]]; then
    print_note "Restore active LLDP services saved in the original baseline."
    while IFS= read -r lldp_unit; do
      [[ -n "$lldp_unit" ]] || continue
      run_cmd sudo systemctl start "$lldp_unit"
    done < "${STATE_DIR}/lldp_units.active"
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
