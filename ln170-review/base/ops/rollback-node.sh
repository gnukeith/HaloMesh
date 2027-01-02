#!/usr/bin/env bash
# Roll back HaloMesh headless node ZRAM and TTM kernel parameter changes.
# Defaults to --dry-run; pass --apply (and optionally --reboot) to execute.
set -euo pipefail

APPLY=0
DO_REBOOT=0
STATE_DIR="/var/lib/halomesh-node"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --apply) APPLY=1; shift ;;
    --reboot) DO_REBOOT=1; shift ;;
    -h|--help)
      echo "Usage: rollback-node.sh [--apply] [--reboot]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$DO_REBOOT" -eq 1 && "$APPLY" -eq 0 ]]; then
  echo "Error: --reboot requires --apply." >&2
  exit 2
fi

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

echo "HaloMesh node rollback (mode=$([[ $APPLY -eq 1 ]] && echo APPLY || echo DRY-RUN))"

# Restore the original default target when saved.
if [[ -f "${STATE_DIR}/default_target" ]]; then
  saved_target="$(cat "${STATE_DIR}/default_target")"
  if [[ "$saved_target" =~ ^[A-Za-z0-9_.-]+\.target$ ]]; then
    run_cmd sudo systemctl set-default "$saved_target"
  fi
else
  echo "# No saved default target; leaving the current boot target unchanged."
fi

# Restore the original ZRAM configuration (or remove it if it was absent).
if [[ -f "${STATE_DIR}/zram_saved" && "$(cat "${STATE_DIR}/zram_saved")" == "present" &&
      -f "${STATE_DIR}/zram-generator.conf.orig" ]]; then
  run_cmd sudo install -m 0644 "${STATE_DIR}/zram-generator.conf.orig" /etc/systemd/zram-generator.conf
else
  run_cmd sudo rm -f /etc/systemd/zram-generator.conf
fi

run_cmd sudo grubby --update-kernel=ALL --remove-args="ttm.pages_limit ttm.page_pool_size iommu=pt pci=realloc pcie_aspm=off amdgpu.wbrf=0"
if [[ -f "${STATE_DIR}/ttm_args" ]]; then
  saved_ttm="$(cat "${STATE_DIR}/ttm_args")"
  if [[ -n "$saved_ttm" ]]; then
    run_cmd sudo grubby --update-kernel=ALL --args="$saved_ttm"
  fi
fi
run_cmd sudo rm -f /etc/sysctl.d/99-halomesh-vm.conf
run_cmd sudo rm -f /etc/tmpfiles.d/halomesh-thp.conf
run_cmd sudo rm -f /etc/udev/rules.d/60-halomesh-engram-nvme.rules
if [[ "$APPLY" -eq 1 ]]; then
  sudo udevadm control --reload-rules 2>/dev/null || true
fi
run_cmd sudo rm -rf "$STATE_DIR"

if [[ "$DO_REBOOT" -eq 1 ]]; then
  run_cmd sudo reboot
else
  echo "Done. Reboot the node to restore the saved boot/ZRAM/TTM state."
fi
