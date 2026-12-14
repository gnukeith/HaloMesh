# Ops, Deployment & Networking

## Scope
Owns deployment scripts from the dev/build machine to headless compute nodes, Linux system tuning, dedicated Engram NVMe configuration, high-speed RDMA host setup, and private LAN / proxy / VPN ingress.

## Always / Never Rules
- **Zero Compiling on Cluster:** Only push finished, compiled binaries and configs to compute nodes, load models to test, and pull logs/metrics back to the dev machine. Never install compilers or dev toolchains on cluster nodes.
- **Headless Linux & Unified Memory:** Keep nodes booted to `multi-user.target` with ZRAM disabled, a strict OS RAM reserve (leaving maximum RAM for models), and explicit GPU/unified-memory kernel parameters so the GPU can address the full configured model RAM pool.
- **Dedicated Engram NVMe Isolation:** Keep the OS and backbone model weights on Drive 1, and mount a separate, dedicated NVMe drive (Drive 2) strictly for Engram tables. Never put OS files, logs, metrics, or swap on the Engram drive so async `io_uring` reads have zero I/O contention.
- **RDMA Host Setup:** Configure `rdma-core` and systemd `LimitMEMLOCK=infinity` so `libibverbs` can pin RDMA memory regions cleanly. Keep the RDMA data fabric completely isolated from management/user traffic.
- **No Full-Disk Encryption:** Never enable LUKS full-disk encryption on headless compute nodes (it breaks SSH on reboot). Instead, lock down sensitive files (`keys.db`, logs) with strict permissions (`chmod 600`) and a dedicated non-root service user.
- **Private Network Path:** Keep the cluster on a private local LAN behind a router/reverse-proxy/VPN. Never expose cluster nodes directly to the public internet.

## Exact Commands (Read-Only Checks on a Cluster Node)
- Verify headless mode: `systemctl get-default` (must return `multi-user.target`)
- Verify ZRAM is off: `zramctl` (must return empty output)
- Verify RDMA NIC is up: `rdma link show && ibv_devinfo`

## When Stuck
Before running any command that changes networking, firewall rules, RDMA settings, storage mounts, or boot parameters on a cluster node or router/proxy, stop and show the exact command in plain English so the user never gets locked out of SSH.
