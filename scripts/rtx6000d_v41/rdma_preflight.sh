#!/usr/bin/env bash
set -euo pipefail

# Pre-flight OS, NUMA, PCIe/RDMA check and optional NUMA-aligned ib_map.json builder
# for Dual-Socket Lenovo Wentian (8x RTX PRO 6000D + dual-port/Socket-Direct RDMA).
#
# Usage:
#   bash rdma_preflight.sh
#   sudo bash rdma_preflight.sh --write-map /etc/sglang/ib_map.json

WRITE_MAP=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --write-map)
      WRITE_MAP="${2:?Missing output path after --write-map}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--write-map /etc/sglang/ib_map.json]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

echo "=== 1. Host RAM, memlock, NUMA balancing, THP ==="
if command -v free >/dev/null 2>&1; then
  free -h || true
fi
echo "ulimit -l: $(ulimit -l 2>/dev/null || echo unsupported)"
if [[ -r /proc/sys/kernel/numa_balancing ]]; then
  echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing) (recommend 0)"
fi
if [[ -r /sys/kernel/mm/transparent_hugepage/shmem_enabled ]]; then
  echo "thp shmem_enabled: $(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled) (recommend advise)"
fi

echo
echo "=== 2. GPU & RDMA PCIe/NUMA topology ==="
nvidia-smi topo -m || true
echo
if command -v ibdev2netdev >/dev/null 2>&1; then
  ibdev2netdev || true
fi
echo
if command -v ibv_devinfo >/dev/null 2>&1; then
  ibv_devinfo -v | grep -E 'hca_id:|link_layer:|state:|active_width:|active_speed:' || true
fi
echo
echo "GPUDirect / RDMA kernel modules:"
lsmod 2>/dev/null | grep -E 'nvidia_peermem|mlx5' || true

echo
echo "=== 3. Per-HCA NUMA nodes ==="
for d in /sys/class/infiniband/mlx5_*; do
  [[ -e "$d" ]] || continue
  hca="$(basename "$d")"
  numa="$(cat "$d/device/numa_node" 2>/dev/null || echo "unknown")"
  port_state="$(cat "$d/ports/1/state" 2>/dev/null || echo "unknown")"
  echo "  ${hca}: numa_node=${numa}, port1=${port_state}"
done

if command -v show_gids >/dev/null 2>&1; then
  echo
  echo "=== 4. RoCEv2 GIDs (use IPv4 RoCE v2 INDEX for MC_GID_INDEX if Ethernet) ==="
  show_gids || true
fi

echo
echo "=== 5. Generating NUMA-aligned GPU -> IB JSON mapping ==="
MAP_JSON="$(python3 - <<'PY'
import json, pathlib, subprocess, sys

try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
except Exception as exc:
    print(f"# Failed to query nvidia-smi: {exc}", file=sys.stderr)
    sys.exit(2)

gpu_numa = {}
for line in out.strip().splitlines():
    idx_s, bus_s = [x.strip() for x in line.split(",", 1)]
    # nvidia-smi outputs 00000000:xx:yy.z; Linux sysfs expects 0000:xx:yy.z
    parts = bus_s.lower().split(":", 1)
    bdf = f"{parts[0][-4:]}:{parts[1]}" if len(parts) == 2 else bus_s.lower()
    numa_file = pathlib.Path(f"/sys/bus/pci/devices/{bdf}/numa_node")
    numa = numa_file.read_text().strip() if numa_file.is_file() else "unknown"
    gpu_numa[idx_s] = numa

hcas_by_numa = {}
all_active = []
for hca_dir in sorted(pathlib.Path("/sys/class/infiniband").glob("mlx5_*")):
    state_f = hca_dir / "ports/1/state"
    state = state_f.read_text().strip() if state_f.is_file() else ""
    if "ACTIVE" not in state:
        continue
    numa_f = hca_dir / "device/numa_node"
    numa = numa_f.read_text().strip() if numa_f.is_file() else "unknown"
    hcas_by_numa.setdefault(numa, []).append(hca_dir.name)
    all_active.append(hca_dir.name)

if not all_active:
    print("# No ACTIVE mlx5_* HCAs found under /sys/class/infiniband.", file=sys.stderr)
    sys.exit(3)

mapping = {}
for idx_s, numa in gpu_numa.items():
    candidates = hcas_by_numa.get(numa) or all_active
    mapping[idx_s] = ",".join(candidates)

print(json.dumps(mapping, indent=2, sort_keys=True))
PY
)" || {
  echo "Could not auto-detect active mlx5_* HCAs; create ${WRITE_MAP:-/etc/sglang/ib_map.json} manually after inspecting output above." >&2
  exit 1
}

echo "${MAP_JSON}"

if [[ -n "${WRITE_MAP}" ]]; then
  mkdir -p "$(dirname "${WRITE_MAP}")"
  printf '%s\n' "${MAP_JSON}" > "${WRITE_MAP}"
  echo "Wrote NUMA-aligned mapping to ${WRITE_MAP}"
fi

echo
echo "=== Next: cross-node RDMA bandwidth sanity check ==="
echo "On Node P: ib_write_bw -d <mlx5_numa0> [-x <GID>] -F --report_gbits"
echo "On Node D: ib_write_bw -d <mlx5_numa0> [-x <GID>] -F --report_gbits <PREFILL_IP>"
echo "Repeat for <mlx5_numa1>."
