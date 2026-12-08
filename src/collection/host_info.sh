#!/usr/bin/env bash
# Print a JSON description of this machine. Stored in every run manifest so models can be
# evaluated per host (the legacy dataset comes from a single laptop).
set -euo pipefail
cpu_model=$(awk -F: '/model name/ {gsub(/^ +/, "", $2); print $2; exit}' /proc/cpuinfo 2>/dev/null || echo unknown)
nproc_online=$(nproc)
mem_kb=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
swap_kb=$(awk '/SwapTotal/ {print $2}' /proc/meminfo)
kernel=$(uname -r)
arch=$(uname -m)
distro=$( (. /etc/os-release 2>/dev/null && echo "${PRETTY_NAME:-unknown}") || echo unknown)
governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)
virt=$(systemd-detect-virt 2>/dev/null || echo unknown)
machine_id=$(cat /etc/machine-id 2>/dev/null || hostname)
host_id=${HOST_ID:-$(printf '%s' "$machine_id" | sha256sum | cut -c1-12)}
python3 - "$host_id" "$cpu_model" "$nproc_online" "$mem_kb" "$swap_kb" "$kernel" "$arch" "$distro" "$governor" "$virt" <<'PY'
import json, sys
keys = ["host_id", "cpu_model", "nproc", "mem_kb", "swap_kb", "kernel", "arch", "distro", "cpu_governor", "virtualization"]
values = sys.argv[1:]
info = dict(zip(keys, values))
for k in ("nproc", "mem_kb", "swap_kb"):
    info[k] = int(info[k])
print(json.dumps(info, indent=2))
PY
