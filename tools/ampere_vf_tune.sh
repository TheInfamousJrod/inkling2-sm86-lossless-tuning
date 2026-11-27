#!/usr/bin/env bash
# Bounded, safe Ampere (RTX 3090 / SM86) V/F curve undervolt + clock ceiling + power cap helper.
# Shifts the V/F curve upward via NVML nvmlDeviceSetGpcClkVfOffset while capping unstable light-load
# peaks via `nvidia-smi -lgc 0,<max_clk>`. Never touches memory clocks.
#
# Usage:
#   sudo ./ampere_vf_tune.sh <gpu_idx> <vf_offset_mhz> <max_clk_mhz> [power_limit_w]
#   sudo ./ampere_vf_tune.sh reset <gpu_idx1> [gpu_idx2 ...]
#
# Example (RTX 3090 300W Eco-Turbo):
#   sudo ./ampere_vf_tune.sh 0 120 1920 300
set -euo pipefail

MAX_VF_OFFSET="${AMPERE_MAX_VF_OFFSET:-150}"
MIN_CLK="${AMPERE_MIN_CLK:-1500}"
MAX_CLK="${AMPERE_MAX_CLK:-2100}"
MAX_PWR="${AMPERE_MAX_PWR:-350}"

apply_vf_offset() {
  local idx="$1" off="$2"
  python3 - "$idx" "$off" <<'PY'
import ctypes, sys
idx, off = int(sys.argv[1]), int(sys.argv[2])
nvml = ctypes.CDLL("libnvidia-ml.so.1")
assert nvml.nvmlInit_v2() == 0, "nvmlInit failed"
try:
    h = ctypes.c_void_p()
    assert nvml.nvmlDeviceGetHandleByIndex_v2(idx, ctypes.byref(h)) == 0
    fn = nvml.nvmlDeviceSetGpcClkVfOffset
    fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
    rc = fn(h, off)
    print(f"GPU {idx}: vf_offset={off}MHz rc={rc}")
    assert rc == 0, f"nvmlDeviceSetGpcClkVfOffset failed rc={rc}"
finally:
    nvml.nvmlShutdown()
PY
}

if [ "${1:-}" = "reset" ]; then
  shift
  for idx in "$@"; do
    nvidia-smi -i "$idx" -rgc >/dev/null || true
    apply_vf_offset "$idx" 0 || true
  done
  exit 0
fi

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <gpu_idx> <vf_offset_mhz 0..$MAX_VF_OFFSET> <max_clk_mhz 0|$MIN_CLK..$MAX_CLK> [power_w]" >&2
  exit 1
fi

IDX="$1"
VF="$2"
CLK="$3"
PWR="${4:-}"

if ! [[ "$IDX" =~ ^[0-9]+$ ]]; then echo "Invalid GPU index: $IDX" >&2; exit 1; fi
if [ "$VF" -lt 0 ] || [ "$VF" -gt "$MAX_VF_OFFSET" ]; then echo "VF offset out of safe bounds (0..$MAX_VF_OFFSET): $VF" >&2; exit 1; fi
if [ "$CLK" -ne 0 ] && { [ "$CLK" -lt "$MIN_CLK" ] || [ "$CLK" -gt "$MAX_CLK" ]; }; then
  echo "Max clock out of safe bounds (0 or $MIN_CLK..$MAX_CLK): $CLK" >&2; exit 1
fi

nvidia-smi -i "$IDX" -pm 1 >/dev/null
if [ -n "$PWR" ]; then
  if [ "$PWR" -lt 150 ] || [ "$PWR" -gt "$MAX_PWR" ]; then echo "Power limit out of safe bounds (150..$MAX_PWR): $PWR" >&2; exit 1; fi
  nvidia-smi -i "$IDX" -pl "$PWR" >/dev/null
fi
if [ "$CLK" -eq 0 ]; then
  nvidia-smi -i "$IDX" -rgc >/dev/null
else
  nvidia-smi -i "$IDX" -lgc "0,$CLK" >/dev/null
fi
apply_vf_offset "$IDX" "$VF"
