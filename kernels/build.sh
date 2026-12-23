#!/bin/bash
# build.sh: compile the five kernel libraries for the B70 against the torch in $VENV. Needs oneAPI 2026.1 (icpx); no GPU.
set -euo pipefail; cd "$(dirname "$0")"
T=$(echo "${VENV:?set VENV to the vLLM virtualenv}"/lib/python3*/site-packages/torch); [ -d "$T" ] || { echo "no torch in $VENV"; exit 1; }
command -v icpx >/dev/null || { set +eu; . /opt/intel/oneapi/setvars.sh >/dev/null; set -eu; }
for k in ${@:-b70_moe b70_dense b70_hc_fused b70_hc_down b70_gdn}; do
  icpx -std=c++20 -O2 -fPIC -shared -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg-g31-a0" \
    -isystem "$T/include" -isystem "$T/include/torch/csrc/api/include" $k.cpp -o $k.so \
    -L"$T/lib" -ltorch -ltorch_cpu -lc10 -lc10_xpu -Wl,-rpath,"$T/lib"
  echo "built $k.so"
done
