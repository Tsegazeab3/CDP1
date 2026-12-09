#!/usr/bin/env bash
# Builds the LiteWing flight code into a PC library (build/liblitewing_sil.so).
# The firmware sources are compiled unchanged from ../LiteWing; only stubs/ and
# sil_api.c are new.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FW="$HERE/../LiteWing/components"
CF="$FW/core/crazyflie"
mkdir -p "$HERE/build"

INC=(
  -I"$HERE/stubs"
  -I"$CF/modules/interface"
  -I"$CF/utils/interface"
  -I"$CF/utils/interface/lighthouse"
  -I"$CF/hal/interface"
  -I"$FW/config/include"
)

SRC=(
  "$CF/modules/src/pid.c"
  "$CF/utils/src/filter.c"
  "$CF/utils/src/num.c"
  "$CF/modules/src/attitude_pid_controller.c"
  "$CF/modules/src/position_controller_pid.c"
  "$CF/modules/src/controller_pid.c"
  "$CF/modules/src/power_distribution_stock.c"
  "$CF/modules/src/pptraj.c"
  "$CF/modules/src/pptraj_compressed.c"
  "$CF/modules/src/planner.c"
  "$HERE/sil_api.c"
)

# -ffp-contract=off and single-precision floats keep the maths close to the
# ESP32-S3, which has a single-precision FPU.
gcc -shared -fPIC -O2 -std=gnu11 -w -ffp-contract=off \
    "${INC[@]}" "${SRC[@]}" -lm \
    -Wl,--no-undefined \
    -o "$HERE/build/liblitewing_sil.so"
echo "built $HERE/build/liblitewing_sil.so"
