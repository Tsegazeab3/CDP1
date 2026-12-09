#!/usr/bin/env bash
# ==============================================================================
# SkyMind UTM: one-time setup on a PC that already has the PX4 stream environment
# (Ubuntu 24.04, ROS 2 Jazzy, PX4-Autopilot v1.18 SITL built, Gazebo Harmonic, Micro XRCE-DDS agent, px4_msgs).
#
#   cd skymind_px4/utm && ./setup.sh
#
# Options (environment variables):
#   PX4_DIR=~/PX4-Autopilot          where PX4-Autopilot is
#   SKYMIND_ROS_WS=~/skymind_ws      ROS 2 workspace that has px4_msgs built (install/setup.bash)
#
# What it does: checks the tools, copies the Gazebo world skymind_rak.sdf into PX4, installs the Python
# libraries into utm/vendor (nothing system-wide), runs the automated tests and prints how to start.
# The first server start makes a fresh database, signing key, fleet key and the three demo accounts
# (passwords in utm/data/initial_credentials.txt).
# ==============================================================================
set -euo pipefail
UTM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
ROS_WS="${SKYMIND_ROS_WS:-$HOME/skymind_ws}"
ok()   { echo "  [ok]   $*"; }
bad()  { echo "  [MISSING] $*"; MISSING=1; }
MISSING=0

echo "== checking the environment"
[ -f /opt/ros/jazzy/setup.bash ] && ok "ROS 2 Jazzy" || bad "ROS 2 Jazzy (/opt/ros/jazzy)"
command -v gz >/dev/null && ok "Gazebo $(gz sim --versions 2>/dev/null | head -1)" || bad "Gazebo Harmonic (gz)"
[ -x "$PX4_DIR/build/px4_sitl_default/bin/px4" ] && ok "PX4 SITL in $PX4_DIR" \
  || bad "PX4 SITL build: cd $PX4_DIR && make px4_sitl  (or set PX4_DIR=...)"
command -v MicroXRCEAgent >/dev/null && ok "Micro XRCE-DDS agent" || bad "MicroXRCEAgent"
[ -f "$ROS_WS/install/setup.bash" ] && ok "ROS workspace $ROS_WS (px4_msgs)" \
  || bad "px4_msgs workspace: set SKYMIND_ROS_WS=<workspace with install/setup.bash>"
command -v tmux >/dev/null && ok "tmux" || bad "tmux: sudo apt install tmux"
python3 -m pip --version >/dev/null 2>&1 && ok "pip" || bad "pip: sudo apt install python3-pip"
[ -f "$UTM/../cpa_math.py" ] && ok "cpa_math.py next to utm/" || bad "cpa_math.py (it is in skymind_px4/)"
[ "$MISSING" = 0 ] || { echo "fix the MISSING items above, then run ./setup.sh again"; exit 1; }

echo "== Gazebo world"
cp "$UTM/sim/worlds/skymind_rak.sdf" "$PX4_DIR/Tools/simulation/gz/worlds/skymind_rak.sdf"
ok "skymind_rak.sdf -> $PX4_DIR/Tools/simulation/gz/worlds/"

echo "== Python libraries -> utm/vendor"
python3 -m pip install -q --upgrade --target "$UTM/vendor" -r "$UTM/requirements.txt" --break-system-packages 2>/dev/null \
  || python3 -m pip install -q --upgrade --target "$UTM/vendor" -r "$UTM/requirements.txt"
ok "installed"

echo "== automated tests"
if python3 -c "import pytest" 2>/dev/null; then (cd "$UTM" && ./skymind test) else echo "  (pytest not installed: sudo apt install python3-pytest, then ./skymind test)"; fi

cat <<MSG

== ready. From $UTM:
  1. sim/sim.sh start --gui                        Gazebo + six PX4 drones (add --qgc for QGroundControl)
  2. SKYMIND_ROS_WS=$ROS_WS sim/services.sh start   UTM server + fleet service (simulation clock)
  3. open http://127.0.0.1:8800 and log in          accounts: utm/data/initial_credentials.txt
  4. demo (optional): start step 2 with '--demo-ctl /tmp/ctl.json', then  python3 sim/scenario.py --ctl /tmp/ctl.json
  Stop: sim/services.sh stop, then sim/sim.sh stop
MSG
