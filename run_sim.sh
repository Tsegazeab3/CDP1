#!/usr/bin/env bash
# ==============================================================================
# Run a SkyMind PX4 simulation end to end:
#   1. start Gazebo + PX4 drones + XRCE agent (ROS 2 launch: sim/skymind_sim.launch.py)
#   2. run the SkyMind controller (you type FLY to allow take-off)
#   3. stop the simulator when the controller ends
#
# Usage:
#   ./run_sim.sh                         # 2 drones, xcross scenario, avoidance on
#   ./run_sim.sh --scenario x4           # xcross | xcollide | x4 | plus4 | x6 | legacy
#   ./run_sim.sh --world baylands        # default | baylands | forest | lawn | walls | windy | ridge | a world file
#                                        # (real-world scenarios such as hct10 bring their own map: sim/make_world.py)
#   ./run_sim.sh --plan ~/skymind_plans/receipt_ring10_sipp.json   # fly a strategic plan (scenario from the plan)
#   ./run_sim.sh --plan ~/skymind_plans/receipt_rak_ops.json       # RAK mission: 9 deliveries + emergency flight
#                                        # (sim/rak_mission.py; the emergency drone is declared automatically)
#   ./run_sim.sh --headless              # no Gazebo window
#   ./run_sim.sh --check                 # pre-flight checks only, nothing arms
#   ./run_sim.sh --keep                  # leave the simulator running afterwards
#   ./run_sim.sh --stop                  # stop a simulator left running
#   ./run_sim.sh --no-trails             # routes and goals only, no live drone trails in the window
#   ./run_sim.sh --cpu                   # draw Gazebo on the CPU instead of the GPU
#   ./run_sim.sh -- --coordination none  # anything after -- goes to the controller
#
# Ctrl+C during flight goes to the controller, which lands the drones.
# Logs: ~/skymind_logs/<run>/
# ==============================================================================
set -eo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIM="$HERE/skymind_px4"
LOG_DIR="${LOG_DIR:-$HOME/skymind_logs}"
PID_FILE="$HOME/.skymind_sim.pid"
SCENARIO=""; WORLD=""; PLAN=""; HEADLESS=""; AUTH="--authorize"; KEEP=0; EXTRA=()

while [ $# -gt 0 ]; do
    case "$1" in
        --scenario) SCENARIO="$2"; shift 2 ;;
        --world)    WORLD="$2"; shift 2 ;;
        --plan)     PLAN="$(realpath "$2")"; shift 2 ;;
        --headless) HEADLESS="--headless"; shift ;;
        --check)    AUTH=""; shift ;;
        --keep)     KEEP=1; shift ;;
        --no-trails) NO_TRAILS="--no-trails"; shift ;;
        --stop)     STOP_ONLY=1; shift ;;
        --cpu)      export SKYMIND_GPU=0; shift ;;
        --)         shift; EXTRA=("$@"); break ;;
        -h|--help)  sed -n '2,25p' "$0"; exit 0 ;;
        *) echo "[ERROR] unknown option $1 (see --help)"; exit 1 ;;
    esac
done

sim_running() {
    pgrep -f "^MicroXRCEAgent" >/dev/null || pgrep -f "^gz sim" >/dev/null || pgrep -f "px4_sitl_default/bin/px4 -i" >/dev/null
}
stop_launch() {   # stop the launch started by this script (it shuts every process down), then any old tmux stack
    local pid; pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        echo "[INFO] Stopping the simulator..."
        # a simulation has nothing to save: ask every process of the stack to exit, force it after 3 s
        kill -TERM -- "-$pid" 2>/dev/null || true
        for _ in $(seq 6); do pgrep -g "$pid" >/dev/null || break; sleep 0.5; done
        kill -KILL -- "-$pid" 2>/dev/null || true      # (already gone is fine: set -e must not end the script here)
    fi
    rm -f "$PID_FILE"
    if tmux has-session -t skymind_exp 2>/dev/null; then "$SIM/scripts/sitl_launch.sh" stop >/dev/null 2>&1 || true; fi
    sim_running && echo "[WARN] some simulator processes are still running (check: ps aux | grep -E 'gz sim|px4|MicroXRCE')"
    true
}

# Draw Gazebo and QGC on the GPU (WSL d3d12 driver) unless --cpu or SKYMIND_GPU is already set
export SKYMIND_GPU="${SKYMIND_GPU:-1}"

if [ "${STOP_ONLY:-0}" = "1" ]; then stop_launch; echo "[INFO] Stopped."; exit 0; fi

# ROS 2 + px4_msgs
source /opt/ros/jazzy/setup.bash
source "$HOME/skymind_ws/install/setup.bash"

cd "$SIM"

# With a plan: take the scenario from the receipt, and use a coordination mode the controller allows with --plan
if [ -n "$PLAN" ]; then
    PLAN_SCENARIO="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('scenario',''))" "$PLAN")"
    if [ -n "$SCENARIO" ] && [ -n "$PLAN_SCENARIO" ] && [ "$SCENARIO" != "$PLAN_SCENARIO" ]; then
        echo "[ERROR] --scenario $SCENARIO but the plan is for '$PLAN_SCENARIO'"; exit 1
    fi
    SCENARIO="${SCENARIO:-$PLAN_SCENARIO}"
    case " ${EXTRA[*]} " in
        *" --coordination "*) ;;
        *) EXTRA+=(--coordination tactical) ;;   # --plan needs tactical or none; tactical keeps the safety layer on
    esac
    # A receipt with an EMERGENCY drone (sim/rak_mission.py): declare it to the tactical layer (it keeps its path)
    EMERG="$(python3 -c "import json,sys; d=json.load(open(sys.argv[1]))['drones']; print(next((k for k,v in d.items() if v.get('priority')=='EMERGENCY'),''))" "$PLAN")"
    case " ${EXTRA[*]} " in
        *" --emergency "*|*" --coordination none "*) ;;
        *) [ -n "$EMERG" ] && EXTRA+=(--emergency "$EMERG") && echo "[skymind] receipt declares UAV $EMERG as EMERGENCY" ;;
    esac
fi
SCENARIO="${SCENARIO:-xcross}"

# Number of drones, from the controller's SCENARIOS table (the launch file reads the spawn poses itself)
WANT="$(python3 - "$SCENARIO" <<'EOF'
import sys
src = open('skymind_controller.py').read()
s = src.index('SCENARIOS = {'); e = src.index('SCENARIO = ', s)
ns = {}; exec(src[s:e], {'dict': dict}, ns)
sc = ns['SCENARIOS'].get(sys.argv[1])
if sc is None:
    sys.exit(f"[ERROR] unknown scenario {sys.argv[1]!r}; choose from {', '.join(ns['SCENARIOS'])}")
print(2 + len([p for p in sc.get('gz_extra_poses', '').split(';') if p]), sc.get('gz_world', ''))
EOF
)"
read -r WANT SC_WORLD <<< "$WANT"
WORLD="${WORLD:-${SC_WORLD:-default}}"     # the scenario's own map (real-world scenarios), else PX4's default world

WORLDS_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}/Tools/simulation/gz/worlds"
WORLD="${WORLD/#\~/$HOME}"
if [[ "$WORLD" == */* || "$WORLD" == *.sdf || "$WORLD" == *.world ]]; then    # a world file, e.g. a real map
    [ -f "$WORLD" ] || { echo "[ERROR] world file not found: $WORLD"; exit 1; }
    WORLD_NAME="$(grep -oP '<world name="\K[^"]+' "$WORLD" | head -1)"
elif [ -f "$WORLDS_DIR/$WORLD.sdf" ]; then
    WORLD_NAME="$WORLD"
else
    echo "[ERROR] unknown world '$WORLD'. Available: $(ls "$WORLDS_DIR" | sed 's/\.sdf$//' | tr '\n' ' ') or a world file path"
    exit 1
fi

# Never touch a simulator that is already running (it may be someone's session): ask to stop it first
if sim_running; then
    echo "[ERROR] A simulator is already running. Stop it first with:  $0 --stop"
    exit 1
fi

# Start the simulator (sim/skymind_sim.launch.py) in its own session, so Ctrl+C reaches only the controller
mkdir -p "$LOG_DIR"
READY_FILE="$LOG_DIR/.sim_ready"; rm -f "$READY_FILE"
GPU_ARG=true; [ "$SKYMIND_GPU" = "0" ] && GPU_ARG=false
HL_ARG=false; [ -n "$HEADLESS" ] && HL_ARG=true
echo "[INFO] Starting simulator: scenario $SCENARIO ($WANT drones), world $WORLD"
setsid ros2 launch "$HERE/sim/skymind_sim.launch.py" scenario:="$SCENARIO" world:="$WORLD" \
    headless:="$HL_ARG" gpu:="$GPU_ARG" ready_file:="$READY_FILE" > "$LOG_DIR/sim.log" 2>&1 < /dev/null &
LAUNCH_PID=$!
echo "$LAUNCH_PID" > "$PID_FILE"

OVERLAY_PID=""; TAIL_PID=""
stop_sim() {
    [ -n "$OVERLAY_PID" ] && kill "$OVERLAY_PID" 2>/dev/null
    [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null
    if [ "$KEEP" = "1" ]; then
        echo "[INFO] Simulator left running (--keep). Stop it with: $0 --stop"
    else
        stop_launch
    fi
}
trap stop_sim EXIT

# Show the simulator's progress lines while waiting for every drone to be ready
tail -n +1 -F "$LOG_DIR/sim.log" 2>/dev/null | grep --line-buffered "\[skymind\]" &
TAIL_PID=$!
t0=$(date +%s)
until [ -f "$READY_FILE" ]; do
    if ! kill -0 "$LAUNCH_PID" 2>/dev/null; then
        sleep 1; echo "[ERROR] The simulator stopped while starting - nothing will fly. Full log: $LOG_DIR/sim.log"; exit 1
    fi
    if [ $(( $(date +%s) - t0 )) -gt 420 ]; then
        echo "[ERROR] Not all drones ready after 420 s - nothing will fly. Full log: $LOG_DIR/sim.log"; exit 1
    fi
    sleep 1
done
sleep 0.5; kill "$TAIL_PID" 2>/dev/null; TAIL_PID=""

# Grid, routes, goals and live trails in the Gazebo window (visual only)
if [ -z "$HEADLESS" ]; then
    python3 -u "$HERE/sim_overlay.py" --scenario "$SCENARIO" --world "$WORLD_NAME" ${PLAN:+--plan "$PLAN"} ${NO_TRAILS:-} > "$LOG_DIR/overlay.log" 2>&1 &
    OVERLAY_PID=$!
fi

# Wait until EVERYTHING is loaded (drones are ready; with a window: Gazebo window + overlay drawn), then hand over
if [ -n "$OVERLAY_PID" ]; then
    echo "[INFO] Waiting for the Gazebo window to finish loading..."
    until grep -q "routes and goals drawn" "$LOG_DIR/overlay.log" 2>/dev/null; do
        kill -0 "$OVERLAY_PID" 2>/dev/null || { echo "[WARN] overlay stopped early - see $LOG_DIR/overlay.log"; break; }
        sleep 1
    done
fi
echo
echo "=================================================================="
echo " READY: all $WANT drones and Gazebo are loaded. Nothing is armed."
echo "=================================================================="
echo
echo "[INFO] Starting controller. ${AUTH:+Type FLY when asked to allow take-off. }Ctrl+C lands the drones."
echo
# Ctrl+C must reach only the controller (it lands the drones); this script waits for it to finish.
# (a no-op handler, not "trap '' INT": an ignored signal would be inherited and the controller couldn't land)
trap ':' INT
python3 skymind_controller.py --scenario "$SCENARIO" $AUTH ${PLAN:+--plan "$PLAN"} --log-dir "$LOG_DIR" "${EXTRA[@]}" || true
trap - INT

echo "[INFO] Controller finished. Logs in $LOG_DIR"
# ESP-NOW logs for this flight (model of the drone-to-drone link, driven by the measured positions): every 40-byte
# message, every reception or loss, latency and data age -> espnow_*.csv / espnow_summary.json in the run directory
RUN_DIR="$(ls -td "$LOG_DIR"/*/ 2>/dev/null | head -1)"
if [ -n "$RUN_DIR" ] && [ "$(wc -l < "$RUN_DIR/telemetry.csv" 2>/dev/null || echo 0)" -gt 50 ]; then
    echo "[INFO] Building ESP-NOW logs for $RUN_DIR ..."
    python3 "$HERE/sim/espnow_emulator.py" --telemetry "$RUN_DIR/telemetry.csv" || echo "[WARN] ESP-NOW logs failed"
fi
