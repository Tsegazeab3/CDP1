#!/usr/bin/env bash
# ==============================================================================
# SkyMind ground-only arming test - OPERATOR-RUN wrapper (arms both drones ON THE GROUND; no takeoff path exists)
#
# Run ONLY after the readiness checks in FINAL_FLIGHT_EXECUTION_GUIDE.md, in an interactive terminal:
#     ~/skymind_ws/scripts/ground_test_attempt.sh attempt3
#
# 1. starts two READ-ONLY monitors in the background (independent PX4 monitor, Gazebo ground truth)
# 2. runs the controller in THIS terminal: you must type FLY yourself at its prompt (nothing types it for you)
# 3. evaluates the run with tools/ground_test_check.py (PASS / FAIL / UNVERIFIED / INCOMPLETE per criterion)
# Evidence: ~/skymind_recovery/mission_logs/preflight/ground_test_<label>_<UTC>/
# ==============================================================================
set -uo pipefail
LABEL="${1:-attempt}"
WS="$HOME/skymind_ws"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
EV="$HOME/skymind_recovery/mission_logs/preflight/ground_test_${LABEL}_${STAMP}"
MON_S=180

[ -t 0 ] || { echo "[ERROR] needs an interactive terminal (you must type FLY yourself)"; exit 1; }
if pgrep -f "python3 .*skymind_controller\.py" >/dev/null; then
    echo "[ERROR] a skymind_controller.py process is already running - not starting a second one"; exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
# shellcheck disable=SC1091
source "$WS/install/setup.bash"
cd "$WS" || exit 1
mkdir -p "$EV"
git rev-parse HEAD > "$EV/git_head.txt"
date -u +%FT%TZ > "$EV/start_utc.txt"

echo "[INFO] starting read-only monitors for ${MON_S} s (evidence: $EV)"
python3 tools/independent_monitor.py "$EV/independent_monitor.json" "$MON_S" > "$EV/independent_monitor.log" 2>&1 &
MON_PID=$!
python3 tools/gazebo_truth_monitor.py --seconds "$MON_S" --csv "$EV/gazebo_truth.csv" --json "$EV/gazebo_truth.json" \
    > "$EV/gazebo_truth.log" 2>&1 &
TRUTH_PID=$!
sleep 3

echo "[INFO] launching the ground-only test. At the prompt type FLY (ground test only). Ctrl+C aborts (DISARM/LAND)."
python3 skymind_controller.py --scenario xcross --coordination cpa --arm-only --authorize --hold-s 5 \
    --log-dir "$EV" --run-label "ground-arm-test-${LABEL}" 2>&1 | tee "$EV/console_ground_arm_test.txt"
CTRL_EXIT=${PIPESTATUS[0]}
echo "controller exit=$CTRL_EXIT" | tee -a "$EV/console_ground_arm_test.txt"

echo "[INFO] waiting for the monitors to finish (they run ${MON_S} s from start) ..."
wait "$MON_PID" "$TRUTH_PID"
RUN="$(find "$EV" -maxdepth 1 -type d -name '*ground-arm-test*' | head -1)"
if [ -z "$RUN" ]; then
    echo "[ERROR] no run directory found - controller did not start logging"; exit 1
fi
python3 tools/ground_test_check.py --run "$RUN" --monitor "$EV/independent_monitor.json" \
    --truth "$EV/gazebo_truth.json" --out "$EV/ground_test_check.csv" | tee "$EV/ground_test_check.txt"
echo "[INFO] evidence directory: $EV"
echo "[INFO] verify the vehicles yourself in QGroundControl and with: python3 tools/telemetry_audit.py --seconds 5"
