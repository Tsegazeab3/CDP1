#!/usr/bin/env bash
# ==============================================================================
# SkyMind experiment simulation launcher (PX4 SITL x2 + Gazebo Harmonic + XRCE-DDS agent)
#
# Starts ONLY the simulation stack. It never starts the SkyMind controller and never arms anything.
# Drone 2's Gazebo spawn pose is read from the controller's SCENARIOS table, so the spawn always
# matches the geometry the controller will cross-check at start-up.
#
# Usage:
#   scripts/sitl_launch.sh start [--scenario xcross|legacy] [--headless]
#   scripts/sitl_launch.sh status
#   scripts/sitl_launch.sh stop
#
# tmux session "skymind_exp":  T1-agent | T2-px4-drone1 | T3-px4-drone2 | T4-qgc (optional)
# Attach with: tmux attach -t skymind_exp      (detach: Ctrl+b d)
# ==============================================================================
set -euo pipefail

SESSION="skymind_exp"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PX4_BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
QGC_BIN="${QGC_BIN:-/mnt/c/Users/user/Downloads/QGroundControl-x86_64.AppImage}"
SCENARIO="xcross"
HEADLESS=0

die() { echo "[ERROR] $*" >&2; exit 1; }
info() { echo "[INFO] $*"; }

running() {
    pgrep -f "^$PX4_BIN" >/dev/null 2>&1 || pgrep -f "^gz sim" >/dev/null 2>&1 \
        || pgrep -f "^MicroXRCEAgent" >/dev/null 2>&1
}

status() {
    echo "--- processes ---"
    pgrep -af "^(MicroXRCEAgent|$PX4_BIN|gz sim|python3 skymind_controller)" || echo "(none)"
    echo "--- tmux ---"
    tmux list-windows -t "$SESSION" 2>/dev/null || echo "(no session $SESSION)"
}

stop() {
    info "Stopping simulation stack (any SkyMind controller must already have finished / been stopped)."
    if pgrep -f "^python3 skymind_controller.py" >/dev/null 2>&1; then
        echo "[WARN] a skymind_controller.py process is still running. Stop it first with Ctrl+C in its terminal"
        echo "       (Ctrl+C lands airborne drones). Refusing to kill the simulator underneath it."
        exit 2
    fi
    pkill -INT -f "^$PX4_BIN" 2>/dev/null || true
    sleep 2
    pkill -f "^$PX4_BIN" 2>/dev/null || true
    pkill -f "^gz sim" 2>/dev/null || true; pkill -f "^ruby .*gz sim" 2>/dev/null || true
    true 2>/dev/null || true
    pkill -f "^MicroXRCEAgent" 2>/dev/null || true
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    # Gazebo takes several seconds to exit; wait so that 'stop && start' works (observed 2026-11-26).
    for _ in $(seq 1 20); do
        running || break
        sleep 1
    done
    if running; then
        echo "[WARN] simulator processes still alive after 20 s - sending SIGKILL to simulator processes only"
        pkill -KILL -f "^$PX4_BIN" 2>/dev/null || true
        pkill -KILL -f "^gz sim" 2>/dev/null || true; pkill -KILL -f "^ruby .*gz sim" 2>/dev/null || true
        pkill -KILL -f "^MicroXRCEAgent" 2>/dev/null || true
        sleep 1
    fi
    running && die "simulator processes are still running - check 'status'"
    info "Stopped."
}

start() {
    [ -x "$PX4_BIN" ] || die "PX4 SITL binary not found: $PX4_BIN (build with: cd $PX4_DIR && make px4_sitl)"
    command -v MicroXRCEAgent >/dev/null || die "MicroXRCEAgent not in PATH"
    command -v tmux >/dev/null || die "tmux not installed"
    if running; then
        status
        die "a simulator/agent is already running. Run '$0 stop' first (avoids duplicate instances)."
    fi
    POSE2="$(cd "$WS" && python3 -c "
import ast, sys
src = open('skymind_controller.py').read()
start = src.index('SCENARIOS = {'); end = src.index('SCENARIO = ', start)
ns = {}; exec(src[start:end], {'dict': dict}, ns)
print(ns['SCENARIOS']['$SCENARIO']['gz_pose_uav2'])
")" || die "unknown scenario '$SCENARIO'"
    info "Scenario '$SCENARIO': Drone 1 Gazebo pose 0,0 | Drone 2 Gazebo pose $POSE2 (Gazebo x=East, y=North)"
    local hl=""
    [ "$HEADLESS" = "1" ] && hl="HEADLESS=1 "
    # SKYMIND_GPU=1: render Gazebo and QGC on the GPU through WSL's D3D12 driver (default: CPU / llvmpipe)
    local gpu=""
    # SKYMIND_GPU=qgc (default): GPU for QGroundControl only - Gazebo's server stalls (RTF 0) with d3d12 on this machine
    local qgpu=""
    [ "${SKYMIND_GPU:-0}" = "1" ] && gpu="GALLIUM_DRIVER=d3d12 " && info "GPU rendering ON for Gazebo and QGC (GALLIUM_DRIVER=d3d12)"
    [ "${SKYMIND_GPU:-0}" = "qgc" ] && qgpu="GALLIUM_DRIVER=d3d12 " && info "GPU rendering ON for QGroundControl only"

    tmux new-session -d -s "$SESSION" -n "T1-agent" \
        "MicroXRCEAgent udp4 -p 8888; read -p 'agent exited - Enter to close'"
    sleep 1
    local d1cmd="cd $PX4_DIR && ${gpu}${hl}PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=0,0 $PX4_BIN -i 0; read -p 'PX4 instance 0 exited - Enter to close'"
    tmux new-window -t "$SESSION" -n "T2-px4-drone1" "$d1cmd"
    info "Waiting for Gazebo + Drone 1 (instance 0, MAV_SYS_ID 1, ROS namespace /fmu)..."
    local respawn=0
    for _ in $(seq 1 60); do
        tmux capture-pane -J -pt "$SESSION:T2-px4-drone1" 2>/dev/null | grep -q "Ready for takeoff" && break
        # PX4's start script gives Gazebo ~30 s to bring up the world; on a cold, busy start that is too short and
        # PX4 instance 0 exits ("Timed out waiting for Gazebo world"). Restart it (Gazebo is usually up by then).
        if tmux capture-pane -J -pt "$SESSION:T2-px4-drone1" -S -300 2>/dev/null | grep -q "Timed out waiting for Gazebo world" \
           && [ $respawn -lt 2 ]; then
            respawn=$((respawn+1))
            echo "[WARN] Drone 1: PX4 timed out waiting for the Gazebo world - restarting instance 0 (attempt $respawn)"
            tmux kill-window -t "$SESSION:T2-px4-drone1" 2>/dev/null || true
            sleep 3
            tmux new-window -t "$SESSION" -n "T2-px4-drone1" "$d1cmd"
        fi
        sleep 2
    done
    tmux capture-pane -J -pt "$SESSION:T2-px4-drone1" | grep -q "Ready for takeoff" \
        || echo "[WARN] Drone 1 did not report 'Ready for takeoff' within 120 s - check window T2"
    tmux new-window -t "$SESSION" -n "T3-px4-drone2" \
        "cd $PX4_DIR && ${hl}PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=$POSE2 PX4_UXRCE_DDS_NS=uav_1 $PX4_BIN -i 1; read -p 'PX4 instance 1 exited - Enter to close'"
    info "Waiting for Drone 2 (instance 1, MAV_SYS_ID 2, ROS namespace /uav_1/fmu)..."
    for _ in $(seq 1 45); do
        tmux capture-pane -J -pt "$SESSION:T3-px4-drone2" 2>/dev/null | grep -q "Ready for takeoff" && break
        sleep 2
    done
    tmux capture-pane -J -pt "$SESSION:T3-px4-drone2" | grep -q "Ready for takeoff" \
        || echo "[WARN] Drone 2 did not report 'Ready for takeoff' within 90 s - check window T3"
    # Extra drones (instances 2..): SKYMIND_EXTRA_POSES="x,y;x,y" (Gazebo x=East, y=North), namespaces /uav_2/fmu, ...
    local k=2
    IFS=';' read -ra XP <<< "${SKYMIND_EXTRA_POSES:-}"
    for pose in "${XP[@]}"; do
        [ -z "$pose" ] && continue
        tmux new-window -t "$SESSION" -n "T3-px4-drone$((k+1))" \
            "cd $PX4_DIR && ${hl}PX4_GZ_STANDALONE=1 PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=$pose PX4_UXRCE_DDS_NS=uav_$k $PX4_BIN -i $k; read -p 'PX4 instance $k exited - Enter to close'"
        info "Waiting for Drone $((k+1)) (instance $k, MAV_SYS_ID $((k+1)), ROS namespace /uav_$k/fmu, pose $pose)..."
        for _ in $(seq 1 45); do
            tmux capture-pane -J -pt "$SESSION:T3-px4-drone$((k+1))" 2>/dev/null | grep -q "Ready for takeoff" && break
            sleep 2
        done
        tmux capture-pane -J -pt "$SESSION:T3-px4-drone$((k+1))" | grep -q "Ready for takeoff" \
            || echo "[WARN] Drone $((k+1)) did not report 'Ready for takeoff' within 90 s"
        k=$((k+1))
    done
    if [ "$HEADLESS" != "1" ] && [ -x "$QGC_BIN" ]; then
        tmux new-window -t "$SESSION" -n "T4-qgc" "${gpu}${qgpu}QT_QPA_PLATFORM=xcb $QGC_BIN; read -p 'QGC exited - Enter to close'"
    fi
    info "Simulation stack started. NOTHING has been armed. Next: run the pre-flight check (see EXPERIMENT_EXECUTION_GUIDE.md)."
    status
}

cmd="${1:-}"; shift || true
while [ $# -gt 0 ]; do
    case "$1" in
        --scenario) SCENARIO="$2"; shift 2 ;;
        --headless) HEADLESS=1; shift ;;
        *) die "unknown option $1" ;;
    esac
done
case "$cmd" in
    start) start ;;
    stop) stop ;;
    status) status ;;
    *) sed -n '2,17p' "$0"; exit 1 ;;
esac
