#!/usr/bin/env bash
# ==============================================================================
# Fast simulator start for N drones (Gazebo + PX4 instances + XRCE-DDS agent).
#
# Same process names and tmux session ("skymind_exp") as skymind_px4/scripts/sitl_launch.sh, so its 'stop' and
# 'status' keep working. Difference: sitl_launch.sh lets Drone 1's PX4 start Gazebo and then starts the drones ONE
# AFTER ANOTHER (up to 90 s each); this starts Gazebo itself first, then ALL drones together, and waits for all at once.
#
# Usage: sim_launch.sh <pose2> "<extra poses x,y;x,y;...>" [--headless]
#   poses are Gazebo x=East, y=North (from the controller's SCENARIOS table; run_sim.sh passes them)
# Environment: PX4_GZ_WORLD, PX4_PARAM_* and SKYMIND_GPU are passed into every window.
# ==============================================================================
set -uo pipefail

SESSION="skymind_exp"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
POSE2="$1"; EXTRA_POSES="${2:-}"; HEADLESS="${3:-}"
READY_TIMEOUT_S=420    # heavy worlds (baylands) with the window open can take minutes for 10 drones
GAP_S=0.5            # starting all PX4 instances in the same instant lost a drone in testing; 0.5 s apart is enough

die() { echo "[ERROR] $*" >&2; exit 1; }
info() { echo "[INFO] $*"; }

[ -x "$PX4_BIN" ] || die "PX4 SITL binary not found: $PX4_BIN"
command -v MicroXRCEAgent >/dev/null || die "MicroXRCEAgent not in PATH"
tmux has-session -t "$SESSION" 2>/dev/null && die "tmux session $SESSION already exists - stop the simulator first"

# Everything each window needs, passed explicitly (an already-running tmux server would not inherit our env)
# PX4_GZ_NO_FOLLOW: otherwise EVERY drone grabs the Gazebo camera at start (camera locked, zoom does nothing)
ENVS="PX4_GZ_WORLD=${PX4_GZ_WORLD:-default} PX4_GZ_NO_FOLLOW=1"
for v in $(env | grep -oE '^PX4_PARAM_[A-Za-z0-9_]+'); do ENVS="$ENVS $v=${!v}"; done
[ "${SKYMIND_GPU:-0}" = "1" ] && ENVS="$ENVS GALLIUM_DRIVER=d3d12"
[ "$HEADLESS" = "--headless" ] && ENVS="$ENVS HEADLESS=1"

POSES=("0,0" "$POSE2")
IFS=';' read -ra XP <<< "$EXTRA_POSES"
for p in "${XP[@]}"; do [ -n "$p" ] && POSES+=("$p"); done
N=${#POSES[@]}

px4_cmd() {   # instance index, pose  (every drone joins the already-running Gazebo: PX4_GZ_STANDALONE=1)
    local i=$1 pose=$2 ns=""
    [ "$i" -gt 0 ] && ns="PX4_UXRCE_DDS_NS=uav_$i"
    echo "cd $PX4_DIR && env $ENVS PX4_GZ_STANDALONE=1 $ns PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=$pose $PX4_BIN -i $i; echo 'PX4 instance $i exited - press Enter'; read _"
}
win() { [ "$1" -eq 0 ] && echo "T2-px4-drone1" || { [ "$1" -eq 1 ] && echo "T3-px4-drone2" || echo "T3-px4-drone$(( $1 + 1 ))"; }; }
ready() { tmux capture-pane -J -pt "$SESSION:$(win "$1")" -S - 2>/dev/null | grep -q "Ready for takeoff"; }

# Gazebo exactly as PX4 starts it (px4-rc.gzsim): PX4's gz environment, server with the world, GUI as its own process
WORLD="${PX4_GZ_WORLD:-default}"
GZ_ENV="cd $PX4_DIR/build/px4_sitl_default/rootfs && . ./gz_env.sh && env $ENVS"
[ -f "$PX4_DIR/build/px4_sitl_default/rootfs/gz_env.sh" ] || die "gz_env.sh not found - build PX4 first (make px4_sitl)"

t0=$(date +%s)
tmux new-session -d -s "$SESSION" -n "T1-agent" "MicroXRCEAgent udp4 -p 8888; echo 'agent exited - press Enter'; read _"
tmux new-window -d -t "$SESSION" -n "T0-gazebo" \
    "$GZ_ENV gz sim --verbose=1 -r -s \$PX4_GZ_WORLDS/$WORLD.sdf; echo 'Gazebo server exited - press Enter'; read _"
if [ "$HEADLESS" != "--headless" ]; then
    tmux new-window -d -t "$SESSION" -n "T0-gazebo-gui" "$GZ_ENV gz sim -g; echo 'Gazebo window closed - press Enter'; read _"
fi
info "Starting Gazebo (world $WORLD)..."
until gz service -i --service "/world/$WORLD/scene/info" 2>&1 | grep -q "Service providers"; do
    [ $(( $(date +%s) - t0 )) -gt $READY_TIMEOUT_S ] && die "Gazebo world not up after ${READY_TIMEOUT_S} s - check: tmux attach -t $SESSION (window T0-gazebo)"
    sleep 1
done
info "Gazebo world ready after $(( $(date +%s) - t0 )) s. Starting all $N drones together..."

for (( i = 0; i < N; i++ )); do
    tmux new-window -d -t "$SESSION" -n "$(win "$i")" "$(px4_cmd "$i" "${POSES[$i]}")"
    sleep "$GAP_S"
done

while :; do
    left=()
    for (( i = 0; i < N; i++ )); do
        ready "$i" || left+=($(( i + 1 )))
    done
    [ ${#left[@]} -eq 0 ] && break
    # (no automatic restart: a restarted PX4 spawns a second model with the same name and breaks that drone)
    now=$(date +%s)
    if [ $(( (now - t0) % 10 )) -eq 0 ] && [ "${last_report:-}" != "$now" ]; then
        last_report=$now; info "$(( N - ${#left[@]} ))/$N drones ready after $(( now - t0 )) s (waiting for: ${left[*]})"
    fi
    if [ $(( $(date +%s) - t0 )) -gt $READY_TIMEOUT_S ]; then
        echo "[ERROR] not ready after ${READY_TIMEOUT_S} s: Drone(s) ${left[*]} - check: tmux attach -t $SESSION"
        exit 3
    fi
    sleep 1
done
info "Simulation stack started: $N drones in $(( $(date +%s) - t0 )) s. NOTHING has been armed."
