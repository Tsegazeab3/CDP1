#!/usr/bin/env bash
# ==============================================================================
# SkyMind UTM simulation: Gazebo world "skymind_rak" (origin = UTM map origin 25.780 N 55.960 E) + six PX4 SITL x500
# drones spawned on their real Ras Al Khaimah home pads (poses from skymind_utm.demo) + the XRCE-DDS agent.
# Starts ONLY the simulation. The SkyMind fleet service (skymind_fleet) arms and flies the drones.
#
#   utm/sim/sim.sh start [--gui] [--qgc]     Gazebo headless unless --gui; QGroundControl with --qgc
#   utm/sim/sim.sh status | stop
#
# tmux session "skymind_utm": agent | px4-0 .. px4-5 | qgc
# PX4 settings applied to every instance after boot (see PARAMS): 12 m/s cruise is commanded by the fleet service;
# MPC_XY_VEL_MAX 14 gives headroom above it, MPC_Z_VEL_MAX_DN 2 allows the 2 m/s descent the planner assumes.
# NAV_DLL_ACT 0: no GCS heartbeat is required to arm (the SkyMind fleet service is the link; PX4's Offboard-loss
# failsafe still lands a drone whose setpoint stream stops). With QGroundControl running the check passes anyway.
# ==============================================================================
set -euo pipefail
SESSION="skymind_utm"
PX4_DIR="${PX4_DIR:-$HOME/PX4-Autopilot}"
PX4_BIN="$PX4_DIR/build/px4_sitl_default/bin/px4"
UTM="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QGC_BIN="${QGC_BIN:-$HOME/QGroundControl-x86_64.AppImage}"; [ -x "$QGC_BIN" ] || QGC_BIN=/mnt/c/Users/user/Downloads/QGroundControl-x86_64.AppImage
PARAMS="NAV_DLL_ACT 0;MPC_XY_VEL_MAX 14;MPC_Z_VEL_MAX_DN 2.0;MPC_Z_VEL_MAX_UP 3.0;MPC_LAND_SPEED 1.0;COM_DISARM_LAND 2"
GUI=0; QGC=0

die() { echo "[ERROR] $*" >&2; exit 1; }
info() { echo "[INFO] $*"; }
running() { pgrep -f "^$PX4_BIN" >/dev/null 2>&1 || pgrep -f "gz sim" >/dev/null 2>&1 || pgrep -f "^MicroXRCEAgent" >/dev/null 2>&1; }

status() {
  pgrep -af "^(MicroXRCEAgent|$PX4_BIN)|gz sim" | cut -c1-150 || echo "(no simulator processes)"
  tmux list-windows -t "$SESSION" 2>/dev/null || echo "(no tmux session $SESSION)"
}

stop() {
  if pgrep -f "skymind_fleet" >/dev/null 2>&1; then
    echo "[WARN] the fleet service is still running; stop it first (it lands airborne drones on Ctrl+C)"; exit 2
  fi
  pkill -INT -f "^$PX4_BIN" 2>/dev/null || true; sleep 2
  pkill -f "^$PX4_BIN" 2>/dev/null || true
  pkill -f "gz sim" 2>/dev/null || true
  pkill -f "^MicroXRCEAgent" 2>/dev/null || true
  pkill -f "QGroundControl" 2>/dev/null || true
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  for _ in $(seq 1 20); do running || break; sleep 1; done
  if running; then pkill -KILL -f "^$PX4_BIN" 2>/dev/null || true; pkill -KILL -f "gz sim" 2>/dev/null || true
    pkill -KILL -f "^MicroXRCEAgent" 2>/dev/null || true; sleep 1; fi
  running && die "simulator processes still running"
  info "stopped"
}

wait_text() {   # window, text, seconds
  for _ in $(seq 1 $(( $3 / 2 ))); do
    local tgt="$1"; [[ "$tgt" == @* ]] || tgt="$SESSION:$tgt"
    tmux capture-pane -J -pt "$tgt" -S -2000 2>/dev/null | grep -q "$2" && return 0
    sleep 2
  done
  return 1
}

start() {
  [ -x "$PX4_BIN" ] || die "PX4 SITL binary not found: $PX4_BIN"
  [ -f "$PX4_DIR/Tools/simulation/gz/worlds/skymind_rak.sdf" ] || die "world skymind_rak.sdf missing"
  running && { status; die "already running: '$0 stop' first"; }
  POSES="${SKYMIND_POSES:-$(cd "$UTM" && PYTHONPATH="$UTM/vendor:$UTM" python3 -m skymind_utm.demo poses)}"
  IFS=';' read -ra P <<< "$POSES"
  info "spawning ${#P[@]} drones (Gazebo x=East,y=North from the UTM origin): $POSES"
  local hl="HEADLESS=1 "; [ "$GUI" = 1 ] && hl=""
  tmux new-session -d -s "$SESSION" -n agent "MicroXRCEAgent udp4 -p 8888; read -p 'agent exited'"
  # SkyMind time in the simulation = this epoch + Gazebo sim time (skymind_utm/simclock.py); Gazebo starts at sim time 0
  mkdir -p "$UTM/data"; date +%s.%N > "$UTM/data/sim_epoch.txt"
  sleep 1
  for k in "${!P[@]}"; do
    local ns=""; [ "$k" -gt 0 ] && ns="PX4_UXRCE_DDS_NS=uav_$k "
    local sa=""; [ "$k" -gt 0 ] && sa="PX4_GZ_STANDALONE=1 "
    local cmd="cd $PX4_DIR && ${hl}${sa}${ns}PX4_GZ_WORLD=skymind_rak PX4_SYS_AUTOSTART=4001 PX4_SIM_MODEL=gz_x500 PX4_GZ_MODEL_POSE=${P[$k]},0.2,0,0,0 $PX4_BIN -i $k; read -p 'PX4 $k exited'"
    local tries=0 wid
    while true; do
      wid=$(tmux new-window -P -F '#{window_id}' -t "$SESSION" -n "px4-$k" "$cmd")
      if wait_text "$wid" "Startup script returned successfully" 150; then
        IFS=';' read -ra PP <<< "$PARAMS"
        for pr in "${PP[@]}"; do tmux send-keys -t "$wid" "param set $pr" Enter; done
        wait_text "$wid" "Ready for takeoff" 150 && break
      fi
      tries=$((tries+1)); [ $tries -ge 3 ] && die "PX4 instance $k not ready"
      echo "[WARN] PX4 instance $k not ready - restarting it (attempt $tries)"
      tmux send-keys -t "$wid" C-c; sleep 2; tmux kill-window -t "$wid" 2>/dev/null || true
      [ "$k" -gt 0 ] && gz service -s /world/skymind_rak/remove --reqtype gz.msgs.Entity --reptype gz.msgs.Boolean \
          --timeout 2000 --req "name: \"x500_$k\" type: MODEL" >/dev/null 2>&1 || true   # remove a half-spawned model
      sleep 3
    done
    info "PX4 instance $k ready at ${P[$k]} (MAV_SYS_ID $((k+1)), ROS namespace $([ $k = 0 ] && echo /fmu || echo /uav_$k/fmu))"
  done
  if [ "$QGC" = 1 ] && [ -x "$QGC_BIN" ]; then
    tmux new-window -t "$SESSION" -n qgc "GALLIUM_DRIVER=d3d12 QT_QPA_PLATFORM=xcb $QGC_BIN; read -p 'QGC exited'"
    info "QGroundControl started"
  fi
  info "simulation up; nothing armed"
}

cmd="${1:-}"; shift || true
while [ $# -gt 0 ]; do case "$1" in --gui) GUI=1 ;; --qgc) QGC=1 ;; *) die "unknown option $1" ;; esac; shift; done
case "$cmd" in start) start ;; stop) stop ;; status) status ;; *) sed -n '2,13p' "$0"; exit 1 ;; esac
