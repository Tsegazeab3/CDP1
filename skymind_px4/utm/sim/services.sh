#!/bin/bash
# Start / stop the UTM server and the fleet service in the tmux session of the simulation (window "server", "fleet").
#   sim/services.sh start [--traffic 0|1] [fleet options...]   sim/services.sh stop   sim/services.sh restart-fleet [opts]
set -u
UTM="$(cd "$(dirname "$0")/.." && pwd)"
S=skymind_utm
LOGDIR="${SKYMIND_LOGDIR:-$UTM/data/runs/$(date +%Y%m%d_%H%M%S)}"
win_kill() { tmux list-windows -t $S -F '#{window_id} #{window_name}' 2>/dev/null | awk -v n="$1" '$2==n{print $1}' |
             while read -r w; do tmux send-keys -t "$w" C-c; sleep 1.5; tmux kill-window -t "$w"; done; }
start_server() { local traffic=$1
  win_kill server
  tmux new-window -d -t $S -n server "cd '$UTM' && SKYMIND_CLOCK=${SKYMIND_CLOCK:-wall} SKYMIND_TRAFFIC=$traffic ./skymind 2>&1 | tee '$LOGDIR/server.log'"
  for _ in $(seq 60); do curl -s -o /dev/null 127.0.0.1:8800/ && return 0; sleep 0.5; done; echo "[ERROR] server did not start"; return 1; }
start_fleet() {
  win_kill fleet
  tmux new-window -d -t $S -n fleet "source /opt/ros/jazzy/setup.bash; source ${SKYMIND_ROS_WS:-\$HOME/skymind_ws}/install/setup.bash; cd '$UTM' && SKYMIND_CLOCK=${SKYMIND_CLOCK:-wall} python3 -m skymind_fleet.fleet --log-dir '$LOGDIR' $* 2>&1 | tee '$LOGDIR/fleet.log'"
  for _ in $(seq 60); do grep -q "fleet service up" "$LOGDIR/fleet.log" 2>/dev/null && return 0; sleep 0.5; done; echo "[ERROR] fleet did not start"; return 1; }
# SkyMind runs on the simulation clock while the PX4/Gazebo simulation is up (PX4 SITL is lockstepped to Gazebo)
if [ -z "${SKYMIND_CLOCK:-}" ] && tmux has-session -t $S 2>/dev/null && [ -f "$UTM/data/sim_epoch.txt" ]; then
  export SKYMIND_CLOCK=sim
fi
case "${1:-}" in
  start) shift; traffic=1; if [ "${1:-}" = --traffic ]; then traffic=$2; shift 2; fi
         mkdir -p "$LOGDIR"; start_server "$traffic" && start_fleet "$@" && echo "[INFO] server + fleet up (clock: ${SKYMIND_CLOCK:-wall}); logs in $LOGDIR" ;;
  restart-fleet) shift; mkdir -p "$LOGDIR"; start_fleet "$@" && echo "[INFO] fleet up; logs in $LOGDIR" ;;
  stop)  win_kill fleet; win_kill server; echo "[INFO] server + fleet stopped" ;;
  *) echo "usage: $0 start [--traffic 0|1] [fleet options] | restart-fleet [opts] | stop"; exit 2 ;;
esac
