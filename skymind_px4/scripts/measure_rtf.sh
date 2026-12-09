#!/usr/bin/env bash
# Start the stack (GPU on/off), let it settle, measure real-time factor and CPU load. Usage: measure_rtf.sh 0|1 OUTJSON
cd $HOME/skymind_ws
scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 3
SKYMIND_GPU=$1 timeout 420 scripts/sitl_launch.sh start --scenario xcollide 2>&1 | grep -E "GPU|started" | head -3
sleep 40
source /opt/ros/jazzy/setup.bash >/dev/null 2>&1
env -u PYTHONPATH timeout 60 python3 tools/sim_clock.py --seconds 20 --json $2 2>/dev/null | grep -E "real_time_factor|stalled"
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"; ps -eo pcpu,comm --sort=-pcpu | head -5 | tr '\n' ';'; echo
