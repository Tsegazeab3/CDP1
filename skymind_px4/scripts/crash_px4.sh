#!/usr/bin/env bash
# PX4 chaos: SkyMind controller killed (SIGKILL) 2 s after the tactical avoidance starts, drones mid-manoeuvre.
# PX4's own offboard-loss failsafe (COM_OF_LOSS_T 1 s -> COM_OBL_RC_ACT 0 = Position mode) takes over. After 30 s both
# drones are landed from the PX4 consoles. Gazebo truth measures the separation; Gazebo + QGC recorded.
cd $HOME/skymind_ws
until grep -q "RERECORD DONE" $HOME/skymind_recovery/integration/rerecord2.log 2>/dev/null; do sleep 10; done
L=$HOME/skymind_recovery/integration/crash_logs; mkdir -p $L
for a in 1 2 3; do
  LAB=CRASH-ctrl-kill-a$a
  scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 5
  (SKYMIND_CAM="5.0,6.95,13.0,5.0,7.0,0.0" timeout 900 scripts/demo_flight.sh $LAB "--coordination tactical" > $L/$LAB.log 2>&1 &)
  S=""; for i in $(seq 1 300); do S=$(ls -d $HOME/skymind_recovery/mission_logs/campaign/${LAB}_session_* 2>/dev/null | head -1); [ -n "$S" ] && break; sleep 2; done
  killed=0
  for i in $(seq 1 600); do
    if grep -q "TACTICAL CONFLICT PREDICTED" $S/console.txt 2>/dev/null; then
      sleep 2
      pid=$(pgrep -f "^python3 skymind_controller.py .*--run-label $LAB" | head -1)
      [ -n "$pid" ] && kill -KILL $pid && killed=1 && date -u +%FT%T.%3NZ > $S/controller_killed_utc.txt
      echo "$(date -u +%T) $LAB: controller pid $pid KILLED mid-avoidance"; break
    fi
    grep -q "controller exit=\|not flying\|NOT OK" $S/console.txt $L/$LAB.log 2>/dev/null && break
    sleep 0.5
  done
  if [ $killed = 1 ]; then
    sleep 30
    for w in T2-px4-drone1 T3-px4-drone2; do tmux send-keys -t skymind_exp:$w "commander land" Enter; done
    echo "$(date -u +%T) $LAB: land commanded from the PX4 consoles"
    sleep 25
    for w in T2-px4-drone1 T3-px4-drone2; do tmux capture-pane -J -pt skymind_exp:$w -S -200 | grep -iE "failsafe|offboard|position|hold|land|disarm" | tail -6 > $S/px4_console_$w.txt; done
    for i in $(seq 1 150); do grep -q "GAZEBO TRUTH" $L/$LAB.log && break; sleep 2; done
    echo "$(date -u +%T) $LAB: $(grep -h 'GAZEBO TRUTH' $L/$LAB.log)"
    break
  fi
  echo "$(date -u +%T) $LAB: did not reach the avoidance (no kill) - retry"
done
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "CRASH DONE"
