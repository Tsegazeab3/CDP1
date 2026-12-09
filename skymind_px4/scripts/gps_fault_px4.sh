#!/usr/bin/env bash
# PX4 GNSS faults on a real PX4 SITL drone (PX4's own failure injection, SYS_FAILURE_EN=1): drone 1 GPS 'stuck'
# (position frozen = replay/meaconing-like) or 'off' (jamming-like), injected 2 s after the routes start, on the 2-drone
# collision course with the SkyMind tactical layer ON. Gazebo truth vs PX4 estimate; SkyMind and PX4 reactions logged.
cd $HOME/skymind_ws
L=$HOME/skymind_recovery/integration/gps_logs; mkdir -p $L
for mode in stuck off; do
  for a in 1 2 3; do
    LAB=GPS-$mode-a$a
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 5
    (SKYMIND_CAM="5.0,6.95,13.0,5.0,7.0,0.0" timeout 900 scripts/demo_flight.sh $LAB "--coordination tactical" > $L/$LAB.log 2>&1 &)
    S=""; for i in $(seq 1 300); do S=$(ls -d $HOME/skymind_recovery/mission_logs/campaign/${LAB}_session_* 2>/dev/null | head -1); [ -n "$S" ] && break; sleep 2; done
    tmux send-keys -t skymind_exp:T2-px4-drone1 "param set SYS_FAILURE_EN 1" Enter
    inj=0
    for i in $(seq 1 600); do
      if grep -q "starting independent routes" $S/console.txt 2>/dev/null; then
        sleep 2; tmux send-keys -t skymind_exp:T2-px4-drone1 "failure gps $mode" Enter; inj=1
        date -u +%FT%T.%3NZ > $S/gps_fault_injected_utc.txt; echo "$(date -u +%T) $LAB: GPS $mode injected on drone 1"; break
      fi
      grep -q "controller exit=\|not flying\|NOT OK" $S/console.txt $L/$LAB.log 2>/dev/null && break
      sleep 0.5
    done
    for i in $(seq 1 300); do grep -q "GAZEBO TRUTH" $L/$LAB.log && break; sleep 2; done
    tmux capture-pane -J -pt skymind_exp:T2-px4-drone1 -S -400 | grep -iE "gps|ekf|failsafe|position|navigation|land|disarm" | grep -v Utils | tail -15 > $S/px4_drone1_console.txt
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_${LAB}_* 2>/dev/null | grep -v session | head -1)
    echo "$(date -u +%T) $LAB injected=$inj | $(grep -h 'GAZEBO TRUTH' $L/$LAB.log) | $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-140)"
    [ $inj = 1 ] && break
  done
done
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "GPS DONE"
