#!/usr/bin/env bash
# Repeat runs after the demos: 2-drone xcollide tactical x3, 4-drone x4 tactical x2 (fresh simulator each; retries).
cd $HOME/skymind_ws
until grep -q "AFTER DONE" $HOME/skymind_recovery/integration/after_n4.log 2>/dev/null; do sleep 10; done
L=$HOME/skymind_recovery/integration/repeat_logs; mkdir -p $L
export SKYMIND_CAM="5.0,6.95,13.0,5.0,7.0,0.0"
for r in 1 2 3; do
  for a in 1 2; do
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 5
    timeout 600 scripts/demo_flight.sh REP-xcollide-tac-r$r-a$a "--coordination tactical" > $L/xc-r$r-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_REP-xcollide-tac-r$r-a${a}_* 2>/dev/null | head -1)
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) xcollide-tac r$r a$a completed=$ok | $(grep -h 'GAZEBO TRUTH' $L/xc-r$r-a$a.log)"
    [ "$ok" = 1 ] && break
  done
done
for r in 2 3; do
  for a in 1 2; do
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 5
    SKYMIND_CAM="5.0,6.95,14.0,5.0,7.0,0.0" timeout 900 scripts/demo_flight_n.sh REP-x4-tac-r$r-a$a x4 "--coordination tactical" > $L/x4-r$r-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_REP-x4-tac-r$r-a${a}_* 2>/dev/null | head -1)
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) x4-tac r$r a$a completed=$ok | $(grep -h 'GAZEBO TRUTH' $L/x4-r$r-a$a.log)"
    [ "$ok" = 1 ] && break
  done
done
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "REPEATS DONE"
