#!/usr/bin/env bash
# A/B stop test on PX4: velocity feed-forward declared (on) vs not (off). Retries a run up to 3x when it never flew
# (no lift-off / pre-arm drift refusal) - a fresh simulator start each attempt. Gazebo + QGC video per run.
R=$HOME/skymind_recovery/integration/receipts/stop_test/receipt_stop_test.json
L=$HOME/skymind_recovery/integration/ab_logs; mkdir -p $L
cd $HOME/skymind_ws
export SKYMIND_CAM="5.0,5.95,14.0,5.0,6.0,0.0"
for v in ${AB_CASES:-off on}; do
  extra=""; [ $v = on ] && extra="--vel-ff"
  for a in 1 2 3; do
    scripts/sitl_launch.sh stop > /dev/null 2>&1; sleep 5
    SKYMIND_MARKERS=$R timeout 598 scripts/demo_flight.sh STOPAB2-ff$v-a$a "--coordination none --plan $R $extra" > $L/STOPAB2-ff$v-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_STOPAB2-ff$v-a${a}_* 2>/dev/null | head -1)
    ok=$(python3 -c "import json,sys;s=json.load(open('$run/summary.json'));print(int(bool(s.get('mission_completed'))))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) STOPAB2-ff$v attempt $a: mission_completed=$ok $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-120)"
    [ "$ok" = 1 ] && break
  done
done
scripts/sitl_launch.sh stop > /dev/null 2>&1
echo "AB DONE"
