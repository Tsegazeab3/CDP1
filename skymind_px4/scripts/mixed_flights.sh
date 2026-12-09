#!/usr/bin/env bash
# Mixed fleet on PX4: 4 PX4 drones (x4) + 4 virtual x500 drones (x4mix), all 8 reach the centre together;
# then (if 6-drone PX4 works) 6 PX4 (x6) + 6 virtual (x6mix). Tactical layer covers all; Gazebo + QGC video.
cd $HOME/skymind_ws
until grep -q "CHAIN DONE" $HOME/skymind_recovery/integration/chain_gps_wind.log 2>/dev/null; do sleep 10; done
L=$HOME/skymind_recovery/integration/mixed_logs; mkdir -p $L
one() {  # LABEL SCN VIRT CAM
  for a in 1 2 3; do
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 8
    SKYMIND_VIRTUAL=$3 SKYMIND_CAM="$4" timeout 1800 scripts/demo_flight_n.sh $1-a$a $2 "--coordination tactical" > $L/$1-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_$1-a${a}_* 2>/dev/null | grep -v session | head -1)
    S=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/$1-a${a}_session_* 2>/dev/null | head -1)
    armed=$(grep -c ",ARMED," $run/events.csv 2>/dev/null || echo 0)
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) $1 a$a armed=$armed completed=$ok | $(python3 tools/mixed_separation.py $S 2>&1 | tr '\n' ' ') | $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-120)"
    [ "$armed" -gt 0 ] && break
  done
}
one MIX-x4-4v x4 x4mix "5.0,6.95,16.0,5.0,7.0,0.0"
if grep -q "completed=1" $HOME/skymind_recovery/integration/six_batch3.log; then
  one MIX-x6-6v x6 x6mix "0.0,7.95,20.0,0.0,8.0,0.0"
fi
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "MIXED DONE"
