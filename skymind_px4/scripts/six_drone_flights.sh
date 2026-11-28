#!/usr/bin/env bash
cd $HOME/skymind_ws
L=$HOME/skymind_recovery/integration/six_logs; mkdir -p $L
CAM="0.0,7.95,18.0,0.0,8.0,0.0"
one() {  # LABEL "args"
  for a in 1 2 3; do
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 8
    SKYMIND_CAM="$CAM" timeout 1500 scripts/demo_flight_n.sh $1-a$a x6 "$2" > $L/$1-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_$1-a${a}_* 2>/dev/null | grep -v session | head -1)
    armed=$(grep -c ",ARMED," $run/events.csv 2>/dev/null || echo 0)
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) $1 a$a armed_events=$armed completed=$ok | $(grep -h 'GAZEBO TRUTH' $L/$1-a$a.log) | $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-120)"
    [ "$armed" -gt 0 ] && break
  done
}
one N6b-x6-tac-r1 "--coordination tactical"
one N6b-x6-tac-r2 "--coordination tactical"
one N6b-x6-off "--coordination none --allow-collision"
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "SIX DONE"
