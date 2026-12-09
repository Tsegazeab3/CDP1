#!/usr/bin/env bash
# 4-drone PX4 SITL flights (Gazebo + QGC video each). Retries a run (fresh simulator) up to 3x when it never got airborne.
L=$HOME/skymind_recovery/integration/n_drone_logs; mkdir -p $L
cd $HOME/skymind_ws
fly() {   # LABEL SCENARIO "args" CAM
  for a in 1 2 3; do
    scripts/sitl_launch.sh stop > /dev/null 2>&1; sleep 5
    SKYMIND_CAM="$4" timeout 900 scripts/demo_flight_n.sh $1-a$a $2 "$3" > $L/$1-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_$1-a${a}_* 2>/dev/null | head -1)
    flew=$(python3 -c "import json;s=json.load(open('$run/summary.json'));print(int(s.get('min_sep_airborne_m') is not None))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) $1 attempt $a: flew=$flew | $(grep -h 'GAZEBO TRUTH' $L/$1-a$a.log) | $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-110)"
    [ "$flew" = 1 ] && break
  done
}
CAM_X4="5.0,6.95,14.0,5.0,7.0,0.0"; CAM_PLUS="0.0,6.95,15.5,0.0,7.0,0.0"
fly N4-x4-tac x4 "--coordination tactical" $CAM_X4
fly N4-plus4-tac plus4 "--coordination tactical" $CAM_PLUS
fly N4-x4-off x4 "--coordination none --allow-collision" $CAM_X4
scripts/sitl_launch.sh stop > /dev/null 2>&1
echo "N4 DONE"
