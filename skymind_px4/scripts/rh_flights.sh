#!/usr/bin/env bash
# More 4-drone PX4 flights with the right-hand rule (commit b5370c1+). No retry on a flight that flew: every flight counts.
cd $HOME/skymind_ws
until grep -q "RERECORD DONE" $HOME/skymind_recovery/integration/rerecord.log 2>/dev/null; do sleep 10; done
L=$HOME/skymind_recovery/integration/rh_logs; mkdir -p $L
one() {  # LABEL SCN CAM
  for a in 1 2 3; do
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 5
    SKYMIND_CAM="$3" timeout 900 scripts/demo_flight_n.sh $1-a$a $2 "--coordination tactical" > $L/$1-a$a.log 2>&1
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_$1-a${a}_* 2>/dev/null | head -1)
    flew=$(python3 -c "import json;s=json.load(open('$run/summary.json'));print(int(s.get('min_sep_airborne_m') is not None))" 2>/dev/null || echo 0)
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) $1 a$a flew=$flew completed=$ok | $(grep -h 'GAZEBO TRUTH' $L/$1-a$a.log)"
    [ "$flew" = 1 ] && break
  done
}
one RH-x4-r1 x4 "5.0,6.95,14.0,5.0,7.0,0.0"
one RH-x4-r2 x4 "5.0,6.95,14.0,5.0,7.0,0.0"
one RH-plus4-r1 plus4 "0.0,6.95,15.5,0.0,7.0,0.0"
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "RH DONE"
