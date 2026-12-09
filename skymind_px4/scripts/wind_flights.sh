#!/usr/bin/env bash
# Wind on PX4 (Gazebo WindEffects): x500 base_link gets <enable_wind> for these runs only (model restored afterwards).
# 4-drone x4 crossing with the tactical layer at 0, 3 and 6 m/s wind from the West (blowing East). Gazebo truth.
cd $HOME/skymind_ws
M=$HOME/PX4-Autopilot/Tools/simulation/gz/models/x500_base/model.sdf
ORIG=$HOME/skymind_recovery/backups/x500_base_model.sdf.orig
[ -f $ORIG ] || cp $M $ORIG
python3 - $M <<'PY'
import sys
p = sys.argv[1]; s = open(p).read()
if "<enable_wind>true</enable_wind>" not in s:
    a = '<link name="base_link">'
    assert s.count(a) == 1
    s = s.replace(a, a + "\n      <enable_wind>true</enable_wind>")
    open(p, "w").write(s)
print("x500 base_link enable_wind ON")
PY
L=$HOME/skymind_recovery/integration/wind_logs; mkdir -p $L
for W in ${WINDS:-0 3 6}; do
  for a in 1 2 3; do
    LAB=WIND$W-x4-tac-c$a
    scripts/sitl_launch.sh stop >/dev/null 2>&1; sleep 6
    (SKYMIND_CAM="5.0,6.95,14.0,5.0,7.0,0.0" timeout 1500 scripts/demo_flight_n.sh $LAB x4 "--coordination tactical" > $L/$LAB.log 2>&1 &)
    # wind only once airborne: on the ground the low simulated friction lets 6 m/s slide a drone 13 m (frame check refused)
    for i in $(seq 1 900); do
      S=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/${LAB}_session_* 2>/dev/null | head -1)
      [ -n "$S" ] && grep -q "starting independent routes" $S/console.txt 2>/dev/null && break
      grep -q "NOT OK\|not relaying\|not flying" $L/$LAB.log 2>/dev/null && break; sleep 1; done
    gz topic -t /world/default/wind -m gz.msgs.Wind -p "linear_velocity: {x: $W, y: 0, z: 0}, enable_wind: true" 2>&1 | head -2
    echo "$(date -u +%T) $LAB: wind ON at route start (drones airborne)"
    echo "$(date -u +%T) $LAB: wind set to $W m/s (Gazebo +x = East)"
    for i in $(seq 1 900); do pgrep -f "demo_flight_n.sh $LAB" >/dev/null || break; sleep 2; done
    run=$(ls -dt $HOME/skymind_recovery/mission_logs/campaign/*_${LAB}_* 2>/dev/null | grep -v session | head -1)
    armed=$(grep -c ",ARMED," $run/events.csv 2>/dev/null); armed=${armed:-0}
    ok=$(python3 -c "import json;print(int(json.load(open('$run/summary.json'))['mission_completed']))" 2>/dev/null || echo 0)
    echo "$(date -u +%T) $LAB armed=$armed completed=$ok | $(grep -h 'GAZEBO TRUTH' $L/$LAB.log) | $(grep -ho 'ABORT,,[^"]*' $run/events.csv 2>/dev/null | head -1 | cut -c1-120)"
    [ "$armed" -gt 0 ] && break
  done
done
scripts/sitl_launch.sh stop >/dev/null 2>&1
cp $ORIG $M && echo "x500 model restored"
echo "WIND DONE"
