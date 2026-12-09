#!/usr/bin/env bash
# usage: demo_flight_n.sh LABEL SCENARIO "controller args"   N-drone (x4 / plus4) PX4 SITL flight with Gazebo + QGC video.
# Derived from demo_flight.sh (2-drone script left unchanged). Spawn poses come from the scenario table.
LABEL=$1; SCN=$2; CARGS=$3; SP=${SKYMIND_SP:-$HOME/skymind_recovery/integration}
read N EXTRA <<< "$(cd ~/skymind_ws && python3 -c "
src = open('skymind_controller.py').read(); a = src.index('SCENARIOS = {'); b = src.index('SCENARIO = ', a)
ns = {}; exec(src[a:b], {'dict': dict}, ns); s = ns['SCENARIOS']['$SCN']
print(len(s['routes_ne']), s.get('gz_extra_poses', ''))")"
export SKYMIND_N_UAVS=$N SKYMIND_EXTRA_POSES=$EXTRA
WINS="T2-px4-drone1 T3-px4-drone2"; for k in $(seq 3 $N); do WINS="$WINS T3-px4-drone$k"; done
echo "scenario $SCN: $N drones, extra spawn poses '$EXTRA'"
cd ~/skymind_ws && source /opt/ros/jazzy/setup.bash && source install/setup.bash
scripts/sitl_launch.sh stop >/dev/null 2>&1
timeout 1200 scripts/sitl_launch.sh start --scenario $SCN 2>&1 | grep -E "INFO.*started|ERROR|WARN"
ok=0; for i in $(seq 1 60); do for w in $WINS; do tmux clear-history -t skymind_exp:$w; tmux send-keys -t skymind_exp:$w "commander check" Enter; done; sleep 3
  good=0; for w in $WINS; do [ "$(tmux capture-pane -J -pt skymind_exp:$w -S -40 | grep -c 'Preflight check: OK')" -gt 0 ] && good=$((good+1)); done
  [ $good = $N ] && { ok=1; break; }; sleep 2; done
[ $ok = 1 ] || { echo "PX4 checks NOT OK on all $N drones - not flying"; exit 1; }; echo "PX4 preflight OK on all $N at $(date -u +%T)"
sleep 20   # let the barometers/EKF settle after start-up before the controller compares vertical references
env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py arrange 2>&1 | sed "s/^/[media] /"
[ -n "${SKYMIND_MARKERS:-}" ] && env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py markers "$SKYMIND_MARKERS" 2>&1 | sed "s/^/[media] /"   # DEMO only, visual-only
sleep 5; env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py zoomqgc 4 2>&1 | sed "s/^/[media] /"   # wheel events only, drones still on the ground
C=~/skymind_recovery/mission_logs/campaign; S=$C/${LABEL}_session_$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $S; echo $S > $SP/last_session; git rev-parse HEAD > $S/git_head.txt
(nohup python3 tools/independent_monitor.py $S/independent_monitor.json 240 > $S/independent_monitor.log 2>&1 &)
if [ -n "${SKYMIND_VIRTUAL:-}" ]; then     # mixed fleet: virtual drones in the same airspace (mixed_traffic.py)
  (source /opt/ros/jazzy/setup.bash && nohup python3 mixed_traffic.py --scenario $SKYMIND_VIRTUAL --out $S/virtual --seconds 900 > $S/virtual_traffic.log 2>&1 &)
  CARGS="$CARGS --virtual-traffic"; echo "mixed fleet: virtual traffic '$SKYMIND_VIRTUAL' started"
fi
(nohup python3 tools/gazebo_truth_monitor.py --seconds 600 --csv $S/gazebo_truth.csv --json $S/gazebo_truth.json > $S/gazebo_truth.log 2>&1 &)
sleep 2
tmux new-window -t skymind_exp -n T5-$LABEL "source /opt/ros/jazzy/setup.bash && source ~/skymind_ws/install/setup.bash && cd ~/skymind_ws && python3 skymind_controller.py --scenario $SCN $CARGS --authorize --log-dir $C --run-label $LABEL > $S/console.txt 2>&1; echo \"controller exit=\$?\" >> $S/console.txt"
until grep -q "Type FLY\|NOT started\|controller exit=" $S/console.txt 2>/dev/null; do sleep 0.5; done
grep -E "coordination=|origin offset|smallest initial|PRE-FLIGHT|Route analysis|ERROR" $S/console.txt
grep -q "Type FLY" $S/console.txt || { echo "controller is not waiting for FLY - not relaying (see $S/console.txt)"; exit 2; }
for attempt in 1 2 3; do v=$(timeout 20 python3 tools/telemetry_audit.py --seconds 3 | python3 -c "
import json,sys; a=json.load(sys.stdin); ok=True
for d,i in (('drone1',1),('drone2',2)):
    s=a[d]['status_values']; ok &= s['system_id']==[i] and s['arming_state']==[1] and s['failsafe']==[False] and s['pre_flight_checks_pass']==[True] and a[d]['land_values']['landed']==[True] and all(a[d]['validity_all_samples'].values())
print('PASS' if ok else 'FAIL')" 2>/dev/null); [ "$v" = PASS ] && break; sleep 2; done
echo "AT-PROMPT: $v"; [ "$v" = PASS ] || { tmux send-keys -t skymind_exp:T5-$LABEL "no" Enter; echo "not flying"; exit 1; }
(env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py record $S/media > $S/media_record.log 2>&1 &); sleep 2
(env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py qgcwatch 900 > $S/qgc_watch.log 2>&1 &)   # close QGC pop-ups during the flight
tmux send-keys -t skymind_exp:T5-$LABEL "FLY" Enter; date -u +%FT%TZ > $S/fly_relayed_utc.txt; echo "FLY relayed $(cat $S/fly_relayed_utc.txt)"
for i in $(seq 1 300); do grep -q "controller exit=" $S/console.txt && break; sleep 2; done
grep -q "controller exit=" $S/console.txt || echo "!!! controller still running after 600 s"
pkill -f "flight_media.py qgcwatch" 2>/dev/null; pkill -f "mixed_traffic.py --scenario" 2>/dev/null; sleep 3; pkill -INT -f "flight_media.py record $S/media"; for i in $(seq 1 30); do pgrep -f "flight_media.py record $S/media" >/dev/null || break; sleep 1; done
cat $S/media_record.log | sed "s/^/[media] /"
RUN=$(grep -o "Run log closed: .*" $S/console.txt | sed "s/Run log closed: //")
TS=$(python3 - "$RUN" "$S/media/record_start_epoch.txt" <<'PY'
import csv, json, sys, datetime as dt
run, rs = sys.argv[1], float(open(sys.argv[2]).read())
ev = list(csv.DictReader(open(run + "/events.csv")))
t0 = dt.datetime.fromisoformat(ev[0]["wall_utc"]).timestamp() - float(ev[0]["t_s"])
s = json.load(open(run + "/summary.json"))
marks = [float(e["t_s"]) for e in ev if e["kind"] in ("TAC_AVOID", "TAC_RESOLVED", "CRITICAL_SEP_IGNORED_DEMO", "CPA_HOLD")][:6]
if s.get("min_sep_airborne_at_s") is not None: marks.append(s["min_sep_airborne_at_s"])
rt = s.get("route_phase_s")
print(",".join(f"{max(0.0, t0 + m - rs):.1f}" for m in sorted(set(marks))))
PY
)
[ -n "$TS" ] && env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py stills $S/media/gazebo.mp4 $S/media/stills "$TS" | sed "s/^/[media] still /"
[ -n "$TS" ] && [ -f $S/media/qgc.mp4 ] && env -u PYTHONPATH /home/skyminduser/cdp1_group/.venv/bin/python /home/skyminduser/skymind_ws/tools/flight_media.py stills $S/media/qgc.mp4 $S/media/stills "$TS" | sed "s/^/[media] still /"
sed -n '/State: TAKEOFF -> ROUTE/,$p' $S/console.txt | grep -vE "STATUS\]|WAIT\]|request published|waiting for telemetry|CPA-SHADOW|Following waypoint 1/|Reached waypoint 1/" | head -45
for i in $(seq 1 130); do [ -s $S/gazebo_truth.json ] && break; sleep 2; done
python3 tools/truth_min_separation.py $S/gazebo_truth.csv
mkdir -p $S/ulog; for i in $(seq 0 $((N-1))); do cp "$(ls -t ~/PX4-Autopilot/build/px4_sitl_default/rootfs/$i/fs/log/*/*.ulg | head -1)" $S/ulog/drone$((i+1)).ulg; done
for k in $(seq 0 $((N-1))); do m=x500_$k; echo "gazebo final pose $m $(timeout 15 gz model -m $m -p 2>/dev/null | grep -v Warning | grep -A2 'Pose' | tail -2 | tr '\n' ' ')"; done
