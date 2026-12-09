#!/usr/bin/env bash
cd $HOME/skymind_ws
until grep -q "CRASH DONE" $HOME/skymind_recovery/integration/crash_px4.log 2>/dev/null; do sleep 10; done
FF=$(cat $HOME/skymind_recovery/order_platform/ffmpeg_path.txt)
for p in $(pgrep -f "skymind_orde[r].py"); do kill $p; done; sleep 2
(env -u PYTHONPATH setsid $HOME/cdp1_group/.venv/bin/python order/skymind_order.py --port 8095 --city-drones 8 > $HOME/skymind_recovery/order_platform/server_rerecord.log 2>&1 &)
for i in $(seq 1 30); do curl -s -m 2 localhost:8095/api/state >/dev/null && break; sleep 1; done
D=$HOME/skymind_recovery/order_platform/media/px4_order_demo_v3; rm -rf $D
timeout 1500 env PYTHONPATH=$HOME/venvs/webpkgs python3 order/record_px4_order_demo.py http://127.0.0.1:8095 $D
for v in $D/*.webm; do $FF -loglevel error -y -i "$v" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "${v%.webm}.mp4"; done; rm -rf $D/v_c $D/v_d
for p in $(pgrep -f "skymind_orde[r].py"); do kill $p; done
scripts/sitl_launch.sh stop >/dev/null 2>&1
echo "RERECORD DONE"
