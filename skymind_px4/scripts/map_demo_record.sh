#!/usr/bin/env bash
# Record the real-map (Ras Al Khaimah) city demo: customer orders Hospital -> RAK Police General Office (medical) while a
# random order stream fills the district; dispatcher + customer pages recorded (Playwright). Simulation at 3x speed.
cd $HOME/skymind_ws
FF=$(cat $HOME/skymind_recovery/order_platform/ffmpeg_path.txt)
for p in $(pgrep -f "skymind_orde[r].py --port 8097"); do kill $p; done; sleep 1
(env -u PYTHONPATH setsid nice -n 5 $HOME/cdp1_group/.venv/bin/python order/skymind_order.py --port 8097 --map rak --city-drones 16 --speedup 3 > $HOME/skymind_recovery/rak_map/server_demo.log 2>&1 &)
for i in $(seq 1 30); do curl -s -m 2 localhost:8097/api/state >/dev/null && break; sleep 1; done
D=$HOME/skymind_recovery/rak_map/media; rm -rf $D
DELIVERED_SHOT_S=120 timeout 600 env PYTHONPATH=$HOME/venvs/webpkgs nice -n 5 python3 order/record_city_demo.py http://127.0.0.1:8097 $D 200 "Hospital" "RAK Police General Office"
for v in $D/*.webm; do $FF -loglevel error -y -i "$v" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "${v%.webm}.mp4"; done; rm -rf $D/v_customer $D/v_dispatch
for p in $(pgrep -f "skymind_orde[r].py --port 8097"); do kill $p; done
echo "MAP DEMO DONE"
