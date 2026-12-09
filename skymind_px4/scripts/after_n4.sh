#!/usr/bin/env bash
# Runs after the 4-drone batch: (1) website order -> PX4 flight demo, (2) live chaos demo; converts videos to mp4.
cd $HOME/skymind_ws
until grep -q "N4 DONE" $HOME/skymind_recovery/integration/n_drone_batch.log 2>/dev/null; do sleep 10; done
FF=$(cat $HOME/skymind_recovery/order_platform/ffmpeg_path.txt)
WEB="env PYTHONPATH=$HOME/venvs/webpkgs python3"
srv() {  # start a fresh order server (args)
  for p in $(pgrep -f "skymind_orde[r].py"); do kill $p; done; sleep 2
  (env -u PYTHONPATH setsid $HOME/cdp1_group/.venv/bin/python order/skymind_order.py --port 8095 "$@" > $HOME/skymind_recovery/order_platform/server_$(date +%H%M%S).log 2>&1 &)
  for i in $(seq 1 30); do curl -s -m 2 localhost:8095/api/state >/dev/null && break; sleep 1; done
}
conv() { for v in "$1"/*.webm; do [ -f "$v" ] && $FF -loglevel error -y -i "$v" -c:v libx264 -pix_fmt yuv420p -crf 23 -movflags +faststart "${v%.webm}.mp4"; done; rm -rf "$1"/v "$1"/v_c "$1"/v_d; }
echo "$(date -u +%T) PX4 order demo start"
srv --city-drones 8
D=$HOME/skymind_recovery/order_platform/media/px4_order_demo; rm -rf $D
timeout 1500 $WEB order/record_px4_order_demo.py http://127.0.0.1:8095 $D; conv $D
echo "$(date -u +%T) PX4 order demo done"
scripts/sitl_launch.sh stop > /dev/null 2>&1
echo "$(date -u +%T) chaos demo start"
srv --city-drones 16
D=$HOME/skymind_recovery/order_platform/media/chaos_demo; rm -rf $D
timeout 600 $WEB order/record_chaos_demo.py http://127.0.0.1:8095 $D; conv $D
echo "$(date -u +%T) chaos demo done"
for p in $(pgrep -f "skymind_orde[r].py"); do kill $p; done
echo "AFTER DONE"
