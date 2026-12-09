#!/usr/bin/env bash
# Phase 8 demo footage v2: visual-only route/pad/crossing markers + closer fixed camera. New session folders (DEMO2-*).
R=$HOME/skymind_recovery/integration/receipts/direct
L=$HOME/skymind_recovery/integration/demo_logs; mkdir -p $L
cd $HOME/skymind_ws
export SKYMIND_CAM="5.0,6.95,13.0,5.0,7.0,0.0"   # near top-down over the crossing: constant drone size, north up
fly() { SKYMIND_MARKERS="$3" timeout 598 scripts/demo_flight.sh "$1" "$2" > $L/$1.log 2>&1
        echo "$(date -u +%T) $1: $(grep -E 'GAZEBO TRUTH|controller exit|NOT OK|not relaying|not flying|markers' $L/$1.log | tr '\n' ' ' | cut -c1-240)"; }
X=$R/v15/receipt_xcollide_direct.json
fly DEMO2-xcollide-off "--coordination none --allow-collision --plan $X" $X
fly DEMO2-xcollide-tac "--coordination tactical --plan $X" $X
fly DEMO2-emergency    "--coordination tactical --emergency 1 --plan $X" $X
echo "DEMO2 BATCH DONE $(date -u +%T)"
