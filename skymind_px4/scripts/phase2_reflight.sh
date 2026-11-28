#!/usr/bin/env bash
# Phase 2 re-flight at TRUE speeds (constant-speed direct receipts). Each flight: demo_flight.sh (restart, checks, video).
R=$HOME/skymind_recovery/integration/receipts/direct
L=$HOME/skymind_recovery/integration/reflight_logs; mkdir -p $L
cd $HOME/skymind_ws
fly() { timeout 598 scripts/demo_flight.sh "$1" "$2" > $L/$1.log 2>&1
        echo "$(date -u +%T) $1: $(grep -E 'GAZEBO TRUTH|controller exit|NOT OK|not relaying|not flying' $L/$1.log | tr '\n' ' ' | cut -c1-200)"; }
fly D15-xcollide-off "--coordination none --allow-collision --plan $R/v15/receipt_xcollide_direct.json"
fly D15-xcollide-tac "--coordination tactical --plan $R/v15/receipt_xcollide_direct.json"
fly D15-headon-off   "--coordination none --allow-collision --plan $R/v15/receipt_headon_direct.json"
fly D15-headon-tac   "--coordination tactical --plan $R/v15/receipt_headon_direct.json"
fly D15-shallow-off  "--coordination none --allow-collision --plan $R/v15/receipt_shallow_direct.json"
fly D15-shallow-tac  "--coordination tactical --plan $R/v15/receipt_shallow_direct.json"
fly D25-xcollide-off "--coordination none --allow-collision --plan $R/v25/receipt_xcollide_direct.json"
fly D25-xcollide-tac "--coordination tactical --plan $R/v25/receipt_xcollide_direct.json"
fly D15-emergency    "--coordination tactical --emergency 1 --plan $R/v15/receipt_xcollide_direct.json"
echo "BATCH DONE $(date -u +%T)"
