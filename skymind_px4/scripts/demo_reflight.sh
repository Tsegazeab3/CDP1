#!/usr/bin/env bash
# Phase 8 demo footage: same receipts as the log-book flights, fixed wide camera (no follow). New session folders (DEMO-*).
R=$HOME/skymind_recovery/integration/receipts/direct
L=$HOME/skymind_recovery/integration/demo_logs; mkdir -p $L
cd $HOME/skymind_ws
fly() { timeout 598 scripts/demo_flight.sh "$1" "$2" > $L/$1.log 2>&1
        echo "$(date -u +%T) $1: $(grep -E 'GAZEBO TRUTH|controller exit|NOT OK|not relaying|not flying' $L/$1.log | tr '\n' ' ' | cut -c1-200)"; }
fly DEMO-xcollide-off "--coordination none --allow-collision --plan $R/v15/receipt_xcollide_direct.json"
fly DEMO-xcollide-tac "--coordination tactical --plan $R/v15/receipt_xcollide_direct.json"
fly DEMO-emergency    "--coordination tactical --emergency 1 --plan $R/v15/receipt_xcollide_direct.json"
fly DEMO-headon-tac   "--coordination tactical --plan $R/v15/receipt_headon_direct.json"
echo "DEMO BATCH DONE $(date -u +%T)"
