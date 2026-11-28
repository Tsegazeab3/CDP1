#!/usr/bin/env bash
until grep -q "SIX DONE" $HOME/skymind_recovery/integration/six_batch3.log 2>/dev/null; do sleep 10; done
$HOME/skymind_ws/scripts/gps_fault_px4.sh > $HOME/skymind_recovery/integration/gps_px4.log 2>&1
$HOME/skymind_ws/scripts/wind_flights.sh > $HOME/skymind_recovery/integration/wind.log 2>&1
echo "CHAIN DONE"
