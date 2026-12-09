#!/usr/bin/env bash
WINDS="6" $HOME/skymind_ws/scripts/wind_flights.sh > $HOME/skymind_recovery/integration/wind2.log 2>&1
echo "CHAIN DONE" >> $HOME/skymind_recovery/integration/chain_gps_wind.log
echo "REST DONE"
