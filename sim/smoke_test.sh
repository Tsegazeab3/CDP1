#!/usr/bin/env bash
# ==============================================================================
# Smoke test for the simulator: for each scenario, start it headless, check that every drone is up and the
# controller's pre-flight checks pass (nothing arms), stop it, and print PASS/FAIL with the time it took.
#
#   sim/smoke_test.sh                   # xcross (2 drones), ring10 (10), hct10 (10, real RAK map)
#   sim/smoke_test.sh x4 ring10         # chosen scenarios
#
# Run it after changing the simulator, the launch file or run_sim.sh. Refuses to run while a simulator is up.
# Logs: ~/skymind_logs/smoke/<scenario>/
# ==============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN="$HERE/../run_sim.sh"
SCENARIOS=("$@"); [ ${#SCENARIOS[@]} -eq 0 ] && SCENARIOS=(xcross ring10 hct10)

if pgrep -f "^MicroXRCEAgent" >/dev/null || pgrep -f "^gz sim" >/dev/null || pgrep -f "px4_sitl_default/bin/px4 -i" >/dev/null; then
    echo "[ERROR] A simulator is running - stop it first (./run_sim.sh --stop). The smoke test will not touch it."
    exit 1
fi

fail=0
for sc in "${SCENARIOS[@]}"; do
    dir="$HOME/skymind_logs/smoke/$sc"; mkdir -p "$dir"
    t0=$(date +%s)
    LOG_DIR="$dir" timeout 600 "$RUN" --scenario "$sc" --headless --check -- --coordination tactical > "$dir/run.log" 2>&1
    dt=$(( $(date +%s) - t0 ))
    if grep -q "PRE-FLIGHT CHECKS PASSED" "$dir/run.log"; then
        echo "PASS  $sc  (${dt} s)"
    else
        fail=1
        echo "FAIL  $sc  (${dt} s) - see $dir/run.log and $dir/sim.log"
        grep -E "ERROR|WARN|\[skymind\] drone" "$dir/run.log" | tail -5 | sed 's/^/      /'
    fi
    # leftovers would break the next scenario
    if pgrep -f "^gz sim" >/dev/null || pgrep -f "px4_sitl_default/bin/px4 -i" >/dev/null; then
        echo "      [WARN] processes left after $sc - stopping them"; "$RUN" --stop >/dev/null
    fi
done
exit $fail
