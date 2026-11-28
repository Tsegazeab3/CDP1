"""
LEVEL 3 - complete missions of the PRODUCTION controller in the kinematic SIL with fault injection.
The simulated PX4 models the real pre-takeoff auto-disarm (COM_SPOOLUP_TIME + COM_DISARM_PRFLT = 11 s from arming,
any mode, unless takeoff detected) and only accepts what PX4 accepts. NOT flight validation.
"""
import json
import os

import pytest

import kinematic_sil as ks


def run(*args, log_dir=None):
    argv = ["--quiet", "--coordination", "cpa", "--seed", "3", *args]
    if log_dir:
        argv += ["--log-dir", str(log_dir)]
    s, ev, rows, node, ls = ks.run(argv)
    return s, rows, ls


def first(log, what):
    return next((t for t, w in log if w.startswith(what)), None)


@pytest.mark.parametrize("prio", ["1", "2"])
def test_full_tactical_sequence_both_directions_with_px4_disarm_model(prio):
    s, rows, _ = run("--priority", prio)
    assert s["final_state"] == "DONE" and s["armed_at_end"] == [False, False] and max(s["alt_at_end"]) < 0.1
    for d in (1, 2):
        log = s["px4_log"][d]
        assert first(log, "OFFBOARD armed=False") < first(log, "ARMED")        # Offboard selected while disarmed
        assert "DISARMED (preflight inaction)" not in [w for _, w in log]      # never hit PX4's 11 s timer
    low = 2 if prio == "1" else 1
    assert any(r[f"hold{low}"] for r in rows) and not any(r[f"hold{3 - low}"] for r in rows)
    assert s["true_min_airborne_sep_m"] > 4.0


@pytest.mark.parametrize("hold", ["10", "30"])
def test_arm_only_never_leaves_ground_and_ends_disarmed(hold):
    s, rows, _ = run("--arm-only", "--hold-s", hold)
    assert s["final_state"] == "DONE" and s["armed_at_end"] == [False, False]
    assert max(s["max_alt"]) < 0.1 and not set(s["states_seen"]) & {"TAKEOFF", "ROUTE", "LANDING"}
    reasons = {w for d in (1, 2) for _, w in s["px4_log"][d] if w.startswith("DISARMED")}
    # hold 10: controller disarms first; hold 30: PX4's own pre-takeoff auto-disarm fires first - both handled
    assert reasons == ({"DISARMED (command)"} if hold == "10" else {"DISARMED (preflight inaction)"})


def test_one_drone_refusing_to_arm_disarms_the_other_before_px4_would():
    s, rows, _ = run("--deny-arm", "2:2")
    assert s["final_state"] == "FAILED" and s["ever_armed"] == [True, False] and max(s["max_alt"]) < 0.1
    log = s["px4_log"][1]
    assert first(log, "DISARMED (command)") - first(log, "ARMED") < 11.0 - 2.0


def test_single_arm_retry_within_sync_window_still_completes():
    s, rows, _ = run("--deny-arm", "2:1")
    assert s["final_state"] == "DONE"


def test_missing_acknowledgements_do_not_block_the_mission():
    s, rows, _ = run("--drop-acks")
    assert s["final_state"] == "DONE" and s["armed_at_end"] == [False, False]


def test_callback_exception_in_flight_lands_both(tmp_path):
    s, rows, ls = run("--callback-fault-at", "15", log_dir=tmp_path)
    assert s["final_state"] == "FAILED" and s["fault_count"] == 1
    assert s["armed_at_end"] == [False, False] and max(s["alt_at_end"]) < 0.1
    assert ls["controller_faults"] == 1 and ls["landed_confirmed"] == [True, True]
    assert os.path.exists(os.path.join(s["logger_run_dir"], "exceptions.log"))


def test_persistent_telemetry_fault_never_claims_landing_it_cannot_see(tmp_path):
    s, rows, ls = run("--callback-fault-at", "15", "--callback-fault-count", "0", log_dir=tmp_path)
    assert s["final_state"] == "FAILED"
    assert max(s["alt_at_end"]) < 0.1            # truth: PX4 did land both (AUTO_LAND)
    assert ls["landed_confirmed"][1] is False    # but Drone 2's telemetry was broken: NOT claimed as confirmed
    assert ls["mission_completed"] is False


def test_failure_inside_abort_path_escalates_to_emergency_and_lands(tmp_path):
    s, rows, ls = run("--tick-fault-at", "15", "--tick-fault-handlers", "_st_route,_st_abort", log_dir=tmp_path)
    assert s["emergency"] and s["final_state"] == "FAILED" and s["exit_code"] == 4
    assert s["armed_at_end"] == [False, False] and max(s["alt_at_end"]) < 0.1
    assert ls["emergency"] is True and "EMERGENCY" in ls["event_counts"]


def test_stale_telemetry_in_flight_aborts_and_lands():
    s, rows, _ = run("--vel-invalid-at", "15")
    assert s["final_state"] == "FAILED" and max(s["alt_at_end"]) < 0.1


def test_unique_run_identifiers(tmp_path):
    dirs = set()
    for _ in range(3):
        s, rows, _ = run(log_dir=tmp_path)
        dirs.add(s["logger_run_dir"])
        meta = json.load(open(os.path.join(s["logger_run_dir"], "run_meta.json")))
        assert "SIL" in meta["source"]
    assert len(dirs) == 3
