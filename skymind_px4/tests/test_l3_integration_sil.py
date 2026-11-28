"""
LEVEL 3 - controller integration. Complete INIT->DONE missions of the PRODUCTION SkyMindController in the
kinematic SIL harness (tests/kinematic_sil.py). These verify the controller's decision sequence end to end.
They are NOT flight validation: the vehicle model is a simplified PX4 position loop.
"""
import csv
import json
import math
import os

import pytest

import kinematic_sil as ks


def run(*args, log_dir=None):
    argv = ["--quiet", *args]
    if log_dir:
        argv += ["--log-dir", str(log_dir)]
    s, events, rows, node, log_summary = ks.run(argv)
    return s, events, rows, log_summary


def first(rows, pred):
    return next((r for r in rows if pred(r)), None)


def holds_of(rows, key):
    return [r for r in rows if r[key]]


def check_coordinated_sequence(rows, low, high):
    """Shared assertions for a predictive (cpa) coordinated run."""
    hk, wk_low, wk_high = f"hold{low}", f"wp{low}", f"wp{high}"
    held = holds_of(rows, hk)
    assert held, "the yielding drone never held"
    t_hold, t_rel = held[0]["t"], held[-1]["t"]
    # 1. hold engaged BEFORE the priority drone reached the crossing waypoint (wp index 1 -> 2)
    high_cross = first(rows, lambda r: r[wk_high] >= 2)
    assert high_cross and t_hold < high_cross["t"]
    # 2. the yielding drone's route progression is frozen for the whole hold
    assert len({r[wk_low] for r in held}) == 1
    # 3. the hold position is maintained (the drone stays within 1 m of where it settled)
    settle = [r for r in held if r["t"] >= t_hold + 2.0]
    pk = ("n1", "e1") if low == 1 else ("n2", "e2")
    if settle:
        n0, e0 = settle[0][pk[0]], settle[0][pk[1]]
        assert max(math.hypot(r[pk[0]] - n0, r[pk[1]] - e0) for r in settle) < 1.0
    # 4. release is decided on PREDICTED separation (not on "has crossed"): at release the pair is >= 4.5 m apart
    #    and not closing, and the resumed flight never comes within the 3.5 m conflict threshold afterwards
    #    (i.e. the release was not premature). Truth-model separation; 0.3 m allowance for telemetry noise.
    rel = first(rows, lambda r: r["t"] > t_rel)
    assert rows[rows.index(rel) - 1]["sep"] >= 4.5 - 0.3
    assert rows[rows.index(rel) - 1]["v_close"] <= 0.05 + 0.1
    after = [r for r in rows if r["t"] >= rel["t"] and r["state"] == "ROUTE"]
    assert min(r["sep"] for r in after) > 3.5
    # 5. the priority drone kept flying its route while the other held (moved > 3 m during the hold)
    hn, he = ("n1", "e1") if high == 1 else ("n2", "e2")
    assert math.hypot(held[-1][hn] - held[0][hn], held[-1][he] - held[0][he]) > 3.0
    return t_hold, t_rel


def test_A_baseline_uncoordinated_loss_of_separation():
    s, ev, rows, _ = run("--coordination", "none", "--priority", "1", "--seed", "11")
    assert s["final_state"] == "DONE" and s["cpa_trips"] == 0 and s["guard_trips"] == 0
    assert not any(r["hold1"] or r["hold2"] for r in rows)
    assert 1.0 < s["true_min_airborne_sep_m"] < 3.5      # loss of separation, no last-resort abort
    assert s["guard_would_trip"] >= 1
    # the CPA prediction (shadow) DID see the conflict in advance
    c = first(rows, lambda r: r["state"] == "ROUTE" and r["conflict"] is True)
    assert c is not None and c["t"] < s["min_sep_at_s"]


def test_B1_cpa_priority1_drone2_yields_and_mission_completes():
    s, ev, rows, _ = run("--coordination", "cpa", "--priority", "1", "--seed", "12")
    assert s["final_state"] == "DONE" and s["exit_code"] == 0
    check_coordinated_sequence(rows, low=2, high=1)
    assert s["true_min_airborne_sep_m"] > 4.0 and s["guard_trips"] == 0
    assert max(s["max_setpoint_gap_s"]) <= 0.15          # continuous Offboard setpoints incl. during hold


def test_B2_cpa_priority2_drone1_yields_against_natural_order():
    s, ev, rows, _ = run("--coordination", "cpa", "--priority", "2", "--seed", "13")
    assert s["final_state"] == "DONE"
    check_coordinated_sequence(rows, low=1, high=2)
    assert s["true_min_airborne_sep_m"] > 4.0 and s["guard_trips"] == 0
    assert max(s["max_setpoint_gap_s"]) <= 0.15


@pytest.mark.parametrize("prio", [1, 2])
def test_full_stack_completes(prio):
    s, ev, rows, _ = run("--coordination", "full", "--priority", str(prio), "--seed", "14")
    assert s["final_state"] == "DONE" and s["true_min_airborne_sep_m"] > 4.0
    low = 2 if prio == 1 else 1
    assert any(e[2] == f"UAV {low}" and e[3] == "WAITING" for e in ev)


@pytest.mark.parametrize("noise", [0.0, 0.05, 0.10])
def test_B1_robust_to_velocity_noise(noise):
    s, ev, rows, _ = run("--coordination", "cpa", "--seed", "21", "--noise", str(noise))
    assert s["final_state"] == "DONE" and s["cpa_trips"] == 1


def test_wrong_spawn_refuses_and_never_arms():
    s, ev, rows, _ = run("--spawn2", "3,0", "--coordination", "cpa")      # current ~/run_drones.sh spawn
    assert s["final_state"] == "FAILED" and s["ever_armed"] == [False, False]


def test_without_authorization_never_arms():
    s, ev, rows, _ = run("--no-authorize")
    assert s["final_state"] == "PREFLIGHT_OK" and s["ever_armed"] == [False, False]
    assert s["max_setpoint_gap_s"] == [0.0, 0.0]


def test_velocity_invalid_during_hold_aborts_and_lands():
    s, ev, rows, _ = run("--coordination", "cpa", "--vel-invalid-at", "13.0", "--seed", "3")
    assert s["final_state"] == "FAILED"            # controlled abort: landed + disarmed
    abort = first(rows, lambda r: r["state"] == "ABORT")
    assert abort is not None and abort["hold2"]     # hold never released on unknown prediction
    assert rows[-1]["alt1"] < 0.1 and rows[-1]["alt2"] < 0.1


def test_logger_outputs_consistent_with_truth(tmp_path):
    s, ev, rows, ls = run("--coordination", "cpa", "--seed", "4", log_dir=tmp_path)
    d = s["logger_run_dir"]
    for f in ("run_meta.json", "telemetry.csv", "events.csv", "summary.json"):
        assert os.path.getsize(os.path.join(d, f)) > 0
    summ = json.load(open(os.path.join(d, "summary.json")))
    assert summ["mission_completed"] and summ["landed_confirmed"] == [True, True]
    assert summ["routes_completed"] == [True, True]
    assert abs(summ["min_sep_airborne_m"] - s["true_min_airborne_sep_m"]) < 0.3   # telemetry vs truth
    assert len(summ["cpa_holds"]) == 1 and summ["cpa_holds"][0]["duration_s"] > 2.0
    fc = summ["first_conflict_prediction"]
    assert fc and fc["shadow"] is False and fc["d_cpa_m"] < 3.5 and fc["v_close_ms"] > 0.3
    kinds = [r["kind"] for r in csv.DictReader(open(os.path.join(d, "events.csv")))]
    for k in ("AUTHORISED", "CPA_HOLD", "CPA_CLEAR_START", "CPA_RELEASE", "STATE"):
        assert k in kinds, k
    tel = list(csv.DictReader(open(os.path.join(d, "telemetry.csv"))))
    assert len(tel) == summ["telemetry_rows"] and "uav2_px4_ts_us" in tel[0] and "cpa_d" in tel[0]
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    assert meta["config"]["CPA_MIN_CLOSING_SPEED_MS"] == 0.30 and meta["args"]["coordination"] == "cpa"


def test_baseline_logger_records_shadow_detection(tmp_path):
    s, ev, rows, ls = run("--coordination", "none", "--seed", "5", log_dir=tmp_path)
    summ = json.load(open(os.path.join(s["logger_run_dir"], "summary.json")))
    assert summ["cpa_holds"] == [] and summ["first_conflict_prediction"]["shadow"] is True
    assert summ["detection_lead_time_to_min_sep_s"] > 1.0
    assert summ["guard_would_trip_baseline"] >= 1
