"""
LEVEL 3 - ground hold (revised F1), F2 LAND fallback, F3, F4 evaluator: complete runs of the PRODUCTION controller in the
kinematic SIL, whose PX4 model now includes the mc_pos_control takeoff state machine, barometric estimator drift, the
land detector and PX4's refusal of a non-forced disarm when not landed. Offline model - NOT flight validation.
"""
import csv
import json
import os
import subprocess
import sys

import pytest

import kinematic_sil as ks

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(WS, "tools"))
import ground_test_check  # noqa: E402
import run_status  # noqa: E402


def run(*args, log_dir=None):
    argv = ["--quiet", "--coordination", "cpa", "--seed", "3", *args]
    if log_dir:
        argv += ["--log-dir", str(log_dir)]
    s, ev, rows, node, ls = ks.run(argv)
    return s, rows, ls


def px4(s, d):
    return [w for _, w in s["px4_log"][d]]


# ------------------------------------------------------------------ attempt-2 reproduction: old vs new controller
def test_old_controller_reproduces_attempt_2_and_new_controller_does_not(tmp_path):
    old = tmp_path / "old"
    old.mkdir()
    for f in ("skymind_controller.py", "skymind_logger.py", "cpa_math.py"):
        (old / f).write_text(subprocess.run(["git", "-C", WS, "show", f"ea7cbd2:{f}"], capture_output=True,
                                            text=True, check=True).stdout)
    code = (f"import sys; sys.path[:0] = [{str(old)!r}, {HERE!r}]\n"
            "import skymind_controller as sc, kinematic_sil as k, json\n"
            "s, ev, rows, node, _ = k.run(['--quiet', '--coordination', 'cpa', '--seed', '3', '--arm-only', '--hold-s', '5',"
            " '--baro-drift', '2:0.02'])\n"
            "print(json.dumps({'file': sc.__file__, 'final': s['final_state'], 'd2': [w for _, w in s['px4_log'][2]]}))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r["file"].startswith(str(old))
    assert r["final"] == "FAILED" and "TAKEOFF_DETECTED" in r["d2"] and "DISARM_REFUSED (not landed)" in r["d2"]
    s, rows, _ = run("--arm-only", "--hold-s", "5", "--baro-drift", "2:0.02")
    assert s["final_state"] == "DONE"
    assert "TAKEOFF_DETECTED" not in px4(s, 2) and "DISARMED (command)" in px4(s, 2)


# ------------------------------------------------------------------ revised F1 under estimator drift
@pytest.mark.parametrize("drift", ["1:0.03", "1:-0.03", "2:0.03", "2:-0.03", "1:0.05,2:-0.05", "1:-0.02,2:0.04"])
def test_arm_only_stays_on_ground_and_disarms_on_command_under_drift(drift):
    s, rows, _ = run("--arm-only", "--hold-s", "5", "--baro-drift", drift)
    assert s["final_state"] == "DONE" and s["exit_code"] == 0 and s["armed_at_end"] == [False, False]
    assert max(s["max_alt"]) < 0.01                          # TRUTH: no rise at all
    for d in (1, 2):
        log = px4(s, d)
        assert "TAKEOFF_DETECTED" not in log and "DISARMED (command)" in log
        assert log.index("OFFBOARD armed=False") < next(i for i, w in enumerate(log) if w.startswith("ARMED"))


@pytest.mark.parametrize("prio", ["1", "2"])
def test_tactical_flight_path_unchanged_with_drift(prio):
    s, rows, _ = run("--priority", prio, "--baro-drift", "1:0.01,2:-0.01")
    assert s["final_state"] == "DONE" and s["cpa_trips"] == 1 and s["true_min_airborne_sep_m"] > 4.0
    for d in (1, 2):
        assert "TAKEOFF_DETECTED" in px4(s, d) and "DISARMED (landed)" in px4(s, d)


# ------------------------------------------------------------------ F2 end to end
@pytest.mark.parametrize("uid", [1, 2])
def test_disarm_refusal_recovered_by_land_fallback_and_reported_failed(tmp_path, uid):
    s, rows, ls = run("--arm-only", "--hold-s", "5", "--refuse-disarm", f"{uid}:3", log_dir=tmp_path)
    assert s["final_state"] == "FAILED" and s["exit_code"] == 6 and s["armed_at_end"] == [False, False]
    assert "AUTO_LAND" in px4(s, uid) and "AUTO_LAND" not in px4(s, 3 - uid)
    assert max(s["max_alt"]) < 0.01
    ev = list(csv.DictReader(open(os.path.join(s["logger_run_dir"], "events.csv"))))
    mine = [e["kind"] for e in ev if e["drone"] == f"UAV {uid}"]
    for k in ("DISARM_REFUSED", "LAND_FALLBACK_SENT", "LAND_FALLBACK_ACTIVE", "DISARMED_AFTER_LAND"):
        assert k in mine, k
    assert mine.index("DISARM_REFUSED") < mine.index("LAND_FALLBACK_SENT") < mine.index("DISARMED_AFTER_LAND")
    assert any(e["kind"] == "CMD_ACK" and "TEMPORARILY_REJECTED" in e["detail"] for e in ev if e["drone"] == f"UAV {uid}")
    assert ls["final_state"] == "FAILED"
    overall, res, _ = ground_test_check.evaluate(s["logger_run_dir"])
    assert overall == "FAIL"


def test_refusal_during_abort_before_takeoff(tmp_path):
    s, rows, ls = run("--deny-arm", "2:9", "--refuse-disarm", "1:2", log_dir=tmp_path)
    assert s["final_state"] == "FAILED" and s["armed_at_end"] == [False, False] and max(s["max_alt"]) < 0.01
    ev = [e["kind"] for e in csv.DictReader(open(os.path.join(s["logger_run_dir"], "events.csv"))) if e["drone"] == "UAV 1"]
    assert "DISARM_REFUSED" in ev and "LAND_FALLBACK_SENT" in ev


# ------------------------------------------------------------------ incomplete-run handling for a ground test
def test_process_killed_during_arm_hold_is_incomplete(tmp_path):
    s, rows, ls = run("--arm-only", "--hold-s", "5", "--crash-at", "7.0", log_dir=tmp_path)
    assert ls is None and "ARM_HOLD" in s["states_seen"]
    d = s["logger_run_dir"]
    assert not os.path.exists(os.path.join(d, "summary.json"))
    st = run_status.load(d)
    assert st["status"] == run_status.INCOMPLETE and st["partial"]["rows"] > 0      # partial evidence preserved
    overall, res, _ = ground_test_check.evaluate(d)
    assert overall == run_status.INCOMPLETE


# ------------------------------------------------------------------ F4 evaluator: no PASS without evidence
def test_evaluator_requires_independent_evidence_for_pass(tmp_path):
    s, rows, ls = run("--arm-only", "--hold-s", "5", log_dir=tmp_path)
    d = s["logger_run_dir"]
    overall, res, _ = ground_test_check.evaluate(d)                 # no monitor, no truth
    assert overall == "UNVERIFIED"
    assert all(v == "PASS" for name, _, v, _ in res if "ack" in name)   # acks from the run's own CMD_ACK events
    mon = {"drones": {str(i): {"events": [[0.1, "arming=1 nav=4 failsafe=False"], [0.2, "landed=True"],
                                          [1.0, "arming=1 nav=14 failsafe=False"], [1.2, "arming=2 nav=14 failsafe=False"],
                                          [6.5, "arming=1 nav=14 failsafe=False"]], "acks": []} for i in (1, 2)}}
    truth = {"models": {f"x500_{i}": {"samples": 500, "max_rise_m": 0.0, "max_horizontal_displacement_m": 0.0}
                        for i in (0, 1)}}
    json.dump(mon, open(tmp_path / "mon.json", "w"))
    json.dump(truth, open(tmp_path / "truth.json", "w"))
    overall, res, _ = ground_test_check.evaluate(d, str(tmp_path / "mon.json"), str(tmp_path / "truth.json"))
    assert overall == "PASS", [r for r in res if r[2] != "PASS"]
    truth["models"]["x500_1"]["max_horizontal_displacement_m"] = 0.07           # the attempt-2 skid
    json.dump(truth, open(tmp_path / "truth.json", "w"))
    overall, res, _ = ground_test_check.evaluate(d, str(tmp_path / "mon.json"), str(tmp_path / "truth.json"))
    assert overall == "FAIL"
