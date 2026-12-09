#!/usr/bin/env python3
"""
SkyMind ground-only arming test evaluator (READ-ONLY; reads logs, sends nothing).

    python3 tools/ground_test_check.py --run RUN_DIR [--monitor independent_monitor.json] [--truth truth_summary.json]

Verdict per criterion: PASS / FAIL / UNVERIFIED (evidence source missing). Overall:
    INCOMPLETE  run has no valid summary (crash/kill)            - never upgraded by other evidence
    FAIL        any criterion FAIL
    UNVERIFIED  no FAIL, but at least one criterion lacks evidence
    PASS        every criterion PASS
"No lift" is judged from Gazebo ground truth (rise < 0.05 m, horizontal displacement < 0.05 m) and the PX4 land detector,
not from the drifting EKF altitude.
"""
import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_status import INCOMPLETE, load  # noqa: E402

LIFT_RISE_MAX_M = 0.05
LIFT_HDISP_MAX_M = 0.05
CMD_SET_MODE, CMD_ARM_DISARM = 176, 400
FORBIDDEN_STATES = ("TAKEOFF", "ROUTE", "LANDING")
FORBIDDEN_EVENTS = ("ABORT", "EXCEPTION", "EMERGENCY", "LAST_RESORT", "DISARM_REFUSED", "LAND_FALLBACK_SENT")


def evaluate(run_dir, monitor_path=None, truth_path=None):
    run = load(run_dir)
    res = []                                     # (criterion, drone, verdict, evidence)

    def add(name, drone, ok, ev):
        res.append((name, drone, "UNVERIFIED" if ok is None else ("PASS" if ok else "FAIL"), ev))

    ev = run["ev"]
    acks = [e for e in ev if e.get("kind") == "CMD_ACK"]
    mon = json.load(open(monitor_path)) if monitor_path and os.path.exists(monitor_path) else None
    truth = json.load(open(truth_path)) if truth_path and os.path.exists(truth_path) else None
    for d in (1, 2):
        tag = f"UAV {d}"
        mine = [e["detail"] for e in acks if e.get("drone") == tag]
        m = mon["drones"].get(str(d)) if mon else None
        src = "run events.csv"
        if not mine and m is not None and m.get("acks"):
            # fallback: the independent monitor's own record of PX4 acknowledgements (command id, result)
            names = {0: "ACCEPTED", 1: "TEMPORARILY_REJECTED", 2: "DENIED", 3: "UNSUPPORTED", 4: "FAILED", 5: "IN_PROGRESS"}
            seen_arm = False
            for _, cmd, result, _ts in m["acks"]:
                if cmd == CMD_SET_MODE:
                    mine.append(f"OFFBOARD-mode request {names.get(result, result)}")
                elif cmd == CMD_ARM_DISARM:
                    mine.append(f"{'DISARM' if seen_arm else 'ARM'} {names.get(result, result)}")
                    seen_arm = True
            src = "independent monitor"
        for intent, label in (("OFFBOARD-mode request", "OFFBOARD ack ACCEPTED"), ("ARM", "ARM ack ACCEPTED"),
                              ("DISARM", "DISARM ack ACCEPTED (no refusal)")):
            got = [x for x in mine if x.startswith(intent + " ")]
            if not got:
                add(label, d, None if not mine else False, "no acknowledgement logged")
            else:
                ok = got[0].endswith("ACCEPTED") if intent != "DISARM" else all(x.endswith("ACCEPTED") for x in got)
                add(label, d, ok, f"[{src}] " + "; ".join(got[:4]) + (f" (+{len(got) - 4} more)" if len(got) > 4 else ""))
        if m is None:
            for label in ("Offboard confirmed by telemetry (disarmed)", "Armed confirmed by telemetry",
                          "Disarmed confirmed by telemetry", "PX4 land detector stayed landed"):
                add(label, d, None, "independent monitor not available")
        else:
            states = [s for _, s in m["events"]]
            add("Offboard confirmed by telemetry (disarmed)", d, any("arming=1 nav=14" in s for s in states),
                "monitor: " + ", ".join(s for s in states if "nav=14" in s)[:120])
            armed_i = next((i for i, s in enumerate(states) if s.startswith("arming=2")), None)
            add("Armed confirmed by telemetry", d, armed_i is not None, f"monitor index {armed_i}")
            dis = armed_i is not None and any(s.startswith("arming=1") for s in states[armed_i + 1:])
            add("Disarmed confirmed by telemetry", d, dis, "arming=1 after arming=2" if dis else "no disarm after arming")
            after_arm = states[armed_i + 1:] if armed_i is not None else []
            add("PX4 land detector stayed landed", d, "landed=False" not in after_arm,
                "landed=False seen after arming" if "landed=False" in after_arm else "no takeoff detected")
        t = truth["models"].get(f"x500_{d - 1}") if truth else None
        if t is None or not t.get("samples"):
            add("No lift (Gazebo truth)", d, None, "Gazebo truth not available")
        else:
            ok = t["max_rise_m"] < LIFT_RISE_MAX_M and t["max_horizontal_displacement_m"] < LIFT_HDISP_MAX_M
            add("No lift (Gazebo truth)", d, ok, f"rise {t['max_rise_m']:.3f} m, horizontal {t['max_horizontal_displacement_m']:.3f} m "
                f"({t['samples']} samples)")
    states_seen = {r["state"] for r in run["tel"]}
    bad_states = sorted(states_seen & set(FORBIDDEN_STATES))
    add("No TAKEOFF / ROUTE / LANDING state", "-", not bad_states if run["tel"] else None, ", ".join(bad_states) or "none")
    bad_ev = sorted({e["kind"] for e in ev if e.get("kind") in FORBIDDEN_EVENTS})
    add("No ABORT / EXCEPTION / EMERGENCY / refusal / fallback events", "-", not bad_ev if ev else None,
        ", ".join(bad_ev) or "none")
    add("Valid summary, final state DONE", "-", run["summary_valid"] and run["summary"].get("final_state") == "DONE",
        run["status"])
    verdicts = [v for _, _, v, _ in res]
    if not run["summary_valid"]:
        overall = INCOMPLETE
    elif "FAIL" in verdicts:
        overall = "FAIL"
    elif "UNVERIFIED" in verdicts:
        overall = "UNVERIFIED"
    else:
        overall = "PASS"
    return overall, res, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--monitor", default=None)
    ap.add_argument("--truth", default=None)
    ap.add_argument("--out", default=None, help="write the table as CSV")
    a = ap.parse_args()
    overall, res, run = evaluate(a.run, a.monitor, a.truth)
    print(f"run: {run['name']}  source: {run['source']}  status: {run['status']}")
    for name, drone, verdict, evidence in res:
        print(f"  [{verdict:10s}] {('Drone ' + str(drone)) if drone != '-' else '      -':8s} {name}: {evidence}")
    print(f"GROUND TEST OVERALL: {overall}")
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["criterion", "drone", "verdict", "evidence"])
            w.writerows(res)
            w.writerow(["OVERALL", "-", overall, run["status"]])
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
