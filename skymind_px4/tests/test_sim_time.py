"""
Sim-time investigation for B1 (proposal only - the controller is NOT switched to sim time yet).
1. GazeboClock prototype logic (tools/sim_clock.py): monotonic sim seconds, wall-clock stall watchdog.
2. Offline evidence (kinematic SIL): with the controller on WALL time and the simulation at RTF 0.77 (measured live),
   the experiment departs from its design; with the controller on SIM time it matches the RTF = 1 design.
"""
import math
import os
import sys
import time

import pytest

import kinematic_sil as ks

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))


class _Msg:
    class _T:
        def __init__(self, s):
            self.sec, self.nsec = int(s), int(round((s - int(s)) * 1e9))

    def __init__(self, s):
        self.sim = self._T(s)


def test_gazebo_clock_logic_and_stall_watchdog():
    sim_clock = pytest.importorskip("sim_clock")
    c = sim_clock.GazeboClock.__new__(sim_clock.GazeboClock)       # logic only, no subscription
    import threading
    c._lock, c._sim, c._wall_at_update, c.updates, c.stall_s = threading.Lock(), None, None, 0, 0.05
    assert not c.ready() and c.stalled()
    with pytest.raises(RuntimeError):
        c.monotonic()
    c._on_clock(_Msg(12.5))
    assert c.ready() and c.monotonic() == pytest.approx(12.5) and not c.stalled()
    c._on_clock(_Msg(12.4))                  # never goes backwards
    assert c.monotonic() == pytest.approx(12.5)
    time.sleep(0.08)
    assert c.stalled()                       # sim clock frozen for > stall_s of wall time -> must be treated as a fault
    c._on_clock(_Msg(12.6))
    assert not c.stalled()


def cruise_and_holds(rtf, clock):
    s, ev, rows, node, _ = ks.run(["--quiet", "--coordination", "cpa", "--priority", "1", "--seed", "4",
                                   "--rtf", str(rtf), "--controller-clock", clock])
    ratio = s["vehicle_sim_time_s"] / s["sim_time_s"]
    route = [r for r in rows if r["state"] == "ROUTE"]
    sp = [math.hypot(b["n1"] - a["n1"], b["e1"] - a["e1"]) / ((b["t"] - a["t"]) * ratio)
          for a, b in zip(route, route[1:]) if b["t"] > a["t"] and not a["hold1"] and not a["hold2"]]
    return s, sorted(sp)[int(0.9 * len(sp))]


def test_wall_clock_controller_departs_from_design_at_live_rtf():
    s_ref, v_ref = cruise_and_holds(1.0, "wall")
    s_wall, v_wall = cruise_and_holds(0.77, "wall")
    assert abs(v_ref - 1.5) < 0.1
    assert v_wall > 1.65                         # setpoints advance on wall time -> about 1.5 / 0.77 m/s of sim time
    assert s_wall["cpa_trips"] != s_ref["cpa_trips"] or abs(v_wall - v_ref) > 0.15


def test_sim_clock_controller_matches_design_at_live_rtf():
    s_ref, v_ref = cruise_and_holds(1.0, "wall")
    for rtf in (0.93, 0.77):
        s_sim, v_sim = cruise_and_holds(rtf, "sim")
        assert s_sim["final_state"] == "DONE" and s_sim["cpa_trips"] == s_ref["cpa_trips"]
        assert abs(v_sim - v_ref) < 0.05
        assert abs(s_sim["true_min_airborne_sep_m"] - s_ref["true_min_airborne_sep_m"]) < 0.2
