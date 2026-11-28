"""
LEVEL 2 - fault handling (I-1) and arming-sequence safety (I-3) of the PRODUCTION SkyMindController.
Real node, injected telemetry, simulated clock, publishers intercepted (tests/fixture.py). No DDS traffic.
"""
import os
import re

import pytest
from px4_msgs.msg import VehicleCommand, VehicleStatus

from fixture import ALT, CLOCK, Harness, sc

LAND = VehicleCommand.VEHICLE_CMD_NAV_LAND
ARM = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
MODE = VehicleCommand.VEHICLE_CMD_DO_SET_MODE


@pytest.fixture
def h():
    hs = []

    def make(**kw):
        x = Harness(**kw)
        hs.append(x)
        return x
    yield make
    for x in hs:
        x.destroy()


def cmds(hx, uid, command=None, param1=None):
    out = []
    for t, m in hx.rec[uid]["cmd"].msgs:
        if (command is None or m.command == command) and (param1 is None or abs(m.param1 - param1) < 1e-6):
            out.append((t, m))
    return out


def airborne(hx):
    hx.to_route()
    for u in hx.node.uavs:
        hx.set_kin(u.id, u.takeoff_target)
    hx.advance()
    return hx


# ------------------------------------------------------------------ I-1: exceptions in telemetry callbacks
def test_subscription_callback_exception_is_contained(h):
    hx = h()
    u2 = hx.node.uavs[1]
    # the REAL callback object registered with the ROS subscription
    u2.sub_pos.callback(None)          # would raise AttributeError inside _on_pos
    assert hx.node.fault_count == 1 and hx.node.fault_pending is not None
    assert "UAV 2 local_position callback" in hx.node.fault_pending


def test_callback_fault_before_flight_fails_without_any_command(h):
    hx = h()
    hx.node.uavs[0].sub_status.callback(None)
    hx.advance()
    assert hx.node.state == "FAILED" and hx.node.finished
    assert not cmds(hx, 1) and not cmds(hx, 2)


def test_callback_fault_in_flight_aborts_and_commands_land_to_both(h):
    hx = airborne(h())
    hx.node.uavs[1].sub_pos.callback(None)
    hx.advance()
    assert hx.node.state == "ABORT"
    hx.advance(ticks=2)
    assert cmds(hx, 1, LAND) and cmds(hx, 2, LAND)


def test_repeating_callback_fault_output_is_bounded(h, tmp_path, capsys):
    import skymind_logger
    lg = skymind_logger.RunLogger(str(tmp_path), dict(scenario="xcross", coordination="cpa", priority=1),
                                  {}, clock=CLOCK.monotonic, source="test")
    hx = h(logger=lg)
    hx.node.logger = lg
    for _ in range(200):
        hx.node.uavs[1].sub_pos.callback(None)
    assert hx.node.fault_count == 200
    tb_count = open(os.path.join(lg.run_dir, "exceptions.log")).read().count("Traceback")
    assert tb_count == sc.FAULT_TRACEBACKS_PER_SOURCE
    assert capsys.readouterr().err.count("Traceback") == sc.FAULT_TRACEBACKS_PER_SOURCE


# ------------------------------------------------------------------ I-1: failures of the control logic itself
def test_repeated_tick_failure_escalates_to_emergency_and_lands(h):
    hx = airborne(h())
    n = hx.node

    def broken(now):
        raise RuntimeError("injected")
    n._st_route = broken
    n._st_abort = broken
    hx.advance(ticks=4)
    assert n.emergency and n.state == "EMERGENCY"
    t_first = cmds(hx, 1, LAND)[0][0]
    hx.advance(ticks=25)                                   # 2.5 s: LAND is re-sent (no telemetry confirmation yet)
    assert len(cmds(hx, 1, LAND)) >= 2 and len(cmds(hx, 2, LAND)) >= 2
    assert n.state == "EMERGENCY" and not n.finished       # never claims success while telemetry says airborne
    # telemetry now shows both on the ground and disarmed -> only then does it report and finish
    for u in n.uavs:
        hx.set_kin(u.id, (u.start_n, u.start_e, u.ground_d))
        hx.status[u.id] = dict(armed=False, nav=VehicleStatus.NAVIGATION_STATE_AUTO_LAND)
    hx.advance(ticks=20)
    assert n.finished and n.state == "FAILED" and n.exit_code == 4
    assert all(u.landed_confirmed for u in n.uavs)
    assert t_first is not None


def test_emergency_survives_a_failing_command_path_and_times_out_honestly(h):
    hx = airborne(h())
    n = hx.node

    def broken(*a, **k):
        raise RuntimeError("injected")
    n._st_route = broken
    n._st_abort = broken
    for u in n.uavs:
        u.cmd_land = broken                                # even the emergency command path fails
    hx.advance(ticks=4)
    assert n.emergency
    hx.advance(ticks=int(sc.EMERGENCY_TIMEOUT_S * 10) + 20)
    assert n.finished and n.state == "FAILED" and n.exit_code == 4
    assert not any(u.landed_confirmed for u in n.uavs)    # nothing claimed


def test_tick_failures_before_flight_fail_instead_of_emergency(h):
    hx = h()
    n = hx.node
    n._st_init = lambda now: (_ for _ in ()).throw(RuntimeError("x"))
    hx.advance(ticks=3)
    assert n.state == "FAILED" and not n.emergency and not cmds(hx, 1) and not cmds(hx, 2)


def test_stream_failure_counts_as_tick_failure(h):
    hx = airborne(h())
    n = hx.node
    n.uavs[0].stream = lambda dt: (_ for _ in ()).throw(RuntimeError("stream"))
    n._st_abort = lambda now: (_ for _ in ()).throw(RuntimeError("abort"))
    hx.advance(ticks=4)
    assert n.emergency


# ------------------------------------------------------------------ I-1: the ROS executor itself failing
def test_run_loop_survives_transient_executor_errors(h):
    hx = h()
    calls = {"n": 0}

    def spin(node):
        calls["n"] += 1
        if calls["n"] in (2, 3):
            raise RuntimeError("executor glitch")
        if calls["n"] > 6:
            node.finished = True
    sc.run_loop(hx.node, spin=spin, ok=lambda: True)
    assert hx.node.fault_count == 2 and hx.node.exit_code == 0


def test_run_loop_last_resort_on_persistent_executor_failure(h):
    hx = airborne(h())

    def spin(node):
        raise RuntimeError("executor dead")
    sc.run_loop(hx.node, spin=spin, ok=lambda: True)
    n = hx.node
    assert n.finished and n.state == "FAILED" and n.exit_code == 5
    assert cmds(hx, 1, LAND) and cmds(hx, 2, LAND)       # best-effort LAND burst to both airborne drones


def test_main_closes_log_in_finally():
    src = open(sc.__file__).read()
    main = src[src.index("def main() -> int:"):src.index("def run_loop(")]
    assert "finally:" in main and "logger.close(node)" in main.split("finally:")[1]
    assert "except BaseException" in main and "last_resort_exit" in main


# ------------------------------------------------------------------ I-3: arming sequence
def run_until(hx, pred, max_ticks=400):
    for _ in range(max_ticks):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        if pred() or hx.node.finished:
            return


class AutoPX4:
    """Minimal responder: accept OFFBOARD/ARM into the fixture's status (optionally refusing ARM for one drone)."""

    def __init__(self, hx, refuse_arm=()):
        self.hx, self.refuse = hx, set(refuse_arm)
        self.seen = {1: 0, 2: 0}
        self.order = []

    def poll(self):
        for uid in (1, 2):
            msgs = self.hx.rec[uid]["cmd"].msgs
            for t, m in msgs[self.seen[uid]:]:
                st = self.hx.status[uid]
                if m.command == MODE:
                    st["nav"] = VehicleStatus.NAVIGATION_STATE_OFFBOARD
                    self.order.append((uid, "OFFBOARD", st["armed"]))
                elif m.command == ARM and m.param1 > 0.5 and uid not in self.refuse:
                    st["armed"] = True
                    self.order.append((uid, "ARM", st["nav"]))
                elif m.command == ARM and m.param1 < 0.5:
                    st["armed"] = False
                    self.order.append((uid, "DISARM", st["nav"]))
            self.seen[uid] = len(msgs)


def drive(hx, px, ticks):
    for _ in range(ticks):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        px.poll()
        if hx.node.finished:
            return


def test_offboard_is_selected_while_disarmed_and_arming_follows(h):
    hx = h()
    px = AutoPX4(hx)
    run_until(hx, lambda: hx.node.state == "PRESTREAM")
    drive(hx, px, 60)
    offb = [o for o in px.order if o[1] == "OFFBOARD"]
    arms = [o for o in px.order if o[1] == "ARM"]
    assert offb and all(armed is False for _, _, armed in offb)                      # Offboard before arming
    assert arms and all(nav == VehicleStatus.NAVIGATION_STATE_OFFBOARD for _, _, nav in arms)
    assert px.order.index(offb[-1]) < px.order.index(arms[0])
    assert hx.node.state == "TAKEOFF"                                                # climb starts immediately


def test_arm_sync_deadline_disarms_the_armed_drone(h):
    hx = h()
    px = AutoPX4(hx, refuse_arm={2})
    run_until(hx, lambda: hx.node.state == "PRESTREAM")
    drive(hx, px, 120)
    assert hx.node.state in ("ABORT", "FAILED")
    first_arm = next(t for t, m in hx.rec[1]["cmd"].msgs if m.command == ARM and m.param1 > 0.5)
    disarm = [t for t, m in hx.rec[1]["cmd"].msgs if m.command == ARM and m.param1 < 0.5]
    assert disarm and disarm[0] - first_arm < 11.0 - 2.0          # well before PX4's ~11 s auto-disarm
    assert hx.status[1]["armed"] is False


def test_no_liftoff_within_budget_aborts(h):
    hx = h()
    px = AutoPX4(hx)
    run_until(hx, lambda: hx.node.state == "PRESTREAM")
    drive(hx, px, 40)                     # reaches TAKEOFF, but the fixture drones never climb
    assert hx.node.state == "TAKEOFF"
    drive(hx, px, int(sc.ARMED_ON_GROUND_MAX_S * 10) + 10)
    assert hx.node.state in ("ABORT", "FAILED")
    assert any(o[1] == "DISARM" for o in px.order if o[0] == 1) and any(o[1] == "DISARM" for o in px.order if o[0] == 2)


def test_arm_only_cannot_reach_takeoff_or_route(h):
    hx = h()
    hx.node.arm_only = True
    px = AutoPX4(hx)
    run_until(hx, lambda: hx.node.state == "PRESTREAM")
    states = set()
    for _ in range(400):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        px.poll()
        states.add(hx.node.state)
        if hx.node.state == "ARM_HOLD":
            for u in hx.node.uavs:
                assert u.target == u.hold_point and abs(u.target[2] - u.ground_d) < 1e-9   # ground-level setpoint
        if hx.node.finished:
            break
    assert "ARM_HOLD" in states and not states & {"TAKEOFF", "ROUTE", "LANDING"}
    assert hx.node.state == "DONE" and not hx.status[1]["armed"] and not hx.status[2]["armed"]


def test_arm_only_transition_code_has_no_path_to_takeoff():
    src = open(sc.__file__).read()
    arm_hold = src[src.index("    def _st_arm_hold"):src.index("    @staticmethod\n    def status_ok_not_armed")]
    assert re.findall(r'set_state\("(\w+)"\)', arm_hold) == ["DISARMING", "DISARMING"]
    arming = src[src.index("    def _st_arming"):src.index("    # ----- OFFBOARD -----")]
    branch = arming[arming.index("if self.arm_only:"):arming.index("else:", arming.index("if self.arm_only:"))]
    assert 'set_state("ARM_HOLD")' in branch and "TAKEOFF" not in branch


# ------------------------------------------------------------------ I-5
def test_no_nonexistent_px4_parameter_names():
    src = open(sc.__file__).read()
    assert "COM_DISARM_PRE)" not in src and "COM_DISARM_PRE " not in src and "COM_DISARM_PRFLT" in src


def test_emergency_protection_thresholds_unchanged():
    assert sc.CRITICAL_SEP_M == 1.0 and sc.HARD_SEP_M == 1.6 and sc.RELEASE_SEP_M == 2.6
    assert sc.CPA_TRIGGER_DIST_M == 3.5 and sc.CPA_RELEASE_DIST_M == 4.5 and sc.CPA_HORIZON_S == 5.0


def test_mistyped_fixture_constant_guard():
    # ALT imported to keep fixture usage explicit; cruise altitude is 3 m below a ground at 0
    assert ALT == -3.0


# ------------------------------------------------------------------ authorisation boundary (static, production source)
def _transitions(src):
    """{target_state: {handler functions that set it}} parsed from the production controller source."""
    out, fn = {}, None
    for line in src.splitlines():
        m = re.match(r"\s+def (\w+)\(", line)
        if m:
            fn = m.group(1)
        for t in re.findall(r'set_state\("(\w+)"\)', line):
            out.setdefault(t, set()).add(fn)
    return out


def test_only_the_typed_authorisation_can_start_the_arming_chain():
    src = open(sc.__file__).read()
    tr = _transitions(src)
    assert tr["AWAIT_AUTH"] == {"_finish_init"}
    fi = src[src.index("    def _finish_init"):src.index("    # ----- AWAIT_AUTH")]
    assert fi.index("if not self.authorize:") < fi.index('self.set_state("AWAIT_AUTH")')   # unauthorised exits first
    assert tr["PRESTREAM"] == {"_st_await_auth"}          # only after the operator typed the token
    assert tr["OFFBOARD"] == {"_st_prestream"} and tr["ARMING"] == {"_st_offboard"}
    assert tr["TAKEOFF"] == {"_st_arming"} and tr["ARM_HOLD"] == {"_st_arming"}
    assert tr["ROUTE"] == {"_st_takeoff"}
    # ARM (param1=1) is only ever sent from the ARMING handler
    callers = set()
    fn = None
    for line in src.splitlines():
        m = re.match(r"\s+def (\w+)\(", line)
        if m:
            fn = m.group(1)
        if ".cmd_arm()" in line:
            callers.add(fn)
    assert callers == {"_st_arming"}
    # streaming (heartbeat + setpoints) only starts after authorisation, or in abort/emergency paths
    starts = {fn for fn, line in _lines_with_fn(src) if "self.streaming = True" in line}
    assert starts == {"_st_await_auth", "abort", "_enter_emergency"}


def _lines_with_fn(src):
    fn = None
    for line in src.splitlines():
        m = re.match(r"\s+def (\w+)\(", line)
        if m:
            fn = m.group(1)
        yield fn, line
