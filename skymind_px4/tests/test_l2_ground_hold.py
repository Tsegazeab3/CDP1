"""
LEVEL 2 - revised F1 ground hold, F3 pre-arm ground reference, F2 disarm-refusal LAND fallback
(skymind_recovery/reports/GROUND_HOLD_DESIGN.md). Real SkyMindController node, injected telemetry, simulated clock.
"""
import math

import numpy as np
import pytest
from px4_msgs.msg import VehicleCommand, VehicleCommandAck, VehicleStatus

from fixture import CLOCK, Harness, sc

LAND = VehicleCommand.VEHICLE_CMD_NAV_LAND
ARM = VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM
MODE = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
AUTO_LAND = VehicleStatus.NAVIGATION_STATE_AUTO_LAND
OFFBOARD = VehicleStatus.NAVIGATION_STATE_OFFBOARD


def px4_want_takeoff(sp, est_z_local, armed=True, fresh=True):
    """Transcription of PX4 mc_pos_control (Offboard branch, this PX4 tree):
    want_takeoff = armed && fresh && (sp.pos.z < est z  ||  sp.vel.z < 0  ||  sp.acc.z < 0)."""
    if not (armed and fresh):
        return False
    pz, vz, az = float(sp.position[2]), float(sp.velocity[2]), float(sp.acceleration[2])
    return (math.isfinite(pz) and pz < est_z_local) or (math.isfinite(vz) and vz < 0.0) or (math.isfinite(az) and az < 0.0)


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


class PX4Responder:
    """Accepts OFFBOARD/ARM/DISARM/LAND into the fixture status; can refuse DISARM (ack TEMPORARILY_REJECTED) for a drone."""

    def __init__(self, hx, refuse_disarm=None, land_works=True):
        self.hx, self.refuse = hx, dict(refuse_disarm or {})
        self.land_works = land_works
        self.seen = {1: 0, 2: 0}

    def poll(self):
        for uid in (1, 2):
            msgs = self.hx.rec[uid]["cmd"].msgs
            for t, m in msgs[self.seen[uid]:]:
                st = self.hx.status[uid]
                ack = VehicleCommandAck()
                ack.command, ack.result = m.command, VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED
                if m.command == MODE:
                    st["nav"] = OFFBOARD
                elif m.command == ARM and m.param1 > 0.5:
                    st["armed"] = True
                elif m.command == ARM:
                    assert abs(m.param2) < 1.0, "forced disarm must never be used"
                    if self.refuse.get(uid, 0) > 0 and st["nav"] != AUTO_LAND:
                        self.refuse[uid] -= 1
                        ack.result = VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED
                    else:
                        st["armed"] = False
                elif m.command == LAND:
                    if self.land_works:
                        st["nav"] = AUTO_LAND
                    else:
                        ack.result = VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED
                u = self.hx.node.uavs[uid - 1]
                u._on_ack(ack)
            self.seen[uid] = len(msgs)


def drive(hx, px, ticks, stop=None, landed=None):
    """landed=None: the fixture derives the land flag from altitude; True/False: PX4 land detector forced (the real
    detector does not follow barometric EKF drift)."""
    for _ in range(ticks):
        CLOCK.t += 0.1
        hx.feed(landed=landed)
        hx.node.tick()
        px.poll()
        if hx.node.finished or (stop and stop()):
            return


def to_prestream(hx):
    for _ in range(40):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        if hx.node.state == "PRESTREAM":
            return
    raise AssertionError(hx.node.state)


def sp_msgs(hx, uid, since=0):
    return [m for _, m in hx.rec[uid]["sp"].msgs[since:]]


# ------------------------------------------------------------------ revised F1: ground-hold setpoint form
@pytest.mark.parametrize("arm_only", [True, False])
def test_ground_hold_setpoint_form_in_every_ground_phase_both_drones(h, arm_only):
    hx = h()
    hx.node.arm_only = arm_only
    px = PX4Responder(hx)
    to_prestream(hx)
    phases = {}
    for _ in range(80):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        px.poll()
        st = hx.node.state
        if st in ("PRESTREAM", "OFFBOARD", "ARMING", "ARM_HOLD"):
            for uid in (1, 2):
                s = hx.rec[uid]["sp"].msgs[-1][1]
                mo = hx.rec[uid]["mode"].msgs[-1][1]
                assert math.isnan(s.position[2]) and s.velocity[2] == 0.0, (st, list(s.position), list(s.velocity))
                assert math.isnan(s.velocity[0]) and math.isnan(s.velocity[1])
                assert math.isfinite(s.position[0]) and math.isfinite(s.position[1])
                assert mo.position and mo.velocity and not mo.acceleration
                u = hx.node.uavs[uid - 1]
                assert abs(s.position[0] - (u.ground_hold_xy[0] - u.off_n)) < 1e-6
                assert abs(s.position[1] - (u.ground_hold_xy[1] - u.off_e)) < 1e-6
                phases.setdefault(st, 0)
                phases[st] += 1
        if st == "TAKEOFF" or hx.node.finished:
            break
    assert {"PRESTREAM", "OFFBOARD", "ARMING"} <= set(phases)
    if arm_only:
        assert "ARM_HOLD" in phases


@pytest.mark.parametrize("drift", list(np.linspace(-1.0, 1.0, 41)))
def test_px4_never_wants_takeoff_from_ground_hold_under_any_drift(h, drift):
    hx = h()
    to_prestream(hx)
    hx.node.tick()
    s = hx.rec[2]["sp"].msgs[-1][1]
    est = hx.node.uavs[1].ground_d - hx.node.uavs[1].off_d + drift     # local estimate drifted by `drift`
    assert px4_want_takeoff(s, est) is False


def test_old_fixed_altitude_hold_reproduces_attempt_2_failure():
    """The setpoint form used before the fix (position z = ground reference) makes PX4 start a takeoff as soon as the
    estimate sinks below it - exactly ground test attempt 2 (Drone 2: setpoint 1.5-3 cm above the drifting estimate)."""
    class SP:
        position = [0.0, 0.0, -0.026]
        velocity = [float("nan")] * 3
        acceleration = [float("nan")] * 3
    assert px4_want_takeoff(SP, est_z_local=0.0) is True          # estimate 2.6 cm below the setpoint -> takeoff
    assert px4_want_takeoff(SP, est_z_local=-0.30) is False       # Drone 1 case: estimate 0.27 m above -> stays


def test_no_altitude_offset_is_ever_commanded_on_the_ground(h):
    hx = h()
    hx.node.arm_only = True
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 300)
    assert hx.node.state == "DONE"
    for uid in (1, 2):
        for s in sp_msgs(hx, uid):
            assert math.isnan(s.position[2]) and s.velocity[2] == 0.0


# ------------------------------------------------------------------ F3: measured ground reference right before arming
def test_ground_reference_captured_after_offboard_before_first_arm(h):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    # estimator drift since INIT: drone 2 now reads 0.12 m lower, drone 1 0.08 m higher (both within tolerance)
    for uid, dz in ((1, -0.08), (2, +0.12)):
        p, v = hx.kin[uid]
        hx.set_kin(uid, (p[0], p[1], p[2] + dz), v)
    g_init = [u.ground_d for u in hx.node.uavs]
    drive(hx, px, 60, stop=lambda: hx.node.state in ("ARM_HOLD", "TAKEOFF"), landed=True)
    assert hx.node.state in ("ARM_HOLD", "TAKEOFF"), hx.node.state
    for uid, dz, u, g0 in zip((1, 2), (-0.08, +0.12), hx.node.uavs, g_init):
        assert abs(u.ground_d - (g0 + dz)) < 1e-6              # re-captured from the measured position
        assert abs(u.takeoff_target[2] - (u.ground_d - sc.CRUISE_ALT_M)) < 1e-9
        first_arm = next(t for t, m in hx.rec[uid]["cmd"].msgs if m.command == ARM and m.param1 > 0.5)
        offb = next(t for t, m in hx.rec[uid]["cmd"].msgs if m.command == MODE)
        assert offb < first_arm


@pytest.mark.parametrize("fault", ["stale", "not_landed", "moving", "drift", "moved_xy", "vel_invalid"])
def test_untrustworthy_ground_reference_aborts_before_any_arm(h, fault):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 26, stop=lambda: hx.node.state == "OFFBOARD")
    assert hx.node.state == "OFFBOARD"
    u2 = hx.node.uavs[1]
    p, v = hx.kin[2]
    if fault == "drift":
        hx.set_kin(2, (p[0], p[1], p[2] + sc.VERT_TOL_M + 0.1), v)
    elif fault == "moved_xy":
        hx.set_kin(2, (p[0] + sc.OFFSET_TOLERANCE_M + 0.2, p[1], p[2]), v)
    elif fault == "moving":
        hx.set_kin(2, p, (0.5, 0.0, 0.0))
    elif fault == "vel_invalid":
        hx.vel_valid[2] = False
    for _ in range(30):
        CLOCK.t += 0.1
        hx.feed(landed=False if fault == "not_landed" else True)
        if fault == "stale":
            u2.pos_rx_t = CLOCK.t - 0.5          # last position 0.5 s old: inside the 1 s monitor limit, outside 0.2 s
        hx.node.tick()
        px.poll()
        if hx.node.state != "OFFBOARD":
            break
    assert hx.node.state in ("ABORT", "FAILED"), fault
    assert not any(m.command == ARM and m.param1 > 0.5 for uid in (1, 2) for _, m in hx.rec[uid]["cmd"].msgs)


def test_takeoff_transition_leaves_ground_hold_and_climbs_from_measured_ground(h):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 60, stop=lambda: hx.node.state == "TAKEOFF")
    assert hx.node.state == "TAKEOFF"
    n0 = len(hx.rec[1]["sp"].msgs)
    drive(hx, px, 5)
    for uid in (1, 2):
        u = hx.node.uavs[uid - 1]
        assert not u.ground_hold
        s = sp_msgs(hx, uid, n0)[-1]
        assert math.isfinite(s.position[2]) and math.isnan(s.velocity[2])
        assert s.position[2] < u.ground_d - u.off_d       # setpoint now ABOVE the measured ground (climbing)


def test_abort_on_the_ground_keeps_ground_hold(h):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 26, stop=lambda: hx.node.state == "OFFBOARD")
    hx.node.abort("test abort on the ground")
    n0 = len(hx.rec[1]["sp"].msgs)
    drive(hx, px, 10)
    for uid in (1, 2):
        for s in sp_msgs(hx, uid, n0):
            assert math.isnan(s.position[2]) and s.velocity[2] == 0.0


# ------------------------------------------------------------------ F2: disarm refusal -> LAND fallback
def events(hx):
    return [(k, d) for (k, d) in getattr(hx, "_ev", [])]


class EvLog:
    def __init__(self):
        self.ev = []

    def event(self, now, kind, drone, detail):
        self.ev.append((kind, drone, detail))

    def tick(self, node, now):
        pass

    def exception(self, *a):
        pass


@pytest.mark.parametrize("uid", [1, 2])
def test_refused_disarm_commands_land_and_confirms_by_telemetry(h, uid):
    hx = h()
    lg = EvLog()
    hx.node.logger = lg
    hx.node.arm_only = True
    hx.node.hold_s = 2.0
    px = PX4Responder(hx, refuse_disarm={uid: 99})          # PX4 keeps refusing until in AUTO_LAND
    to_prestream(hx)
    drive(hx, px, 600)
    n = hx.node
    assert n.finished and n.state == "FAILED" and n.exit_code == 6
    kinds = [k for k, d, _ in lg.ev if d == f"UAV {uid}" or k in ("STATE",)]
    order = [k for k in kinds if k in ("DISARM_REFUSED", "LAND_FALLBACK_SENT", "LAND_FALLBACK_ACTIVE", "DISARMED_AFTER_LAND")]
    assert order[:2] == ["DISARM_REFUSED", "LAND_FALLBACK_SENT"]
    assert order.index("LAND_FALLBACK_ACTIVE") < order.index("DISARMED_AFTER_LAND")
    assert any(m.command == LAND for _, m in hx.rec[uid]["cmd"].msgs)
    assert not any(m.command == LAND for _, m in hx.rec[3 - uid]["cmd"].msgs)       # the other drone is untouched
    assert hx.status[1]["armed"] is False and hx.status[2]["armed"] is False


def test_land_fallback_resends_land_until_auto_land_then_times_out_honestly(h):
    hx = h()
    lg = EvLog()
    hx.node.logger = lg
    hx.node.arm_only = True
    hx.node.hold_s = 2.0
    px = PX4Responder(hx, refuse_disarm={2: 999}, land_works=False)   # LAND is denied too: nothing works
    to_prestream(hx)
    drive(hx, px, int((sc.LAND_FALLBACK_TIMEOUT_S + 40) * 10))
    n = hx.node
    lands = [m for _, m in hx.rec[2]["cmd"].msgs if m.command == LAND]
    assert 2 <= len(lands) <= sc.MAX_LAND_ATTEMPTS
    assert n.finished and n.state == "FAILED" and n.exit_code == 1      # NOT confirmed -> plain failure
    assert hx.status[2]["armed"] is True                                 # and it does not pretend otherwise
    assert not any(k == "DISARMED_AFTER_LAND" for k, _, _ in lg.ev)


def test_refused_disarm_in_abort_before_takeoff_uses_land_fallback(h):
    hx = h()
    lg = EvLog()
    hx.node.logger = lg
    px = PX4Responder(hx, refuse_disarm={1: 99})
    to_prestream(hx)
    drive(hx, px, 60, stop=lambda: hx.node.state == "TAKEOFF")
    hx.node.abort("test: abort while still on the ground")
    for u in hx.node.uavs:
        assert not u.was_airborne
    drive(hx, px, 400)
    assert any(k == "DISARM_REFUSED" for k, d, _ in lg.ev if d == "UAV 1")
    assert any(m.command == LAND for _, m in hx.rec[1]["cmd"].msgs)
    assert hx.status[1]["armed"] is False and hx.node.finished


def test_no_forced_disarm_anywhere_in_the_controller():
    src = open(sc.__file__).read()
    assert "21196" not in src                     # PX4's magic value for forced disarm
    assert 'send_command("disarm", CMD_ARM, 0.0, 0.0)' in src


# ------------------------------------------------------------------ F3 refinement: transient freshness gap is waited out
def test_transient_stale_gap_at_capture_is_waited_out_then_arms(h):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 26, stop=lambda: hx.node.state == "OFFBOARD", landed=True)
    u2 = hx.node.uavs[1]
    for i in range(20):
        CLOCK.t += 0.1
        hx.feed(landed=True)
        if i < 3:
            u2.pos_rx_t = CLOCK.t - 0.3          # 0.3 s gap for 0.3 s, then fresh again
        hx.node.tick()
        px.poll()
        if hx.node.state != "OFFBOARD":
            break
    assert hx.node.state in ("ARMING", "TAKEOFF"), hx.node.state


def test_persistent_stale_at_capture_aborts_after_wait_without_arming(h):
    hx = h()
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 26, stop=lambda: hx.node.state == "OFFBOARD", landed=True)
    u2 = hx.node.uavs[1]
    t_start = CLOCK.t
    for _ in range(40):
        CLOCK.t += 0.1
        hx.feed(landed=True)
        u2.pos_rx_t = CLOCK.t - 0.5
        hx.node.tick()
        px.poll()
        if hx.node.state != "OFFBOARD":
            break
    assert hx.node.state in ("ABORT", "FAILED")
    assert CLOCK.t - t_start >= sc.GROUND_CAPTURE_WAIT_S - 0.15
    assert not any(m.command == ARM and m.param1 > 0.5 for uid in (1, 2) for _, m in hx.rec[uid]["cmd"].msgs)


def test_drift_check_is_always_against_init_reference_during_retries(h):
    hx = h()
    lg = EvLog()
    hx.node.logger = lg
    px = PX4Responder(hx)
    to_prestream(hx)
    drive(hx, px, 26, stop=lambda: hx.node.state == "OFFBOARD", landed=True)
    u1, u2 = hx.node.uavs
    g0 = u1.init_ground_d
    p, v = hx.kin[1]
    for i in range(12):                          # drone 2 stale (capture waits); drone 1 creeps down 0.1 m per tick
        CLOCK.t += 0.1
        hx.set_kin(1, (p[0], p[1], p[2] + 0.1 * (i + 1)), v)
        hx.feed(landed=True)
        u2.pos_rx_t = CLOCK.t - 0.5
        hx.node.tick()
        px.poll()
        assert u1.init_ground_d == g0
        if hx.node.state != "OFFBOARD":
            break
    assert hx.node.state in ("ABORT", "FAILED")      # cumulative drift > 0.5 m vs INIT is caught despite re-captures
    reasons = [d for k, _, d in lg.ev if k == "GROUND_REF_FAILED"]
    assert reasons and "UAV 1" in reasons[0] and "drifted" in reasons[0] and "STALE" not in reasons[0]
    assert not any(m.command == ARM and m.param1 > 0.5 for uid in (1, 2) for _, m in hx.rec[uid]["cmd"].msgs)
