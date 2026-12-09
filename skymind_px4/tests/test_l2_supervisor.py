"""
LEVEL 2 - CPA supervisor, coordination layers and safety logic of the PRODUCTION SkyMindController.
Each test builds a real controller node (tests/fixture.py), puts it in ROUTE through production code
(_finish_init: frames, routes, route analysis) and injects telemetry. No DDS traffic, simulated clock.
"""
import pytest

from fixture import ALT, CLOCK, Harness, sc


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


def pin(hx, u, pos, vel=(0.0, 0.0, 0.0)):
    """Fixture drones do not move by themselves; a drone that must stay somewhere without tripping its own (correct)
    stall detector is given that point as its finished-route hover point."""
    hx.set_kin(u.id, pos, vel)
    u.route_done = True
    u.hold_point = tuple(pos)


def converge(hx, t_to_cross=4.0):
    """Both drones flying at 1.5 m/s toward the crossing X, arriving at the same time -> genuine conflict."""
    X = sc.INTERSECTION_NE
    for u in hx.node.uavs:
        s = sc.NOMINAL_START_NE[u.id]
        dn, de = X[0] - s[0], X[1] - s[1]
        L = (dn * dn + de * de) ** 0.5
        k = 1.5 / L
        hx.set_kin(u.id, (X[0] - dn * k * t_to_cross, X[1] - de * k * t_to_cross, ALT), (dn * k, de * k, 0.0))


# ------------------------------------------------------------------ detection / no detection
def test_supervisor_is_called_by_route_state_and_holds_low_priority(h):
    hx = h(coordination="cpa", priority=1).to_route()
    converge(hx)
    hx.advance()                        # one real tick through tick() -> _st_route -> _cpa_supervisor
    u1, u2 = hx.node.uavs
    assert hx.node.last_cpa_res is not None and hx.node.last_cpa_res.conflict_predicted
    assert u2.cpa_holding and u2.coord == "CPA HOLD" and not u1.cpa_holding
    assert hx.node.cpa_trips == 1


def test_priority_2_makes_drone_1_yield(h):
    hx = h(coordination="cpa", priority=2).to_route()
    converge(hx)
    hx.advance()
    u1, u2 = hx.node.uavs
    assert u1.cpa_holding and not u2.cpa_holding


def test_no_conflict_far_apart(h):
    hx = h(coordination="cpa").to_route()
    hx.set_kin(1, (0, 0, ALT), (1.5, 0, 0))
    hx.set_kin(2, (0, 10, ALT), (1.5, 0, 0))     # parallel, 10 m apart
    hx.advance(ticks=20)
    assert not any(u.cpa_holding for u in hx.node.uavs) and hx.node.cpa_trips == 0


def test_stationary_close_pair_no_cpa_hold(h):
    hx = h(coordination="cpa").to_route()
    hx.set_kin(1, (0, 0, ALT))
    hx.set_kin(2, (0, 3.0, ALT))                 # 3 m apart hovering: the original false-trigger geometry
    hx.advance(ticks=20)
    assert hx.node.cpa_trips == 0 and hx.node.last_cpa_res.inside_threshold


def test_close_diverging_pair_no_hold(h):
    hx = h(coordination="cpa").to_route()
    hx.set_kin(1, (0, 0, ALT), (0, -1.0, 0))
    hx.set_kin(2, (0, 3.0, ALT), (0, 1.0, 0))
    hx.advance(ticks=5)
    assert hx.node.cpa_trips == 0


def test_shadow_and_baseline_never_hold(h):
    for kw in (dict(coordination="none"), dict(coordination="cpa")):
        hx = h(**kw).to_route()
        if kw["coordination"] == "cpa":
            hx.node.cpa_shadow = True
        converge(hx)
        hx.advance(ticks=3)
        assert hx.node.last_cpa_res.conflict_predicted
        assert not any(u.cpa_holding for u in hx.node.uavs)


# ------------------------------------------------------------------ hold behaviour
def test_hold_freezes_route_progress_and_streams_setpoints(h):
    hx = h(coordination="cpa").to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    hp = low.cpa_hold_point
    wp_before = low.wp_idx
    # hold the low drone EXACTLY on its next waypoint: progression must still not advance while held.
    # high hovers 3 m away -> release impossible (sep < 4.5 m)
    wp = low.route[low.wp_idx].pos
    hx.set_kin(low.id, wp)
    pin(hx, high, (wp[0] + 3.0, wp[1], wp[2]))
    n_sp = len(hx.rec[low.id]["sp"].msgs)
    hx.advance(ticks=30)
    assert low.cpa_holding and low.wp_idx == wp_before
    assert low.target == hp
    new = hx.rec[low.id]["sp"].msgs[n_sp:]
    assert len(new) == 30                                       # one setpoint per 10 Hz tick, no gap
    assert len(hx.rec[low.id]["mode"].msgs) >= n_sp + 30        # Offboard heartbeat continues
    # Setpoints lead the vehicle back toward the hold point, limited to CARROT_MAX_LEAD_M ahead of it
    # (the drone was displaced to its waypoint, 3+ m from the hold point, by this test).
    import math
    o = hx.origin[low.id]
    last = new[-1][1].position
    sp = (last[0] + o[0], last[1] + o[1])
    pos = low.shared_pos
    d_pos_hp = math.hypot(pos[0] - hp[0], pos[1] - hp[1])
    assert abs(math.hypot(sp[0] - pos[0], sp[1] - pos[1]) - min(sc.CARROT_MAX_LEAD_M, d_pos_hp)) < 0.05
    assert abs(math.hypot(sp[0] - hp[0], sp[1] - hp[1]) - max(0.0, d_pos_hp - sc.CARROT_MAX_LEAD_M)) < 0.05


def test_high_priority_drone_keeps_progressing(h):
    hx = h(coordination="cpa").to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    before = high.wp_idx
    hx.set_kin(high.id, high.route[high.wp_idx].pos)            # high arrives at its current waypoint
    hx.advance(ticks=5)
    assert high.wp_idx == before + 1 and not high.cpa_holding and low.cpa_holding


def test_leg_timer_and_stall_detector_do_not_abort_an_authorised_hold(h):
    hx = h(coordination="cpa").to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    p = low.cpa_hold_point
    hx.set_kin(low.id, p)
    pin(hx, high, (p[0] + 3.0, p[1], p[2]))   # unresolved conflict geometry: 3 m away
    hx.advance(ticks=700)                # 70 s > LEG_TIMEOUT_S (60) and > STALL_S (8), < CPA_MAX_HOLD_S (90)
    assert hx.node.state == "ROUTE" and low.cpa_holding


def test_unresolvable_hold_aborts_after_max_hold(h):
    hx = h(coordination="cpa").to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    # high drone loiters 3 m away creeping toward the holder: release is never safe
    hx.set_kin(low.id, low.cpa_hold_point)
    p = low.cpa_hold_point
    pin(hx, high, (p[0] + 3.0, p[1], p[2]))
    hx.advance(ticks=int((sc.CPA_MAX_HOLD_S + 2) * 10))
    assert hx.node.state == "ABORT"


# ------------------------------------------------------------------ release behaviour
def release_setup(h, **kw):
    hx = h(coordination="cpa", **kw).to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    hp = low.cpa_hold_point
    hx.set_kin(low.id, hp)
    return hx, low, high, hp


def test_release_requires_debounce(h):
    hx, low, high, hp = release_setup(h)
    # high drone well past the crossing, moving away (pos beyond X along its route, velocity away)
    far = high.route[-1].pos
    hx.set_kin(high.id, far, (1.0, 0.2, 0))
    hx.advance()                                      # conditions met -> debounce starts
    t_clear = hx.node.cpa_clear_since
    assert t_clear is not None and low.cpa_holding
    hx.advance(ticks=18)                              # 1.9 s
    assert low.cpa_holding
    hx.advance(ticks=3)                               # > 2.0 s
    assert not low.cpa_holding and low.coord == "PROCEEDING"


def test_release_timer_resets_when_conditions_lost(h):
    hx, low, high, hp = release_setup(h)
    far = high.route[-1].pos
    hx.set_kin(high.id, far, (1.0, 0.2, 0))
    hx.advance(ticks=10)
    # high turns back toward the holder for one tick: closing -> timer must reset
    hx.set_kin(high.id, far, (-(far[0] - hp[0]) / 5, -(far[1] - hp[1]) / 5, 0))
    hx.advance()
    assert hx.node.cpa_clear_since is None and low.cpa_holding
    hx.set_kin(high.id, far, (1.0, 0.2, 0))
    hx.advance(ticks=15)
    assert low.cpa_holding                            # only 1.5 s since conditions returned


def test_no_release_while_closing_even_if_far(h):
    hx, low, high, hp = release_setup(h)
    pin(hx, high, (hp[0] + 8, hp[1], hp[2]), (-0.5, 0, 0))     # 8 m away but closing at 0.5 m/s
    hx.advance(ticks=40)
    assert low.cpa_holding


def test_no_release_if_resuming_would_conflict(h):
    hx, low, high, hp = release_setup(h)
    nxt = low.route[low.wp_idx].pos
    dn, de = nxt[0] - hp[0], nxt[1] - hp[1]
    L = (dn * dn + de * de) ** 0.5
    # high hovers 5 m ahead on the very leg the holder would fly: sep 5 m >= 4.5, not closing, but unsafe
    pin(hx, high, (hp[0] + dn / L * 5, hp[1] + de / L * 5, hp[2]))
    hx.advance(ticks=40)
    assert low.cpa_holding


def test_no_release_with_stale_telemetry(h):
    hx, low, high, hp = release_setup(h)
    hx.set_kin(high.id, high.route[-1].pos, (1.0, 0.2, 0))
    hx.advance(ticks=10)
    assert hx.node.cpa_clear_since is not None
    # high drone telemetry stops for 1.5 s: supervisor must not release, controller must abort (monitor)
    for _ in range(15):
        CLOCK.t += 0.1
        hx.feed(uid=low.id)
        hx.node.tick()
        if hx.node.state != "ROUTE":
            break
    assert hx.node.state == "ABORT"
    assert low.cpa_holding                      # never released


def test_invalid_velocity_blocks_release_then_aborts(h):
    hx, low, high, hp = release_setup(h)
    hx.set_kin(high.id, high.route[-1].pos, (1.0, 0.2, 0))
    hx.vel_valid[high.id] = False
    hx.advance(ticks=5)
    assert low.cpa_holding and hx.node.last_cpa_res is not None and not hx.node.last_cpa_res.valid
    assert hx.node.cpa_clear_since is None
    hx.advance(ticks=10)
    assert hx.node.state == "ABORT"


def test_repeated_alert_after_release(h):
    hx, low, high, hp = release_setup(h)
    hx.set_kin(high.id, high.route[-1].pos, (1.0, 0.2, 0))
    hx.advance(ticks=25)
    assert not low.cpa_holding
    converge(hx)                                # a new conflict develops
    hx.advance()
    assert low.cpa_holding and hx.node.cpa_trips == 2


# ------------------------------------------------------------------ layer authority / interactions
def test_guard_overrides_cpa_target_and_baseline_guard_only_records(h):
    hx = h(coordination="cpa").to_route()
    low, high = hx.low_high()
    hx.set_kin(high.id, (5, 5, ALT))
    hx.set_kin(low.id, (5, 6.4, ALT))           # 1.4 m < HARD_SEP 1.6, stationary: no CPA conflict
    hx.advance()
    assert hx.node.guard_active and low.coord == "FROZEN (separation guard)" and low.freeze_point is not None
    hb = h(coordination="none").to_route()
    lo2, hi2 = hb.low_high()
    hb.set_kin(hi2.id, (5, 5, ALT))
    hb.set_kin(lo2.id, (5, 6.4, ALT))
    hb.advance()
    assert hb.node.guard_would_trip == 1 and lo2.freeze_point is None and hb.node.state == "ROUTE"


def test_critical_separation_aborts_in_every_mode(h):
    for mode in ("full", "cpa", "none"):
        hx = h(coordination=mode).to_route()
        hx.set_kin(1, (5, 5, ALT))
        hx.set_kin(2, (5, 5.8, ALT))            # 0.8 m
        hx.advance()
        assert hx.node.state == "ABORT", mode


def test_full_mode_gate_and_cpa_restrain_same_drone(h):
    hx = h(coordination="full").to_route()
    converge(hx)
    hx.advance()
    low, high = hx.low_high()
    # Both layers act only on the low-priority drone, so they cannot issue contradictory commands to the pair.
    assert not high.cpa_holding and high.coord != "WAITING"
    assert low.cpa_holding or low.coord == "WAITING"
    # while CPA holds, the gate is not consulted (route_step returns early) -> target stays the hold point
    if low.cpa_holding:
        assert low.target == low.cpa_hold_point


def test_gate_disabled_in_cpa_mode(h):
    hx = h(coordination="cpa").to_route()
    hx.set_kin(1, (0, 0, ALT))
    hx.set_kin(2, (0, 10, ALT))
    hx.advance(ticks=3)
    assert all(u.coord != "WAITING" for u in hx.node.uavs)


# ------------------------------------------------------------------ status / start-up / authorisation
def test_unexpected_mode_change_aborts(h):
    hx = h(coordination="cpa").to_route()
    hx.status[2]["nav"] = 4                     # AUTO_LOITER: PX4 left Offboard
    hx.advance()
    assert hx.node.state == "ABORT"


def test_unexpected_disarm_aborts(h):
    hx = h(coordination="cpa").to_route()
    hx.status[1]["armed"] = False
    hx.advance()
    assert hx.node.state == "ABORT"


def run_init(hx, ticks=40):
    for _ in range(ticks):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
        if hx.node.finished or hx.node.state not in ("INIT",):
            break


def test_without_authorize_only_preflight_nothing_armed(h):
    hx = h(authorize=False)
    run_init(hx)
    assert hx.node.state == "PREFLIGHT_OK" and hx.node.finished and hx.node.exit_code == 0
    assert all(not hx.rec[i]["cmd"].msgs and not hx.rec[i]["sp"].msgs for i in (1, 2))


def test_wrong_token_cancels_nothing_armed(h):
    hx = h()
    hx.auth_line = "yes\n"
    run_init(hx)
    assert hx.node.state == "AWAIT_AUTH"
    CLOCK.t += 0.1
    hx.feed()
    hx.node.tick()
    assert hx.node.state == "CANCELLED" and all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_no_operator_input_times_out(h):
    hx = h()
    hx.auth_line = None
    run_init(hx)
    for _ in range(int(sc.AUTH_TIMEOUT_S * 10) + 5):
        CLOCK.t += 0.1
        hx.feed()
        hx.node.tick()
    assert hx.node.state == "CANCELLED" and all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_authorize_requires_tty(h):
    hx = h()
    hx.node._stdin_is_tty = lambda: False
    run_init(hx)
    assert hx.node.state == "FAILED" and all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_correct_token_starts_prestream_but_does_not_arm_yet(h):
    hx = h()
    run_init(hx)
    CLOCK.t += 0.1
    hx.feed()
    hx.node.tick()
    assert hx.node.state == "PRESTREAM" and hx.node.streaming
    assert all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_frame_contradiction_refuses_to_fly(h):
    # Drone 2 actually spawned at N=3,E=0 (current ~/run_drones.sh "0,3") while scenario expects E=10
    hx = h(spawn2=(3.0, 0.0))
    run_init(hx)
    assert hx.node.state == "FAILED" and all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_legacy_scenario_rejects_current_run_drones_spawn(h):
    hx = h(scenario="legacy", spawn2=(3.0, 0.0))
    run_init(hx)
    assert hx.node.state == "FAILED"


def test_correct_spawn_frame_offset_is_measured_geodetically(h):
    hx = h(spawn2=(0.0, 10.0))
    run_init(hx)
    u2 = hx.node.uavs[1]
    assert abs(u2.off_n - 0.0) < 0.05 and abs(u2.off_e - 10.0) < 0.05
    assert abs(u2.start_e - 10.0) < 0.05


def test_not_landed_at_start_refuses(h):
    hx = h()
    for _ in range(40):
        CLOCK.t += 0.1
        hx.feed(landed=False)
        hx.node.tick()
        if hx.node.finished:
            break
    assert hx.node.state == "FAILED" and all(not hx.rec[i]["cmd"].msgs for i in (1, 2))


def test_mistyped_cli_flag_is_rejected():
    with pytest.raises(SystemExit):
        sc.parse_args(["--coordinaton", "none"])
    a = sc.parse_args(["--coordination", "none", "--ros-args", "-r", "__node:=x"])
    assert a.coordination == "none" and a.authorize is False      # default: NOT authorised
