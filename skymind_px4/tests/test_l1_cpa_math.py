"""LEVEL 1 - CPA mathematics (cpa_math.py, production module). Expected values derived by hand in comments."""
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cpa_math import compute_cpa, predict_safe_to_resume  # noqa: E402

Z = (0.0, 0.0, 0.0)


def approx(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_head_on():
    # r=(10,0,0), v=(-3,0,0): t*=-(r.v)/(v.v)=30/9=3.333, d=0, v_close=+3
    r = compute_cpa((10, 0, -3), (0, 0, -3), (-1.5, 0, 0), (1.5, 0, 0), 5.0, 3.5, 0.3)
    assert approx(r.t_cpa, 10 / 3) and approx(r.d_cpa, 0.0) and approx(r.closing_speed, 3.0)
    assert r.is_converging and r.conflict_predicted and r.valid


def test_orthogonal_crossing_exact_hit():
    # p1=(0,5) v1=(1,0); p2=(5,0) v2=(0,1): r=(-5,5), v=(1,-1): t*=10/2=5, d=0
    r = compute_cpa((0, 5, 0), (5, 0, 0), (1, 0, 0), (0, 1, 0), 5.0, 3.5, 0.3)
    assert approx(r.t_cpa, 5.0) and approx(r.d_cpa, 0.0) and r.conflict_predicted
    assert approx(r.closing_speed, math.sqrt(2))   # -(r.v)/|r| = 10/7.071


def test_safe_flyby_no_conflict():
    # parallel opposite lanes 5 m apart: d_cpa = 5 >= 3.5 although closing
    r = compute_cpa((10, 0, 0), (0, 5, 0), (-1.5, 0, 0), (1.5, 0, 0), 5.0, 3.5, 0.3)
    assert r.is_converging and approx(r.d_cpa, 5.0) and not r.conflict_predicted


def test_parallel_same_velocity():
    r = compute_cpa((0, 0, -3), (0, 4, -3), (1.5, 0, 0), (1.5, 0, 0), 5.0, 3.5, 0.3)
    assert approx(r.d_cpa, 4.0) and approx(r.closing_speed, 0.0) and not r.conflict_predicted


def test_diverging_past_cpa():
    r = compute_cpa((6, 6, 0), (4, 4, 0), (1, 1, 0), (-1, -1, 0), 5.0, 3.5, 0.3)
    assert r.t_cpa < 0 and r.closing_speed < 0 and r.t_cpa_clamped == 0.0
    assert approx(r.d_cpa, r.current_distance) and not r.conflict_predicted


def test_close_but_diverging_is_not_a_predicted_conflict():
    r = compute_cpa((0, 0, 0), (2, 0, 0), (-1, 0, 0), (1, 0, 0), 5.0, 3.5, 0.3)
    assert r.inside_threshold and r.closing_speed < 0 and not r.conflict_predicted


def test_close_and_closing_is_a_conflict():
    # already inside 3.5 m and approaching at 1 m/s -> genuine immediate danger must be flagged
    r = compute_cpa((0, 0, 0), (3, 0, 0), (0.5, 0, 0), (-0.5, 0, 0), 5.0, 3.5, 0.3)
    assert r.inside_threshold and r.conflict_predicted


def test_stationary_pair_close():
    # zero relative velocity: separation constant -> not a *predicted* conflict (guard's job), reported inside
    r = compute_cpa((0, 0, -3), (2, 0, -3), Z, Z, 5.0, 3.5, 0.3)
    assert r.valid and approx(r.d_cpa, 2.0) and r.inside_threshold and not r.conflict_predicted
    assert r.t_cpa == 0.0 and r.closing_speed == 0.0


def test_zero_relative_velocity_moving_together():
    r = compute_cpa((0, 0, 0), (1, 0, 0), (2, 1, 0), (2, 1, 0), 5.0, 3.5, 0.3)
    assert not r.conflict_predicted and approx(r.d_cpa, 1.0) and math.isfinite(r.t_cpa)


def test_coincident_positions_numerically_safe():
    r = compute_cpa((1, 1, 1), (1, 1, 1), (1, 0, 0), (0, 0, 0), 5.0, 3.5, 0.3)
    assert r.valid and r.closing_speed == 0.0 and math.isfinite(r.d_cpa)


def test_hover_noise_does_not_trigger():
    # the original false trigger: drones 3 m apart, relative velocity noise 0.15 m/s toward each other
    r = compute_cpa((0, 0, -3), (0, 3, -3), (0, 0.075, 0), (0, -0.075, 0), 5.0, 3.5, 0.3)
    assert r.inside_threshold and not r.is_converging and not r.conflict_predicted


def test_cpa_before_horizon():
    r = compute_cpa((6, 0, 0), (0, 1, 0), (-1, 0, 0), (1, 0, 0), 5.0, 3.5, 0.3)   # t*=3
    assert approx(r.t_cpa, 3.0) and approx(r.t_cpa_clamped, 3.0) and approx(r.d_cpa, 1.0) and r.conflict_predicted


def test_cpa_beyond_horizon_far():
    # t*=500 s; at T=5 s separation still 49.5 m -> no conflict, clamped time = horizon
    r = compute_cpa((50, 0, 0), Z, (-0.1, 0, 0), Z, 5.0, 3.5, 0.0)
    assert approx(r.t_cpa, 500.0) and approx(r.t_cpa_clamped, 5.0) and approx(r.d_cpa, 49.5)
    assert not r.conflict_predicted


def test_cpa_beyond_horizon_but_threshold_crossed_inside_window():
    # 6 m apart closing at 1 m/s, lateral offset 0.5: t*~6 s > T=5, but at 5 s separation ~1.1 m < 3.5
    r = compute_cpa((6, 0.5, 0), Z, (-1, 0, 0), Z, 5.0, 3.5, 0.3)
    assert r.t_cpa > 5.0 and r.t_cpa_clamped == 5.0 and r.d_cpa < 3.5 and r.conflict_predicted


def test_exact_threshold_boundary_is_not_conflict():
    # strict inequality: d_cpa == 3.5 exactly is not a conflict, just below is
    on = compute_cpa((10, 3.5, 0), Z, (-2, 0, 0), Z, 10.0, 3.5, 0.3)
    below = compute_cpa((10, 3.49, 0), Z, (-2, 0, 0), Z, 10.0, 3.5, 0.3)
    assert approx(on.d_cpa, 3.5) and not on.conflict_predicted
    assert below.conflict_predicted


def test_closing_speed_threshold_boundary():
    slow = compute_cpa((3, 0, 0), Z, (-0.29, 0, 0), Z, 5.0, 3.5, 0.3)
    fast = compute_cpa((3, 0, 0), Z, (-0.31, 0, 0), Z, 5.0, 3.5, 0.3)
    assert not slow.conflict_predicted and fast.conflict_predicted


def test_signed_closing_speed_not_relative_speed_magnitude():
    # tangential motion: |v_rel|=2 but closing speed 0
    r = compute_cpa((5, 0, 0), Z, (0, 2, 0), Z, 5.0, 3.5, 0.3)
    assert approx(r.closing_speed, 0.0) and math.hypot(*r.relative_velocity[:2]) == 2.0


def test_vertical_separation_counts():
    # same horizontal track, 4 m vertical offset: 3-D d_cpa = 4 -> no conflict
    r = compute_cpa((10, 0, -3), (0, 0, -7), (-1.5, 0, 0), (1.5, 0, 0), 5.0, 3.5, 0.3)
    assert approx(r.d_cpa, 4.0) and not r.conflict_predicted


@pytest.mark.parametrize("d0", [4.0, 8.0, 15.0, 30.0])
def test_different_initial_distances_head_on(d0):
    r = compute_cpa((d0, 0, 0), Z, (-1.5, 0, 0), (1.5, 0, 0), 5.0, 3.5, 0.3)
    # at 3 m/s closing, reaching < 3.5 m within 5 s requires d0 - 15 < 3.5
    assert r.conflict_predicted == (d0 - 15.0 < 3.5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_inputs_are_invalid_not_safe(bad):
    r = compute_cpa((bad, 0, 0), Z, Z, Z, 5.0, 3.5, 0.3)
    assert not r.valid and not r.conflict_predicted
    r2 = compute_cpa((5, 0, 0), Z, (bad, 0, 0), Z, 5.0, 3.5, 0.3)
    assert not r2.valid
    safe, _ = predict_safe_to_resume((10, 0, 0), Z, (bad, 0, 0), (0, 5, 0))
    assert safe is False


def test_invalid_horizon():
    assert not compute_cpa((5, 0, 0), Z, Z, Z, 0.0).valid


def test_resume_prediction_safe_and_unsafe():
    safe, _ = predict_safe_to_resume((8, 5, -3), (2, 5, -3), (1.5, 0, 0), (2, 10, -3), 1.5, 5.0, 4.5)
    assert safe
    # other drone sits 5 m ahead on the leg the holder would fly -> unsafe
    unsafe, r = predict_safe_to_resume((0, 5, -3), Z[:2] + (-3,), Z, (0, 10, -3), 1.5, 5.0, 4.5)
    assert not unsafe and r.d_cpa < 4.5
