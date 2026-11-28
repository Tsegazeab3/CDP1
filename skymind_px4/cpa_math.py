#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SkyMind - Predictive Closest Point of Approach (CPA) module.

Pure functions, no ROS dependencies. All vectors are 3-D (North, East, Down) in ONE shared frame,
metres and metres/second.

    r      = p1 - p2                      relative position
    v      = v1 - v2                      relative velocity
    t*     = -(r . v) / (v . v)           unconstrained time of closest approach
    t_c    = clamp(t*, 0, T)              restricted to the prediction window [0, T]
    d_cpa  = || r + v t_c ||              minimum predicted separation inside the window
    v_cl   = -(r . v) / ||r||             signed radial closing speed (+ approaching, - separating)

Conflict semantics (revised 2026-11-26, see skymind_recovery/DECISIONS.md DEC-006)
    A *predicted* conflict requires BOTH
        (a) the drones are genuinely approaching:  v_cl > v_close_min, and
        (b) the separation inside the window falls below the threshold:  d_cpa < cpa_distance_m.
    Because the window minimum d_cpa is evaluated at the clamped time, (b) also covers
        * drones already inside the threshold and still closing (d_cpa <= current distance), and
        * slow approaches whose analytical CPA lies beyond the horizon but which cross the
          threshold before T (the previous implementation missed this case).
    Drones that are close but stationary relative to each other, or separating, are NOT a predicted
    conflict: their separation cannot shrink under the constant-velocity model. Static proximity is
    the job of the reactive separation guard (HARD_SEP / CRITICAL_SEP in skymind_controller.py),
    which is unaffected by this module. `inside_threshold` is reported separately for logging.

Validity
    Non-finite inputs never produce a silent "no conflict": the result has valid=False and the caller
    must treat the prediction as unavailable (the controller then refuses to release a hold).

Model limitation
    Constant relative velocity over the window. Turns at waypoints, braking and controller lag are
    not modelled; the prediction is a short-horizon approximation, not a trajectory forecast.
"""

import math
from dataclasses import dataclass
from typing import Tuple

Vec3 = Tuple[float, float, float]

V_SQ_EPS = 1e-4          # (m/s)^2: |v_rel| below 1 cm/s is treated as zero relative velocity
R_EPS = 1e-6             # m: coincident positions


@dataclass(frozen=True)
class CPAResult:
    current_distance: float
    relative_velocity: Vec3
    closing_speed: float          # signed: + converging, - diverging (m/s)
    t_cpa: float                  # unconstrained analytical time of CPA (s); 0 when v_rel ~ 0
    t_cpa_clamped: float          # clamped to [0, horizon]
    d_cpa: float                  # minimum predicted separation over [0, horizon]
    is_converging: bool           # closing_speed > v_close_min
    conflict_predicted: bool      # is_converging and d_cpa < threshold
    inside_threshold: bool = False  # current_distance < threshold (informational)
    valid: bool = True            # False if any input was non-finite


def norm3(vec: Vec3) -> float:
    return math.sqrt(vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2])


def dot3(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _finite(*vecs) -> bool:
    return all(math.isfinite(c) for vec in vecs for c in vec)


def compute_cpa(
    p1: Vec3,
    p2: Vec3,
    v1: Vec3,
    v2: Vec3,
    horizon_s: float = 5.0,
    cpa_distance_m: float = 3.5,
    v_close_min_ms: float = 0.10,
) -> CPAResult:
    """Closest Point of Approach between drone 1 and drone 2 (see module docstring)."""
    if not _finite(p1, p2, v1, v2) or not (horizon_s > 0.0):
        nan = float("nan")
        return CPAResult(nan, (nan, nan, nan), nan, nan, nan, nan, False, False, False, valid=False)

    rx, ry, rz = p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]
    vx, vy, vz = v1[0] - v2[0], v1[1] - v2[1], v1[2] - v2[2]
    dist = math.sqrt(rx * rx + ry * ry + rz * rz)
    v_sq = vx * vx + vy * vy + vz * vz
    rv = rx * vx + ry * vy + rz * vz
    inside = dist < cpa_distance_m

    closing = -rv / dist if dist > R_EPS else 0.0

    if v_sq < V_SQ_EPS:
        # No relative motion: separation is constant over the window.
        return CPAResult(dist, (vx, vy, vz), closing, 0.0, 0.0, dist, False, False, inside)

    t_cpa = -rv / v_sq
    t_c = min(max(t_cpa, 0.0), horizon_s)
    cx, cy, cz = rx + vx * t_c, ry + vy * t_c, rz + vz * t_c
    d_cpa = math.sqrt(cx * cx + cy * cy + cz * cz)

    converging = closing > v_close_min_ms          # implies r.v < 0, hence t_cpa > 0
    conflict = converging and d_cpa < cpa_distance_m
    return CPAResult(dist, (vx, vy, vz), closing, t_cpa, t_c, d_cpa, converging, conflict, inside)


def predict_safe_to_resume(
    p1: Vec3,
    p2: Vec3,
    v1: Vec3,
    next_waypoint: Vec3,
    cruise_speed_ms: float = 1.5,
    horizon_s: float = 5.0,
    safe_distance_m: float = 4.5,
) -> Tuple[bool, CPAResult]:
    """
    Would it be safe for the HOLDING drone (p2) to resume toward next_waypoint at cruise speed while the
    other drone (p1, v1) keeps its current velocity?  Safe iff the current separation AND the minimum
    predicted separation over the window are both >= safe_distance_m. Invalid input -> not safe.
    """
    if not _finite(p1, p2, v1, next_waypoint):
        return False, compute_cpa(p1, p2, v1, (0.0, 0.0, 0.0), horizon_s, safe_distance_m)
    d = (next_waypoint[0] - p2[0], next_waypoint[1] - p2[1], next_waypoint[2] - p2[2])
    L = norm3(d)
    v2 = (0.0, 0.0, 0.0) if L < 1e-4 else tuple(c / L * cruise_speed_ms for c in d)
    res = compute_cpa(p1, p2, v1, v2, horizon_s, safe_distance_m)
    return (res.valid and res.current_distance >= safe_distance_m and res.d_cpa >= safe_distance_m), res
