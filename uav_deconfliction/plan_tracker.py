"""Plan tracker: turns a drone's strategic 4D plan into a velocity setpoint.

Sits between the strategic plan and the tactical layer. Every physics step it
reads the planned state slightly ahead in time and returns the preferred
velocity = planned velocity (feed-forward) + a correction toward the planned
position. ORCA may then change that velocity; the physics follows the result.

Waypoints are tuples (t, x, y, z, vx, vy, vz) in NED, sampled every `dt`.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

Vec3 = Tuple[float, float, float]

# Position error -> velocity correction (1/s).
KP_HORIZONTAL = 1.2
KP_VERTICAL = 1.5


def interpolate(waypoints: Sequence[tuple], dt: float, t: float) -> Tuple[Vec3, Vec3]:
    """Planned (position, velocity) at time t: linear between samples, held after the last."""
    u = max(0.0, t) / dt
    k0 = min(int(u), len(waypoints) - 1)
    k1 = min(k0 + 1, len(waypoints) - 1)
    f = u - int(u) if k1 > k0 else 0.0
    a, b = waypoints[k0], waypoints[k1]
    s = [(1.0 - f) * a[i] + f * b[i] for i in range(1, 7)]
    return (s[0], s[1], s[2]), (s[3], s[4], s[5])


def track(
    waypoints: Sequence[tuple],
    dt: float,
    sim_time: float,
    position: Vec3,
    max_speed: float,
    max_vertical_speed: float,
    response_lag_s: float,
) -> Tuple[Vec3, Vec3]:
    """Target position and preferred velocity for one drone, within its limits.

    Aims at where the plan will be one autopilot response lag from now, so the
    command arrives when the drone actually responds.
    """
    (tx, ty, tz), (vx, vy, vz) = interpolate(waypoints, dt, sim_time + response_lag_s)
    x, y, z = position
    cx = vx + KP_HORIZONTAL * (tx - x)
    cy = vy + KP_HORIZONTAL * (ty - y)
    cz = max(-max_vertical_speed, min(max_vertical_speed, vz + KP_VERTICAL * (tz - z)))
    speed = math.hypot(cx, cy)
    if speed > max_speed:
        cx, cy = cx * max_speed / speed, cy * max_speed / speed
    return (tx, ty, tz), (cx, cy, cz)
