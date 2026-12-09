"""Follow a signed SkyMind receipt: a carrot moves along the approved 4-D path and is sent to PX4 as the setpoint.

The receipt's trajectory is [t_rel, lat, lon, height]. Consecutive points form segments of three kinds:
  * vertical    (same place, different height)   carrot moves at CLIMB / DESCENT speed
  * horizontal  (cruise at the layer height)       carrot moves at the drone's cruise speed (12 m/s)
  * dwell       (same place and height, time gap)  carrot waits (pickup: hover at 3 m while the parcel is attached)
The carrot never gets more than LEAD_H_M / LEAD_V_M ahead of the drone (carrot rule of the controller, report Chapter 6),
so a drone that is slowed (wind, a sidestep, a hold) is never pulled into a dash. While the carrot moves, its velocity is
also sent as feed-forward so PX4 tracks 12 m/s without the position-loop lag.

Pure maths, no ROS: positions are in the shared frame (North, East, height UP).
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .geo import to_ne

CLIMB_MS, DESCENT_MS = 3.0, 2.0
A_CARROT = 1.5                 # m/s^2: carrot speed changes (PX4 MPC_ACC_HOR is 3; half of it keeps tracking tight)
V_CORNER_MIN = 2.5             # m/s: slowest corner speed (a 90 degree turn)
CATCHUP_MS = 1.5               # up to this much faster than cruise while behind the approved schedule (12 + 1.5 < PX4 14)
CATCHUP_MAX_LATE_S = 15.0      # only for small timing errors; a drone later than this is a conformance case for the UTM
                               # (it flies its approved path at normal speed and the UTM / tactical layer handle it)
LEAD_H_M, LEAD_V_M = 18.0, 4.0
ARRIVE_H_M, ARRIVE_V_M = 3.0, 1.0
LAND_HANDOVER_M = 3.0          # final descent: hand over to PX4 Land mode below this height


@dataclass
class Seg:
    kind: str                     # vertical | horizontal | dwell
    a: Tuple[float, float, float]
    b: Tuple[float, float, float]
    dur: float                    # planned duration (s)
    leg: int                      # leg index (0 = to the first stop)
    t0: float = 0.0               # planned start time of the segment (s after the approved departure)
    end_of_leg: bool = False      # reaching b completes the leg (intermediate stop or final landing)
    final: bool = False


def segments(receipt, cruise_ms: float) -> List[Seg]:
    pts = [(r[0], *to_ne(r[1], r[2]), r[3]) for r in receipt["trajectory_t_lat_lon_alt"]]
    segs, leg = [], 0
    hover = 3.0
    for k in range(len(pts) - 1):
        t0, n0, e0, z0 = pts[k]; t1, n1, e1, z1 = pts[k + 1]
        h = math.hypot(n1 - n0, e1 - e0); v = z1 - z0
        if h < 0.05 and abs(v) < 0.05:
            if t1 - t0 < 1.0 and 0 < k < len(pts) - 2:
                continue                 # a rounding artefact of the receipt (no movement, no real wait): not a stop
            kind = "dwell"
        elif h < 0.05:
            kind = "vertical"
        else:
            kind = "horizontal"
        s = Seg(kind, (n0, e0, z0), (n1, e1, z1), t1 - t0, leg, t0=t0)
        nxt_down_to_ground = (k + 2 < len(pts) and abs(pts[k + 2][1] - n1) < 0.05 and abs(pts[k + 2][2] - e1) < 0.05
                              and pts[k + 2][3] < z1 - 0.05)
        if kind == "vertical" and v < 0 and z1 <= hover + 1e-6 and not nxt_down_to_ground:
            s.end_of_leg = True              # reached a stop: pickup hover at 3 m, or the ground at the destination
            s.final = z1 <= 0.05
        segs.append(s)
        if s.end_of_leg:
            leg += 1
    if segs:
        segs[-1].final = True
    return segs


@dataclass
class Follower:
    segs: List[Seg]
    cruise: float
    k: int = 0                    # current segment
    s: float = 0.0                # progress along the segment (m, or s for dwell)
    carrot: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ff: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    events: List[Tuple[str, int]] = field(default_factory=list)
    done: bool = False
    landing: bool = False         # final descent below LAND_HANDOVER_M: switch PX4 to Land
    waiting_arrival: bool = False
    v: float = 0.0                # current carrot speed along a horizontal segment
    late_s: float = 0.0           # how far the carrot is behind the approved schedule (s), when the caller gives the time

    def brake_limit(self, vcap):
        """Highest carrot speed now from which every coming speed limit (corner, stop) can still be met at A_CARROT,
        looking ahead over the chain of horizontal segments (the plan splits straight lines into several points)."""
        allow = vcap; d = 0.0; j = self.k
        while j < len(self.segs) and self.segs[j].kind == "horizontal":
            sg = self.segs[j]
            d += (math.dist(sg.a, sg.b) - (self.s if j == self.k else 0.0))
            ve = self.corner_speed(j)
            allow = min(allow, math.sqrt(ve * ve + 2.0 * A_CARROT * max(0.0, d)))
            if ve < 1e-6 or d > (vcap * vcap) / (2 * A_CARROT) + 50:
                break
            j += 1
        return allow

    def corner_speed(self, k):
        """Speed allowed at the end of horizontal segment k: full speed into a straight continuation, slower for a turn
        (v = cruise * cos(turn)), 0 before a stop/descent."""
        if k + 1 >= len(self.segs) or self.segs[k + 1].kind != "horizontal":
            return 0.0
        a, b = self.segs[k], self.segs[k + 1]
        u = (b.b[0] - b.a[0], b.b[1] - b.a[1]); w = (a.b[0] - a.a[0], a.b[1] - a.a[1])
        nu, nw = math.hypot(*u), math.hypot(*w)
        if nu < 1e-6 or nw < 1e-6:
            return V_CORNER_MIN
        c = (u[0] * w[0] + u[1] * w[1]) / (nu * nw)
        return max(V_CORNER_MIN, self.cruise * c) if c > 0 else V_CORNER_MIN

    def __post_init__(self):
        if self.segs:
            self.carrot = self.segs[0].a
            if self.segs[0].kind == "dwell" and self.segs[0].a[2] < 0.5 and len(self.segs) > 1:
                self.k = 1        # the plan's rotor spin-up allowance on the pad: command the climb at once, PX4's own
                                  # spin-up lag uses up that allowance

    @property
    def seg(self) -> Optional[Seg]:
        return self.segs[self.k] if self.k < len(self.segs) else None

    def step(self, pos: Tuple[float, float, float], dt: float, hold: bool = False, t_rel: Optional[float] = None
             ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """Advance the carrot. pos: drone position (N, E, UP) without tactical offsets removed (the caller passes the
        nominal position = measured - offset). t_rel: seconds since the approved departure (enables catch-up when late).
        Returns (carrot, feed-forward velocity)."""
        sg = self.seg
        if sg is None or hold:
            self.ff = (0.0, 0.0, 0.0)
            if sg is None:
                self.done = True
            return self.carrot, self.ff
        if sg.kind == "dwell":
            self.ff = (0.0, 0.0, 0.0)
            self.s += dt
            if self.s >= sg.dur:
                self._next()
            return self.carrot, self.ff
        a, b = sg.a, sg.b
        L = math.dist(a, b)
        if t_rel is not None:
            self.late_s = t_rel - (sg.t0 + (self.s / L if L > 1e-9 else 1.0) * sg.dur)
        if sg.kind == "horizontal":
            small = t_rel is not None and 0.5 < self.late_s < CATCHUP_MAX_LATE_S
            vcap = self.cruise + (min(CATCHUP_MS, 0.5 * self.late_s) if small else 0.0)
            allow = self.brake_limit(vcap)
            self.v = min(allow, self.v + A_CARROT * dt) if self.v < allow else allow
            speed = max(self.v, 0.5)
        else:
            speed = CLIMB_MS if b[2] > a[2] else DESCENT_MS
        lead_h = math.hypot(self.carrot[0] - pos[0], self.carrot[1] - pos[1])
        lead_v = abs(self.carrot[2] - pos[2])
        limited = lead_h > LEAD_H_M or lead_v > LEAD_V_M
        if not limited and self.s < L:
            s_new = self.s + speed * dt
            nxt = self.segs[self.k + 1] if self.k + 1 < len(self.segs) else None
            if sg.kind == "horizontal" and nxt is not None and nxt.kind == "horizontal" and s_new >= L:
                # a bend in the cruise line: the carrot flows straight on into the next segment (it used to stop at the
                # vertex until the drone caught up, which braked the drone at every small bend - measured 2026-12-08)
                over = s_new - L
                self._next()
                self.s = min(over, math.dist(nxt.a, nxt.b))
                return self.step(pos, 0.0, hold, t_rel)
            self.s = min(L, s_new)
        f = self.s / L if L > 1e-9 else 1.0
        self.carrot = tuple(a[i] + (b[i] - a[i]) * f for i in range(3))
        u = tuple((b[i] - a[i]) / L for i in range(3)) if L > 1e-9 else (0.0, 0.0, 0.0)
        self.ff = tuple(u[i] * speed for i in range(3)) if (not limited and self.s < L) else (0.0, 0.0, 0.0)
        if sg.final and sg.kind == "vertical" and self.carrot[2] <= LAND_HANDOVER_M:
            self.carrot = (b[0], b[1], LAND_HANDOVER_M)
            if pos[2] <= LAND_HANDOVER_M + 0.7 and math.hypot(pos[0] - b[0], pos[1] - b[1]) < ARRIVE_H_M:
                self.landing = True
            return self.carrot, (0.0, 0.0, 0.0)
        if self.s >= L:
            arrived = math.hypot(pos[0] - b[0], pos[1] - b[1]) < (ARRIVE_H_M if sg.end_of_leg or sg.kind == "vertical" else 25.0) \
                and abs(pos[2] - b[2]) < (ARRIVE_V_M if sg.end_of_leg else 3.0)
            if sg.kind == "horizontal" and self.k + 1 < len(self.segs) and self.segs[self.k + 1].kind == "horizontal":
                arrived = math.hypot(pos[0] - b[0], pos[1] - b[1]) < 6.0          # corner: turn when the drone is there
            if arrived:
                if sg.end_of_leg:
                    self.events.append(("leg_done", sg.leg))
                self._next()
        return self.carrot, self.ff

    def _next(self):
        prev = self.seg
        self.k += 1; self.s = 0.0
        if not (prev and prev.kind == "horizontal" and self.seg and self.seg.kind == "horizontal"):
            self.v = 0.0
        if self.k >= len(self.segs):
            self.done = True
        else:
            self.carrot = self.segs[self.k].a if self.segs[self.k].kind != "dwell" else self.carrot
