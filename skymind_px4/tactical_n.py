"""
SkyMind horizontal tactical layer for N drones (route-independent, same altitude) - pure functions, no ROS.

Generalises the tested 2-drone rule in skymind_controller._tactical_supervisor to every PAIR of drones:
  * conflict predicted for a pair (CPA within the horizon, miss < trigger, closing)  -> the pair opens sideways,
    PERPENDICULAR to its relative velocity (sign widens the predicted miss; fixed handedness on a collision course);
  * a pair is released when the drones AND their nominal (offset-free) positions are >= release distance apart and
    diverging, continuously for the release delay;
  * each drone's displacement goal = the SUM of its active pairs' contributions, capped at MAX_OFFSET_M; the
    displacement moves toward the goal at the apply rate (growing) or the return rate (shrinking).
Emergency priority: the emergency drone's contribution is 0 and its partner's is doubled (unequal effort).
With N = 2 this reproduces the 2-drone layer (one pair, same geometry rules).
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cpa_math import compute_cpa

HORIZON_S, TRIGGER_M, V_CLOSE_MIN = 6.0, 4.5, 0.30   # N > 2 (27 Nov): earlier trigger; x6 hexagon SIL worst 1.96 -> 2.91 m,
# other geometries equal or better (reports/tactical_n_params.log). The 2-drone layer keeps 5 s / 3.5 m.
OFFSET_M, APPLY_RATE, RETURN_RATE = 2.5, 1.2, 0.6
MISS_MIN_M, RELEASE_M, RELEASE_DELAY_S = 0.5, 5.0, 1.0
MAX_OFFSET_M = 4.0
# RIGHT-HAND RULE (27 Nov, after a PX4 repeat failed): every pair opens so that each drone moves to the RIGHT of its motion
# relative to the other (like ships, COLREGs rule 14). The old rule ("widen the predicted miss") depends on the sign of a
# near-zero miss on symmetric courses, so noise picked different directions per pair and run, and the summed sidesteps of
# drones 3/4 pushed them together (0.32 m truth). A fixed handedness is consistent across all pairs.
RIGHT_HAND = True


@dataclass
class Pair:
    active: bool = False
    dir: Tuple[float, float] = (0.0, 0.0)       # unit vector: drone j moves +dir, drone i moves -dir
    clear_since: Optional[float] = None
    trips: int = 0


@dataclass
class Drone:
    id: int
    pos: Tuple[float, float, float]             # shared NED
    vel: Tuple[float, float, float]
    nominal: Tuple[float, float]                # offset-free route position (N, E)
    valid: bool = True


@dataclass
class TacticalN:
    pairs: Dict[Tuple[int, int], Pair] = field(default_factory=dict)
    offsets: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    emergency: Optional[int] = None
    trips: int = 0

    def step(self, drones: List[Drone], now: float, dt: float) -> List[Tuple[str, str]]:
        """Updates pair states and drone offsets. Returns events [(kind, text)]."""
        ev = []
        ids = [d.id for d in drones]
        by = {d.id: d for d in drones}
        for i in ids:
            self.offsets.setdefault(i, (0.0, 0.0))
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                pr = self.pairs.setdefault((i, j), Pair())
                di, dj = by[i], by[j]
                if not (di.valid and dj.valid):
                    pr.clear_since = None
                    continue
                res = compute_cpa(p1=di.pos, p2=dj.pos, v1=di.vel, v2=dj.vel, horizon_s=HORIZON_S,
                                  cpa_distance_m=TRIGGER_M, v_close_min_ms=V_CLOSE_MIN)
                if not res.valid:
                    pr.clear_since = None
                    continue
                hd = math.hypot(dj.pos[0] - di.pos[0], dj.pos[1] - di.pos[1])
                if res.conflict_predicted and not pr.active:
                    rn, re_ = dj.vel[0] - di.vel[0], dj.vel[1] - di.vel[1]
                    r = math.hypot(rn, re_)
                    if r < 1e-6:
                        mn, me, m = dj.pos[0] - di.pos[0], dj.pos[1] - di.pos[1], max(hd, 1e-6)
                    else:
                        mn, me, m = -re_, rn, r
                        t = max(res.t_cpa, 0.0)
                        xn = (dj.pos[0] + dj.vel[0] * t) - (di.pos[0] + di.vel[0] * t)
                        xe = (dj.pos[1] + dj.vel[1] * t) - (di.pos[1] + di.vel[1] * t)
                        if not RIGHT_HAND and math.hypot(xn, xe) >= MISS_MIN_M and (xn * mn + xe * me) < 0.0:
                            mn, me = -mn, -me
                    pr.active, pr.dir, pr.clear_since = True, (mn / m, me / m), None
                    pr.trips += 1; self.trips += 1
                    ev.append(("TAC_AVOID", f"UAV {i}/UAV {j}: sep={res.current_distance:.2f}m d_cpa={res.d_cpa:.2f}m "
                                            f"in {res.t_cpa:.1f}s -> open sideways ({pr.dir[0]:+.2f}N,{pr.dir[1]:+.2f}E)"))
                elif pr.active:
                    ni, nj = di.nominal, dj.nominal
                    nd = math.hypot(nj[0] - ni[0], nj[1] - ni[1])
                    clear = hd >= RELEASE_M and nd >= RELEASE_M and res.closing_speed < 0.0 and not res.conflict_predicted
                    if not clear:
                        pr.clear_since = None
                    elif pr.clear_since is None:
                        pr.clear_since = now
                    elif now - pr.clear_since >= RELEASE_DELAY_S:
                        pr.active, pr.clear_since = False, None
                        ev.append(("TAC_RESOLVED", f"UAV {i}/UAV {j}: sep={hd:.2f}m, diverging - pair released"))
        goals = {i: [0.0, 0.0] for i in ids}
        for (i, j), pr in self.pairs.items():
            if not pr.active or i not in goals or j not in goals:
                continue
            wi, wj = 1.0, 1.0
            if self.emergency == i:
                wi, wj = 0.0, 2.0
            elif self.emergency == j:
                wi, wj = 2.0, 0.0
            goals[i][0] -= wi * pr.dir[0] * OFFSET_M; goals[i][1] -= wi * pr.dir[1] * OFFSET_M
            goals[j][0] += wj * pr.dir[0] * OFFSET_M; goals[j][1] += wj * pr.dir[1] * OFFSET_M
        for i in ids:
            g = goals[i]
            L = math.hypot(*g)
            if L > MAX_OFFSET_M:
                g = [g[0] * MAX_OFFSET_M / L, g[1] * MAX_OFFSET_M / L]
            on, oe = self.offsets[i]
            dn, de = g[0] - on, g[1] - oe
            d = math.hypot(dn, de)
            rate = APPLY_RATE if math.hypot(*g) >= math.hypot(on, oe) - 1e-9 else RETURN_RATE
            s = rate * dt
            self.offsets[i] = (g[0], g[1]) if d <= s else (on + dn * s / d, oe + de * s / d)
        return ev

    def any_active(self) -> bool:
        return any(p.active for p in self.pairs.values())

    def idle(self) -> bool:
        return not self.any_active() and all(math.hypot(*o) < 1e-6 for o in self.offsets.values())


# ---------------------------------------------------------------------------------------------------------------------
# EXPERIMENTAL / NEGATIVE RESULT (27 Nov): unstable on the PX4-like x500 in this offset-integral form (setpoint vs
# vehicle-velocity lag -> offsets run away; random 4-8 drone crossings worse than the pairwise layer). Not used in flight.
# ORCA variant for N drones (uses the CDP1 group's Python-RVO2). Each drone's preferred velocity = its PLANNED velocity
# plus a capped pull back toward its route (-k * offset); ORCA returns a collision-free velocity; the displacement is the
# integral of (ORCA velocity - planned velocity). The return to the route is therefore itself collision-checked.
ORCA_SEP_M, ORCA_T_S, ORCA_PULL_K, ORCA_PULL_MAX, ORCA_VMAX = 3.0, 4.0, 0.5, 0.6, 3.0


@dataclass
class OrcaN:
    offsets: Dict[int, Tuple[float, float]] = field(default_factory=dict)
    emergency: Optional[int] = None
    active: Dict[int, bool] = field(default_factory=dict)
    trips: int = 0

    def step(self, drones: List[Drone], plan_vel: Dict[int, Tuple[float, float]], dt: float) -> List[Tuple[str, str]]:
        import rvo2
        ev = []
        ok = [d for d in drones if d.valid]
        if not ok:
            return ev
        sim = rvo2.PyRVOSimulator(dt, 15.0, 10, ORCA_T_S, 2.0, ORCA_SEP_M / 2, ORCA_VMAX, (0.0, 0.0))
        pref = {}
        for d in ok:
            off = self.offsets.setdefault(d.id, (0.0, 0.0))
            pn, pe = -ORCA_PULL_K * off[0], -ORCA_PULL_K * off[1]
            L = math.hypot(pn, pe)
            if L > ORCA_PULL_MAX:
                pn, pe = pn * ORCA_PULL_MAX / L, pe * ORCA_PULL_MAX / L
            vp = plan_vel.get(d.id, (0.0, 0.0))
            pref[d.id] = (vp[0] + pn, vp[1] + pe)
            r = ORCA_SEP_M / 2 * (1.6 if self.emergency == d.id else 1.0)
            sim.addAgent((d.pos[0], d.pos[1]), 15.0, 10, ORCA_T_S, 2.0, r, ORCA_VMAX, (d.vel[0], d.vel[1]))
        for k, d in enumerate(ok):
            sim.setAgentPrefVelocity(k, pref[d.id])
        sim.doStep()
        for k, d in enumerate(ok):
            v = sim.getAgentVelocity(k)
            vp = plan_vel.get(d.id, (0.0, 0.0))
            on, oe = self.offsets[d.id]
            self.offsets[d.id] = (on + (v[0] - vp[0]) * dt, oe + (v[1] - vp[1]) * dt)
            avoiding = math.hypot(v[0] - pref[d.id][0], v[1] - pref[d.id][1]) > 0.2
            if avoiding and not self.active.get(d.id):
                self.trips += 1
                ev.append(("TAC_AVOID", f"UAV {d.id}: ORCA deviates {math.hypot(v[0] - pref[d.id][0], v[1] - pref[d.id][1]):.2f} m/s from plan"))
            elif not avoiding and self.active.get(d.id):
                ev.append(("TAC_RESOLVED", f"UAV {d.id}: back to planned velocity (offset {math.hypot(*self.offsets[d.id]):.2f} m, returning)"))
            self.active[d.id] = avoiding
        return ev

    def idle(self) -> bool:
        return not any(self.active.values()) and all(math.hypot(*o) < 0.05 for o in self.offsets.values())
