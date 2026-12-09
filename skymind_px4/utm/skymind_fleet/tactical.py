"""SkyMind tactical layer at city scale (12 m/s cruise, 40-85 m layers) - pure functions, no ROS.

Same rule as the flight-tested N-drone layer (skymind_ws/tactical_n.py, report Chapter 9), with the numbers scaled from
the 1.5 m/s bench to 12 m/s city flight and three additions:

* pairs are considered only when their heights are within VGATE_M (drones on different 15 m layers do not interact);
* conflict: CPA (cpa_math.compute_cpa, horizontal) within HORIZON_S predicts a miss below TRIGGER_M while closing;
* resolution: each drone of the pair moves to the RIGHT of its motion relative to the other (right-hand rule, COLREGs
  rule 14) by OFFSET_M, plus a vertical split of VSPLIT_M (the higher one climbs, the lower one descends; equal
  heights: the drone whose relative motion points right-of-north climbs). Horizontal offsets are capped at MAX_OFFSET_M
  so a drone stays within its route's building margin (routes keep >= 13.8 m from mapped buildings);
* non-cooperative traffic (an unregistered drone, or a virtual drone that does not run this layer): its share is 0 and
  the SkyMind drone takes the whole manoeuvre (weight 2), like the emergency rule of the tested layer.

Release: the pair is apart by >= RELEASE_M, nominal (offset-free) positions too, diverging, for RELEASE_DELAY_S.
Offsets then return to zero at the return rates. Heights never go below MIN_ALT_M.
"""
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))   # cpa_math.py sits next to utm/
from cpa_math import compute_cpa  # noqa: E402  (the tested CPA module of the controller)

HORIZON_S, TRIGGER_M, V_CLOSE_MIN = 12.0, 15.0, 1.0
VGATE_M = 10.0
OFFSET_M, MAX_OFFSET_M = 8.0, 12.0
VSPLIT_M, MAX_VOFF_M = 4.0, 8.0
APPLY_RATE, RETURN_RATE = 3.0, 1.5          # m/s horizontal offset growth / return
VAPPLY_RATE, VRETURN_RATE = 1.5, 1.0        # m/s vertical
RELEASE_M, RELEASE_DELAY_S = 40.0, 2.0
MIN_ALT_M = 30.0
CRITICAL_M = 6.0                            # reactive guard: 3-D distance below this -> brake (hold) and log


@dataclass
class Track:
    id: str
    pos: Tuple[float, float, float]         # shared frame: North, East, height above ground (UP, metres)
    vel: Tuple[float, float, float]         # North, East, UP (m/s)
    nominal: Tuple[float, float]            # offset-free position (N, E); = pos for non-cooperative tracks
    coop: bool = True                       # runs this layer (SkyMind PX4 drone)
    valid: bool = True


@dataclass
class Pair:
    active: bool = False
    dir: Tuple[float, float] = (0.0, 0.0)   # unit vector: j moves +dir, i moves -dir
    vsign: float = 1.0                      # +1: j climbs, i descends
    clear_since: Optional[float] = None


@dataclass
class Tactical:
    pairs: Dict[Tuple[str, str], Pair] = field(default_factory=dict)
    offsets: Dict[str, Tuple[float, float, float]] = field(default_factory=dict)   # (dN, dE, dUP)
    trips: int = 0

    def step(self, tracks: List[Track], now: float, dt: float) -> List[Tuple[str, str]]:
        ev = []
        by = {t.id: t for t in tracks}
        ids = sorted(by)
        for i in ids:
            if by[i].coop:
                self.offsets.setdefault(i, (0.0, 0.0, 0.0))
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                ti, tj = by[i], by[j]
                if not (ti.coop or tj.coop):
                    continue                                   # two non-cooperative tracks: nothing to command
                pr = self.pairs.setdefault((i, j), Pair())
                if not (ti.valid and tj.valid):
                    pr.clear_since = None
                    continue
                dz = tj.pos[2] - ti.pos[2]
                res = compute_cpa(p1=(ti.pos[0], ti.pos[1], 0.0), p2=(tj.pos[0], tj.pos[1], 0.0),
                                  v1=(ti.vel[0], ti.vel[1], 0.0), v2=(tj.vel[0], tj.vel[1], 0.0),
                                  horizon_s=HORIZON_S, cpa_distance_m=TRIGGER_M, v_close_min_ms=V_CLOSE_MIN)
                if not res.valid:
                    pr.clear_since = None
                    continue
                dz_at = dz + (tj.vel[2] - ti.vel[2]) * res.t_cpa_clamped
                vclose = abs(dz) < VGATE_M or abs(dz_at) < VGATE_M
                hd = math.hypot(tj.pos[0] - ti.pos[0], tj.pos[1] - ti.pos[1])
                if res.conflict_predicted and vclose and not pr.active:
                    rn, re_ = tj.vel[0] - ti.vel[0], tj.vel[1] - ti.vel[1]
                    r = math.hypot(rn, re_)
                    if r < 1e-6:
                        mn, me, m = tj.pos[0] - ti.pos[0], tj.pos[1] - ti.pos[1], max(hd, 1e-6)
                    else:
                        mn, me, m = -re_, rn, r            # right-hand: perpendicular to the relative velocity
                    pr.active, pr.dir, pr.clear_since = True, (mn / m, me / m), None
                    pr.vsign = 1.0 if dz > 0.5 else -1.0 if dz < -0.5 else (1.0 if me / m >= 0 else -1.0)
                    self.trips += 1
                    ev.append(("TAC_AVOID", f"{i}/{j}: {res.current_distance:.0f} m apart, predicted miss "
                                            f"{res.d_cpa:.1f} m in {res.t_cpa:.1f} s (height difference {abs(dz):.0f} m)"
                                            f" -> open sideways{'' if (ti.coop and tj.coop) else ' (non-cooperative: full manoeuvre)'}"))
                elif pr.active:
                    clear = (hd >= RELEASE_M and math.hypot(tj.nominal[0] - ti.nominal[0], tj.nominal[1] - ti.nominal[1])
                             >= RELEASE_M and res.closing_speed < 0.0 and not res.conflict_predicted) or not vclose
                    if not clear:
                        pr.clear_since = None
                    elif pr.clear_since is None:
                        pr.clear_since = now
                    elif now - pr.clear_since >= RELEASE_DELAY_S:
                        pr.active, pr.clear_since = False, None
                        ev.append(("TAC_RESOLVED", f"{i}/{j}: {hd:.0f} m apart and diverging - released"))
        goals = {i: [0.0, 0.0, 0.0] for i in ids if by[i].coop}
        for (i, j), pr in self.pairs.items():
            if not pr.active or i not in by or j not in by:
                continue
            ci, cj = by[i].coop, by[j].coop
            wi, wj = (1.0, 1.0) if (ci and cj) else ((2.0, 0.0) if ci else (0.0, 2.0))
            if i in goals:
                goals[i][0] -= wi * pr.dir[0] * OFFSET_M; goals[i][1] -= wi * pr.dir[1] * OFFSET_M
                goals[i][2] -= wi * pr.vsign * VSPLIT_M
            if j in goals:
                goals[j][0] += wj * pr.dir[0] * OFFSET_M; goals[j][1] += wj * pr.dir[1] * OFFSET_M
                goals[j][2] += wj * pr.vsign * VSPLIT_M
        for i, g in goals.items():
            L = math.hypot(g[0], g[1])
            if L > MAX_OFFSET_M:
                g[0], g[1] = g[0] * MAX_OFFSET_M / L, g[1] * MAX_OFFSET_M / L
            g[2] = max(-MAX_VOFF_M, min(MAX_VOFF_M, g[2]))
            if by[i].pos[2] + g[2] < MIN_ALT_M and g[2] < 0:
                g[2] = min(0.0, MIN_ALT_M - (by[i].pos[2] - self.offsets[i][2]))
            on, oe, ou = self.offsets[i]
            dn, de = g[0] - on, g[1] - oe
            d = math.hypot(dn, de)
            rate = APPLY_RATE if math.hypot(g[0], g[1]) >= math.hypot(on, oe) - 1e-9 else RETURN_RATE
            s = rate * max(0.0, dt)
            nn, ne = (g[0], g[1]) if d <= s else (on + dn * s / d, oe + de * s / d)
            du = g[2] - ou
            vr = (VAPPLY_RATE if abs(g[2]) >= abs(ou) - 1e-9 else VRETURN_RATE) * max(0.0, dt)
            nu = g[2] if abs(du) <= vr else ou + math.copysign(vr, du)
            self.offsets[i] = (nn, ne, nu)
        for k in [k for k in self.offsets if k not in by]:
            self.offsets.pop(k)
        for k in [k for k in self.pairs if k[0] not in by or k[1] not in by]:
            self.pairs.pop(k)
        return ev

    def active_for(self, i) -> bool:
        return any(p.active and i in k for k, p in self.pairs.items())


def critical(tracks: List[Track]) -> List[Tuple[str, str, float]]:
    """Pairs closer than CRITICAL_M in 3-D (at least one cooperative)."""
    out = []
    for a in range(len(tracks)):
        for b in range(a + 1, len(tracks)):
            ti, tj = tracks[a], tracks[b]
            if not (ti.coop or tj.coop):
                continue
            d = math.dist(ti.pos, tj.pos)
            if d < CRITICAL_M:
                out.append((ti.id, tj.id, d))
    return out
