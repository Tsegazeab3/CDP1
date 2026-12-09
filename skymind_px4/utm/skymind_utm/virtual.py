"""Virtual fleet: simulated drones (link 'virtual') that fly their approved 4-D plans inside the server process.

They are clearly marked 'virtual' everywhere. Each one follows its current plan in time (from its own take-off), with a
small wind-like wander of about 1-2 m so tracks look real, obeys holds and amendments like the PX4 drones do, and reports
telemetry through the same path as the PX4 fleet (live.ingest). Optional background traffic: idle virtual drones are
sent on short flights between real pads so the city airspace is busy during a demo.
"""
import json
import math
import random
import threading

import numpy as np

from . import airspace, db, flights, live
from .geo import to_ll

SYSTEM = dict(role="system", username="traffic", operator_id=None)


class _Fly:
    def __init__(self, f):
        self.fid = f["id"]; self.amendment = None; self.tau = 0.0; self.started = False; self.leg_done = set()
        self.phase = "preflight"

    def load(self, f):
        p = json.loads(f["plan"])
        self.traj = np.array(p["traj"]); self.amendment = f["amendment"]; self.tau = 0.0; self.leg_done = set()
        z = self.traj[:, 3]
        # end of each leg's final descent (intermediate stops hover at STOP_HOVER_M, the last one lands)
        self.leg_ends = [float(self.traj[i, 0] - self.traj[0, 0]) for i in range(1, len(z))
                         if z[i] <= flights.STOP_HOVER_M + 1e-6 and z[i - 1] > flights.STOP_HOVER_M + 1e-6]


class VirtualFleet(threading.Thread):
    def __init__(self, period=0.5, traffic=False, seed=None):
        super().__init__(daemon=True, name="skymind-virtual")
        self.period = period; self.traffic = traffic; self.stop = threading.Event()
        self.active = {}; self.rng = random.Random(seed); self.next_traffic = 0.0

    def run(self):
        conn = db.open_conn(); last = db.now()
        while not self.stop.wait(self.period):
            try:
                t = db.now(); dt, last = max(0.0, min(2.0, t - last)), t     # SkyMind time (simulation clock in SITL)
                self.step(conn, dt)
            except Exception:
                import traceback; traceback.print_exc()

    def step(self, conn, dt):
        t = db.now()
        fl = db.rows(conn.execute(
            f"""SELECT f.*, d.serial, d.cruise_speed_ms FROM flights f JOIN drones d ON d.id = f.drone_id
                WHERE d.link = 'virtual' AND f.state IN ({','.join('?' * len(flights.LIVE_STATES))})""", flights.LIVE_STATES))
        live_ids = set()
        reports = []
        for f in fl:
            live_ids.add(f["id"])
            v = self.active.get(f["id"])
            if v is None:
                v = self.active[f["id"]] = _Fly(f); v.load(f)
            if v.amendment != f["amendment"]:
                v.load(f)                               # amended plan: it starts where the drone is now
            if not v.started:
                if f["hold"] or t < f["depart_at"]:
                    continue
                v.started = True
                live.flight_event(conn, f["id"], "takeoff", f["serial"])
            if not f["hold"]:
                v.tau += dt
            T = v.traj; t_plan = T[0, 0] + v.tau
            pos = flights.sample(T, np.array([t_plan]))[0]
            pos2 = flights.sample(T, np.array([t_plan + 1.0]))[0]
            vn, ve, vd = (pos2 - pos) if not f["hold"] else (0.0, 0.0, 0.0)
            vd = -vd
            w = 1.5 * math.sin(0.11 * (t + hash(f["id"]) % 100)) if pos[2] > 5 else 0.0      # gentle wander
            sp = math.hypot(vn, ve)
            n, e = pos[0], pos[1]
            if sp > 0.5:
                n += -ve / sp * w; e += vn / sp * w
            lat, lon = to_ll(n, e)
            for k, te in enumerate(v.leg_ends[:-1]):
                if v.tau >= te and k not in v.leg_done:
                    v.leg_done.add(k); live.flight_event(conn, f["id"], "leg_done", f["serial"], dict(leg=k))
            done = v.tau >= T[-1, 0] - T[0, 0]
            ph = ("hold" if f["hold"] else "landed" if done else "climb" if vd < -0.3 else "descend" if vd > 0.3
                  else "cruise" if pos[2] > 5 else "stop")
            reports.append(dict(serial=f["serial"], t=t, lat=lat, lon=lon, alt=float(pos[2]), vn=float(vn), ve=float(ve),
                                vd=float(vd), battery=round(max(20.0, 100 - 0.03 * v.tau), 0), phase=ph, flight_id=f["id"],
                                leg=len(v.leg_done)))
            if done:
                live.ingest(conn, reports[-1:], "virtual")
                live.flight_event(conn, f["id"], "landed", f["serial"], dict(lat=lat, lon=lon))
                self.active.pop(f["id"], None)
        if reports:
            live.ingest(conn, reports, "virtual")
        for k in [k for k in self.active if k not in live_ids]:
            self.active.pop(k, None)
        if self.traffic and t >= self.next_traffic:
            self.next_traffic = t + self.rng.uniform(25.0, 50.0)
            self.send_traffic(conn)

    def send_traffic(self, conn):
        A = airspace.get()
        idle = db.rows(conn.execute("SELECT * FROM drones WHERE active = 1 AND link = 'virtual' AND status = 'idle'"))
        if not idle:
            return None
        d = self.rng.choice(idle)
        from .geo import to_ne
        here = to_ne(d["lat"], d["lon"])
        cands = [k for k, p in A.pads.items() if 900 < math.dist(p, here) < 3200]
        if not cands:
            return None
        dest = self.rng.choice(cands)
        return flights.request_flight(conn, SYSTEM, d["id"], [dest], depart_at=db.now() + 5, who="system:traffic")
