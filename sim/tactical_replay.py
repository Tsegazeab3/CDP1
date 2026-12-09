#!/usr/bin/env python3
"""Offline replay of a receipt through the tactical layer (tactical_n.py): drones follow their receipts exactly, the
tactical sidesteps are added on top. Prints the closest pairs with the tactical layer OFF and ON, and every avoidance
event. No ROS or PX4 needed.

    python3 sim/tactical_replay.py ~/skymind_plans/receipt_rak_ops.json --emergency 10
    python3 sim/tactical_replay.py ~/skymind_plans/receipt_rak_ops.json --emergency 10 --write ~/skymind_plans/modelled_rak_ops.json

--write saves the MODELLED flight (receipt + sidesteps, 0.1 s steps) in receipt format plus the avoidance events and
an 'avoiding' flag per row, for sim/espnow_emulator.py --receipt and sim/replay/replay_export.py --receipt.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "skymind_px4"))
from tactical_n import Drone, TacticalN  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("receipt")
    ap.add_argument("emergency_pos", nargs="?", type=int, default=None, help=argparse.SUPPRESS)   # old form
    ap.add_argument("--emergency", type=int, default=None)
    ap.add_argument("--write", default=None)
    a = ap.parse_args()
    emerg = a.emergency or a.emergency_pos
    p = json.load(open(os.path.expanduser(a.receipt)))
    if emerg is None:
        emerg = next((int(k) for k, v in p["drones"].items() if v.get("priority") == "EMERGENCY"), None)
    tr = {int(k): np.array(v["trajectory"]) for k, v in p["drones"].items()}
    T = max(r[-1, 0] for r in tr.values())
    dt = 0.1

    def st(k, t):
        r = tr[k]
        return (np.array([np.interp(t, r[:, 0], r[:, c]) for c in (1, 2, 3)]),
                np.array([np.interp(t, r[:, 0], r[:, c]) for c in (4, 5, 6)]))

    for use in (False, True):
        tac = TacticalN(emergency=emerg)
        prev, minpair, events = {}, {}, []
        rows = {k: [] for k in tr}
        t = 0.0
        while t <= T + 1e-9:
            ds = []
            for k in tr:
                pos, vel = st(k, t)
                off = np.array([*tac.offsets.get(k, (0, 0)), 0.0]) if use else np.zeros(3)
                q = pos + off
                v = (q - prev[k]) / dt if k in prev else vel
                prev[k] = q
                ds.append(Drone(id=k, pos=tuple(q), vel=tuple(v), nominal=(pos[0], pos[1])))
            if use:
                for kind, txt in tac.step(ds, t, dt):
                    events.append([round(t, 1), kind, txt])
                busy = {i for (x, y), pr in tac.pairs.items() if pr.active for i in (x, y)}
                for d in ds:
                    rows[d.id].append([round(t, 2), *(round(float(x), 3) for x in d.pos), *(round(float(x), 3) for x in d.vel),
                                       int(d.id in busy or math.hypot(*tac.offsets.get(d.id, (0, 0))) > 0.05)])
            for i in range(len(ds)):
                for j in range(i + 1, len(ds)):
                    d = math.dist(ds[i].pos, ds[j].pos)
                    key = (ds[i].id, ds[j].id)
                    if d < minpair.get(key, (1e9,))[0]:
                        minpair[key] = (d, round(t, 1))
            t += dt
        worst = sorted(minpair.items(), key=lambda kv: kv[1][0])[:4]
        print("TACTICAL ON " if use else "TACTICAL OFF", "closest pairs:", [(k, round(v[0], 2), v[1]) for k, v in worst])
        if use:
            for e in events:
                print(f"t={e[0]:6.1f} {e[1]} {e[2]}")
            if a.write:
                out = {k: v for k, v in p.items() if k != "drones"}
                out.update(source="MODELLED flight: receipt followed exactly + onboard tactical layer (sim/tactical_replay.py); "
                                  "not a PX4 run", plan_receipt=os.path.abspath(os.path.expanduser(a.receipt)),
                           events=events, emergency=emerg,
                           closest_pairs=[dict(pair=list(k), min_m=round(v[0], 2), at_s=v[1]) for k, v in worst])
                out["drones"] = {}
                for k, v in p["drones"].items():
                    r = rows[int(k)]
                    out["drones"][k] = {kk: vv for kk, vv in v.items() if kk != "trajectory"}
                    out["drones"][k]["trajectory"] = [x[:7] for x in r]
                    out["drones"][k]["avoiding"] = [x[7] for x in r]
                json.dump(out, open(os.path.expanduser(a.write), "w"), separators=(",", ":"))
                print(f"wrote {a.write}")


if __name__ == "__main__":
    main()
