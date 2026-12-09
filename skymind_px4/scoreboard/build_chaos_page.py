#!/usr/bin/env python3
"""Assemble the city-in-chaos page: python3 scoreboard/build_chaos_page.py REPLAY.json CSV OUT.html [AGG_OUT.json]"""
import collections, csv, json, os, sys
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chaos_page")
replay, csvp, out = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(csvp)))
agg = collections.OrderedDict()
for r in rows:
    a = agg.setdefault(r["setup"], dict(key=r["setup"], label=r["label"], seeds=0, collisions=0, crashed=0, near=0, delivered=0,
                                        drones=0, wait=0.0, medical_arrived=0, zero_collision_runs=0))
    a["seeds"] += 1; a["collisions"] += int(r["collision_pairs"]); a["crashed"] += int(r["crashed"]); a["near"] += int(r["near_miss_pairs"])
    a["delivered"] += int(r["arrived"]); a["drones"] += int(r["drones"]); a["wait"] += float(r["mean_wait_s"])
    a["medical_arrived"] += r["emergency_delay_s"] not in ("", "None"); a["zero_collision_runs"] += int(r["collision_pairs"]) == 0
for a in agg.values():
    a["wait"] = round(a["wait"] / a["seeds"], 1)
AGG = list(agg.values())
if len(sys.argv) > 4:
    json.dump(AGG, open(sys.argv[4], "w"), indent=1)
page = (open(f"{HERE}/head.html").read() + open(f"{HERE}/body.html").read() + "<script>\nconst DATA = " + open(replay).read()
        + ";\nconst AGG = " + json.dumps(AGG) + ";\n" + open(f"{HERE}/script.js").read() + "</script>\n")
open(out, "w").write(page)
print("wrote", out, [(a["key"], a["zero_collision_runs"], a["collisions"]) for a in AGG])
