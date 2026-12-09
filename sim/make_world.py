"""
Build a Gazebo world of a real place (satellite image + real terrain heights + OpenStreetMap buildings) with
gazebo_terrain_generator (https://github.com/saiaravind19/gazebo_terrain_generator, BSD-3), without its web page.

    ~/tools/gazebo_terrain_generator/.venv/bin/python sim/make_world.py --name hct_rak \
        --lat 25.7800 --lon 55.9946 --radius-m 1000

Needs a Mapbox token in ~/.mapbox_token (terrain heights and buildings). Satellite imagery: Esri World Imagery.
Output: ~/gz_worlds/<name>/  (<name>.world as generated, <name>_px4.sdf for PX4 SITL, mesh/)
Only the PX4 version: sim/make_world.py --px4ify ~/gz_worlds/<name>/<name>.world
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

GEN = os.path.expanduser("~/tools/gazebo_terrain_generator")
ESRI = "https://services.arcgisonline.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def lat2tile(lat, z):
    r = math.radians(lat)
    return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2 ** z)


def lon2tile(lon, z):
    return int((lon + 180) / 360 * 2 ** z)


def px4ify(world_file):
    """Write <name>_px4.sdf next to the generated world, ready for PX4 SITL:
    - remove the world-level <plugin> list: Gazebo then loads PX4's server.config instead (adds the barometer,
      magnetometer, contact, wind, air-speed and link-wrench systems PX4's x500 needs)
    - physics step 4 ms / 250 Hz like PX4's own worlds (the generator's 1 ms makes the simulation 4x heavier),
      keeping its DART + bullet collision detector (better with heightmaps)"""
    import re
    s = open(world_file).read()
    gui = re.search(r"<gui.*?</gui>", s, re.S)
    head, tail = (s[:gui.start()], s[gui.start():]) if gui else (s, "")
    head = re.sub(r"\s*<plugin\b[^>]*?(/>|>.*?</plugin>)", "", head, flags=re.S)
    s = head + tail
    s = re.sub(r'<physics name="1ms" type="ignored">', '<physics name="4ms" type="ignored">\n'
               '            <max_step_size>0.004</max_step_size>\n            <real_time_factor>1.0</real_time_factor>\n'
               '            <real_time_update_rate>250</real_time_update_rate>', s)
    out = re.sub(r"\.world$", "", world_file) + "_px4.sdf"
    open(out, "w").write(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lat", type=float, required=True)
    ap.add_argument("--lon", type=float, required=True)
    ap.add_argument("--radius-m", type=float, default=1000, help="half the side of the square area")
    ap.add_argument("--zoom", type=int, default=17, help="satellite image detail (17 ~ 1.1 m/pixel here)")
    ap.add_argument("--no-buildings", action="store_true")
    ap.add_argument("--out", default=os.path.expanduser("~/gz_worlds"))
    a = ap.parse_args()

    os.environ["GAZEBO_TERRAIN_OUTPUT_PATH"] = a.out
    sys.path.insert(0, os.path.join(GEN, "scripts"))
    os.chdir(os.path.join(GEN, "scripts"))
    import server                                   # noqa: E402  (the generator's Flask app, used in-process)

    token = open(os.path.expanduser("~/.mapbox_token")).read().strip()
    dlat = a.radius_m / 111320.0
    dlon = a.radius_m / (111320.0 * math.cos(math.radians(a.lat)))
    poly = [[a.lon - dlon, a.lat - dlat], [a.lon + dlon, a.lat - dlat], [a.lon + dlon, a.lat + dlat],
            [a.lon - dlon, a.lat + dlat], [a.lon - dlon, a.lat - dlat]]
    c = server.app.test_client()
    common = dict(mapName=a.name, maxZoom=str(a.zoom), polygonVertices=json.dumps(poly),
                  includeBuildings="false" if a.no_buildings else "true", includeHelipad="false",
                  helipadHeight="3.0", gazeboVersion="harmonic")

    r = c.post("/start-download", data=dict(common, outputFile="{z}/{x}/{y}.png", timestamp=str(int(time.time() * 1000)),
                                             launchLocation=f"{a.lon},{a.lat}", source=ESRI)).get_json()
    assert r["code"] == 200, r

    z = a.zoom
    tiles = [(x, y) for y in range(lat2tile(a.lat + dlat, z), lat2tile(a.lat - dlat, z) + 1)
             for x in range(lon2tile(a.lon - dlon, z), lon2tile(a.lon + dlon, z) + 1)]
    print(f"[world] {a.name}: {2 * a.radius_m:.0f} m square around {a.lat}, {a.lon}; {len(tiles)} image tiles", flush=True)

    def get(t):
        return c.post("/download-tile", data=dict(x=str(t[0]), y=str(t[1]), z=str(z), mapName=a.name, source=ESRI,
                                                  mapboxApiKey="")).get_json()["code"]
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(get, tiles))
    bad = sum(cd != 200 for cd in codes)
    print(f"[world] image tiles downloaded ({bad} failed)", flush=True)
    if bad:
        sys.exit("[world] some image tiles failed - try again")

    r = c.post("/end-download", data=dict(common, targetHeightmapSize="auto", mapboxApiKey=token)).get_json()
    assert r["code"] == 200, r
    while True:
        s = c.get("/task-status").get_json()["message"]
        for m in s["messages"]:
            print("[world]", m, flush=True)
        if s["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    print(f"[world] {s['status']}: {os.path.join(a.out, a.name)}")
    if s["status"] != "completed":
        sys.exit(1)
    print("[world] PX4 version:", px4ify(os.path.join(a.out, a.name, f"{a.name}.world")))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--px4ify":
        print(px4ify(sys.argv[2]))
    else:
        main()
