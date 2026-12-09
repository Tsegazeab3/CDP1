"""
Ground facts for a world made by sim/make_world.py: terrain height and building footprints, at any Gazebo x/y
(x = East, y = North, metres). Used to place drones on open ground before a simulation.

    ~/tools/gazebo_terrain_generator/.venv/bin/python sim/world_ground.py ~/gz_worlds/hct_rak x,y [x,y ...]

prints, per point: ground height, distance to the nearest building, and whether it is a usable pad.
Needs numpy, opencv, trimesh, shapely (all in the generator's .venv).
"""
import os
import re
import sys

import cv2
import numpy as np
import trimesh
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree


class Ground:
    def __init__(self, world_dir):
        name = os.path.basename(os.path.normpath(world_dir))
        sdf = open(os.path.join(world_dir, f"{name}.world")).read()
        coll = re.search(r'<collision name="collision">.*?<pose>([^<]+)</pose>.*?<size>([^<]+)</size>', sdf, re.S)
        self.z0 = float(coll.group(1).split()[2])
        self.sx, self.sy, self.sz = (float(v) for v in coll.group(2).split())
        h = cv2.imread(os.path.join(world_dir, "mesh", "height_map.png"), cv2.IMREAD_UNCHANGED)
        self.h = h.astype(float) / np.iinfo(h.dtype).max * self.sz + self.z0
        self.rows, self.cols = self.h.shape
        polys = []
        dae = os.path.join(world_dir, "mesh", "buildings.dae")
        if os.path.isfile(dae):
            sc = trimesh.load(dae, force="scene")
            for g in sc.dump():
                v = g.vertices
                for f in g.faces:
                    t = v[f][:, :2]
                    a = Polygon(t)
                    if a.area > 1e-3:
                        polys.append(a)
            # merge triangles into footprints
            self.buildings = list(unary_union(polys).geoms) if polys else []
        else:
            self.buildings = []
        self.tree = STRtree(self.buildings) if self.buildings else None

    def z(self, x, y):
        """terrain height (bilinear) at Gazebo x (East), y (North)"""
        c = (x / self.sx + 0.5) * (self.cols - 1)
        r = (0.5 - y / self.sy) * (self.rows - 1)
        c0, r0 = int(np.clip(np.floor(c), 0, self.cols - 2)), int(np.clip(np.floor(r), 0, self.rows - 2))
        fc, fr = c - c0, r - r0
        h = self.h
        return float((h[r0, c0] * (1 - fc) + h[r0, c0 + 1] * fc) * (1 - fr)
                     + (h[r0 + 1, c0] * (1 - fc) + h[r0 + 1, c0 + 1] * fc) * fr)

    def building_dist(self, x, y):
        if self.tree is None:
            return float("inf")
        p = Point(x, y)
        i = self.tree.nearest(p)
        return float(self.buildings[i].distance(p))

    def slope(self, x, y, r=2.0):
        zs = [self.z(x + dx, y + dy) for dx in (-r, 0, r) for dy in (-r, 0, r)]
        return max(zs) - min(zs)

    def inside(self, x, y, margin=20.0):
        return abs(x) <= self.sx / 2 - margin and abs(y) <= self.sy / 2 - margin

    def pad_ok(self, x, y, clear_m=5.0, max_slope_m=0.3):
        return self.inside(x, y) and self.building_dist(x, y) >= clear_m and self.slope(x, y) <= max_slope_m


if __name__ == "__main__":
    g = Ground(os.path.expanduser(sys.argv[1]))
    print(f"terrain {g.sx:.0f} x {g.sy:.0f} m, heights {g.h.min():.1f} .. {g.h.max():.1f} m, {len(g.buildings)} buildings")
    for arg in sys.argv[2:]:
        x, y = (float(v) for v in arg.split(","))
        print(f"x={x:8.1f} y={y:8.1f}  ground {g.z(x, y):6.2f} m  building {g.building_dist(x, y):6.1f} m away  "
              f"slope {g.slope(x, y):4.2f} m  {'OK' if g.pad_ok(x, y) else 'NOT OK'}")
