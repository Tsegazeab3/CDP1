#!/usr/bin/env python3
"""
SkyMind simulation-clock source (PROTOTYPE for the B1 sim-time proposal; NOT used by the controller yet).

GazeboClock subscribes (read-only, gz-transport) to /world/<world>/clock and provides monotonic() in SIMULATION seconds,
plus a wall-clock watchdog: stalled() is True when the simulation clock has not advanced for `stall_s` of WALL time
(Gazebo paused/frozen/crashed). A sim-time controller must treat a stall as a fault - sim-time timeouts cannot fire
while simulation time stands still.

    python3 tools/sim_clock.py --seconds 20       # live measurement: RTF, update rate, stall check (read-only)
"""
import argparse
import json
import os
import sys
import threading
import time

from gz.msgs10.clock_pb2 import Clock
from gz.transport13 import Node


class GazeboClock:
    def __init__(self, world="default", stall_s=0.5):
        self._lock = threading.Lock()
        self._sim = None
        self._wall_at_update = None
        self.updates = 0
        self.stall_s = stall_s
        self._node = Node()
        if not self._node.subscribe(Clock, f"/world/{world}/clock", self._on_clock):
            raise RuntimeError(f"cannot subscribe to /world/{world}/clock")

    def _on_clock(self, msg):
        s = msg.sim.sec + msg.sim.nsec * 1e-9
        with self._lock:
            if self._sim is None or s > self._sim:
                self._sim = s
                self._wall_at_update = time.monotonic()
            self.updates += 1

    def ready(self):
        with self._lock:
            return self._sim is not None

    def monotonic(self):
        """Simulation time (s). Raises if no clock message has been received yet."""
        with self._lock:
            if self._sim is None:
                raise RuntimeError("no Gazebo clock received yet")
            return self._sim

    def stalled(self):
        with self._lock:
            return self._wall_at_update is None or time.monotonic() - self._wall_at_update > self.stall_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    c = GazeboClock()
    t0 = time.monotonic()
    while not c.ready() and time.monotonic() - t0 < 5:
        time.sleep(0.01)
    if not c.ready():
        print("no Gazebo clock")
        sys.stdout.flush()
        os._exit(2)
    s0, w0, u0 = c.monotonic(), time.monotonic(), c.updates
    max_wall_gap, last_s, last_w = 0.0, s0, w0
    while time.monotonic() - w0 < a.seconds:
        time.sleep(0.005)
        s = c.monotonic()
        if s > last_s:
            max_wall_gap = max(max_wall_gap, time.monotonic() - last_w)
            last_s, last_w = s, time.monotonic()
    s1, w1 = c.monotonic(), time.monotonic()
    out = dict(source="Gazebo /world/default/clock via gz-transport (read-only)",
               wall_s=round(w1 - w0, 3), sim_s=round(s1 - s0, 3), real_time_factor=round((s1 - s0) / (w1 - w0), 4),
               clock_msgs_per_wall_s=round((c.updates - u0) / (w1 - w0), 1),
               max_wall_gap_between_advances_ms=round(max_wall_gap * 1000, 1), stalled_at_end=c.stalled())
    print(json.dumps(out, indent=1))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    sys.stdout.flush()
    os._exit(0)     # gz-transport threads abort the interpreter on normal shutdown


if __name__ == "__main__":
    main()
