"""SkyMind time source.

Normal use: wall-clock time. With the PX4 + Gazebo simulation (SKYMIND_CLOCK=sim) every SkyMind process - UTM server,
fleet service, demo scripts - reads the simulation clock instead:

    skymind time = EPOCH + Gazebo sim time

EPOCH is written once per simulation start (data/sim_epoch.txt, by sim/sim.sh), so all processes agree. PX4 SITL runs in
lockstep with Gazebo; when the computer is busy, Gazebo runs slower than real time (measured real-time factor 0.85-0.95
with the demo load on this 8-core machine) and PX4 slows down with it. Plans, conformance checks and the fleet's follower
then still see the drones exactly on time, as on real hardware. Between Gazebo clock messages the time is interpolated
with the measured rate.

Only the standard library and the gz-transport Python bindings are needed (used by both the server and the ROS 2 fleet).
"""
import os
import threading
import time
from pathlib import Path

EPOCH_FILE = Path(os.environ.get("SKYMIND_EPOCH_FILE", Path(__file__).resolve().parent.parent / "data" / "sim_epoch.txt"))
WORLD = os.environ.get("SKYMIND_GZ_WORLD", "skymind_rak")


class _Sim:
    def __init__(self):
        self.epoch = float(EPOCH_FILE.read_text().split()[0])
        self.lock = threading.Lock()
        self.sim = None; self.wall = None; self.rate = 1.0
        self._hist = []
        from gz.transport13 import Node
        from gz.msgs10.clock_pb2 import Clock
        self.node = Node()
        ok = self.node.subscribe(Clock, f"/world/{WORLD}/clock", self._cb)
        if not ok:
            raise RuntimeError("cannot subscribe to the Gazebo clock")
        t0 = time.time()
        while self.sim is None and time.time() - t0 < 10:
            time.sleep(0.02)
        if self.sim is None:
            raise RuntimeError("no Gazebo clock (is the simulation running?)")

    def _cb(self, msg):
        s = msg.sim.sec + msg.sim.nsec * 1e-9; w = time.time()
        with self.lock:
            if self.sim is not None and s <= self.sim:
                return
            self._hist.append((w, s)); self._hist = [h for h in self._hist if w - h[0] < 3.0]
            if len(self._hist) > 5 and self._hist[-1][0] - self._hist[0][0] > 0.5:
                (w0, s0), (w1, s1) = self._hist[0], self._hist[-1]
                self.rate = max(0.2, min(2.0, (s1 - s0) / (w1 - w0)))
            self.sim, self.wall = s, w

    def now(self):
        with self.lock:
            # interpolate at most 0.5 s past the last message (if Gazebo pauses, SkyMind time stops too)
            # never backwards: a clock message can arrive behind the interpolated time
            t = self.epoch + self.sim + min(0.5, (time.time() - self.wall)) * self.rate
            self.last = max(getattr(self, "last", t), t)
            return self.last


_impl = None
_mode = os.environ.get("SKYMIND_CLOCK", "wall")


def now():
    global _impl
    if _mode != "sim":
        return time.time()
    if _impl is None:
        _impl = _Sim()
    return _impl.now()


def rate():
    """Current simulation speed relative to the wall clock (1.0 without the simulation)."""
    return _impl.rate if _impl else 1.0


def sleep(seconds):
    """Sleep `seconds` of SkyMind time."""
    if _mode != "sim":
        time.sleep(seconds); return
    end = now() + seconds
    while now() < end:
        time.sleep(min(0.05, max(0.005, end - now())))
