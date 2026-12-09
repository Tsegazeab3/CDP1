#!/usr/bin/env python3
"""
SkyMind structured run logger.

One directory per run:  <log_dir>/<UTC timestamp>_<scenario>_<coordination>_p<priority>[_<label>]/
    run_meta.json    arguments, configuration snapshot, git commit, host, start time
    telemetry.csv    one row per controller tick (10 Hz): both drones + pair/CPA metrics
    events.csv       discrete events (state changes, CPA hold/release, guard trips, aborts, ...)
    summary.json     metrics computed ONLY from logged samples when the run ends (measured, not planned); written
                     atomically (tmp + rename) and only by close(). A run directory WITHOUT a valid summary.json is an
                     incomplete run (crash / kill / power loss) and must be reported as such by the analysis.
    exceptions.log   full tracebacks of every controller fault (created on the first fault)

Timestamps
    t_s        controller monotonic time since logger start (s)
    wall_utc   wall-clock ISO time
    uavN_px4_ts_us  PX4 timestamp of the last local-position sample (in SITL lockstep this is simulation time)
"""
import csv
import datetime as _dt
import json
import math
import os
import socket
import subprocess
import time
import uuid

NAN = float("nan")
SUMMARY_SCHEMA = 2
SUMMARY_REQUIRED_KEYS = ("summary_schema", "final_state", "exit_code", "telemetry_rows", "min_sep_airborne_m",
                         "completed_normally")


def _git_commit(path):
    try:
        out = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no", "--",
                                "skymind_controller.py", "cpa_math.py", "skymind_logger.py"],
                               capture_output=True, text=True, timeout=5)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _f(x, nd=3):
    try:
        return round(float(x), nd) if math.isfinite(float(x)) else ""
    except (TypeError, ValueError):
        return ""


class RunLogger:
    AIRBORNE_ALT_M = 0.5

    def __init__(self, log_dir, args: dict, config: dict, clock=time.monotonic,
                 source: str = "controller on PX4 telemetry (SITL/Gazebo)"):
        self.clock = clock
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        label = "".join(c for c in str(args.get("run_label") or "") if c.isalnum() or c in "-_")
        name = f"{stamp}_{args.get('scenario')}_{args.get('coordination')}_p{args.get('priority')}"
        # unique even for runs started within the same second (random 6-hex suffix); never reuses a directory
        self.run_id = name + (f"_{label}" if label else "") + f"_{uuid.uuid4().hex[:6]}"
        self.run_dir = os.path.join(log_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=False)
        here = os.path.dirname(os.path.abspath(__file__))
        meta = dict(run_id=self.run_id, source=source, started_utc=stamp, host=socket.gethostname(), git_commit=_git_commit(here),
                    args=args, config={k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()})
                                       for k, v in config.items()},
                    note="All values in telemetry.csv/summary.json are measured by the controller from PX4 "
                         "telemetry; they are not planned values.")
        with open(os.path.join(self.run_dir, "run_meta.json"), "w") as f:
            json.dump(meta, f, indent=2, default=str)
        self._tf = open(os.path.join(self.run_dir, "telemetry.csv"), "w", newline="")
        self._ef = open(os.path.join(self.run_dir, "events.csv"), "w", newline="")
        self._tw = None
        self._ew = csv.writer(self._ef)
        self._ew.writerow(["t_s", "wall_utc", "kind", "drone", "detail"])
        self.t0 = clock()
        self._prev_coord = {}
        self._prev_land = {}
        self._prev_failsafe = {}
        self._prev_nav = {}
        # running statistics (bounded memory)
        self.min_sep = (math.inf, None)
        self.min_sep_any = (math.inf, None)
        self.first_conflict = None           # first tick with conflict_predicted while airborne in ROUTE
        self.first_conflict_route = None
        self.holds = []                      # [t_start, t_end or None, drone]
        self.events_count = {}
        self.route_t = [None, None]
        self.final_state = None
        self.rows = 0
        self.max_pos_age = [0.0] * 10         # up to 10 drones (UAV_NS_ALL); the summary reports the first N
        self.exceptions = 0
        self._closed = False

    # ------------------------------------------------------------------ events
    def event(self, now, kind, drone, detail):
        t = now - self.t0
        self._ew.writerow([f"{t:.2f}", _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds"),
                           kind, drone, detail])
        self._ef.flush()
        self.events_count[kind] = self.events_count.get(kind, 0) + 1
        if kind == "CPA_HOLD":
            self.holds.append([t, None, drone])
        elif kind == "CPA_RELEASE":
            for h in reversed(self.holds):
                if h[2] == drone and h[1] is None:
                    h[1] = t
                    break

    def exception(self, now, where, reason, tb):
        self.exceptions += 1
        with open(os.path.join(self.run_dir, "exceptions.log"), "a") as f:
            f.write(f"===== t={now - self.t0:.2f}s {_dt.datetime.now(_dt.timezone.utc).isoformat()} {where}\n{tb}\n")
        self.event(now, "EXCEPTION", "", reason)

    # ------------------------------------------------------------------ per tick
    def tick(self, node, now):
        t = now - self.t0
        uavs = node.uavs
        r = node.last_cpa_res
        row = {"t_s": f"{t:.2f}", "wall_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds"),
               "state": node.state, "coordination": node.coord_mode}
        pos = []
        for u in uavs:
            k = f"uav{u.id}_"
            valid = u.pos_valid()
            p = u.shared_pos if valid else (NAN, NAN, NAN)
            pos.append(p if valid else None)
            age = (now - u.pos_rx_t) if u.pos_rx_t is not None else NAN
            if math.isfinite(age):
                self.max_pos_age[u.id - 1] = max(self.max_pos_age[u.id - 1], age) if node.state in (
                    "TAKEOFF", "ROUTE", "LANDING") else self.max_pos_age[u.id - 1]
            row.update({
                k + "px4_ts_us": u.px4_ts_us, k + "pos_age_s": _f(age),
                k + "n": _f(p[0]), k + "e": _f(p[1]), k + "d": _f(p[2]),
                k + "alt": _f(u.altitude if valid else NAN),
                k + "vn": _f(u.vel[0]), k + "ve": _f(u.vel[1]), k + "vd": _f(u.vel[2]), k + "vel_valid": int(u.vel_valid),
                k + "armed": int(u.is_armed()), k + "nav_state": u.nav_state if u.nav_state is not None else "",
                k + "failsafe": int(u.failsafe), k + "landed": int(u.landed),
                k + "wp_idx": u.wp_idx, k + "route_done": int(u.route_done),
                k + "tgt_n": _f(u.target[0]), k + "tgt_e": _f(u.target[1]), k + "tgt_d": _f(u.target[2]),
                k + "sp_n": _f(u.carrot[0]), k + "sp_e": _f(u.carrot[1]), k + "sp_d": _f(u.carrot[2]),
                k + "coord": u.coord, k + "cpa_holding": int(u.cpa_holding), k + "landing": u.landing,
            })
            for name, val, prev in (("COORD", u.coord, self._prev_coord), ("LANDED_FLAG", u.landed, self._prev_land),
                                    ("PX4_FAILSAFE", u.failsafe, self._prev_failsafe),
                                    ("NAV_STATE", u.nav_state, self._prev_nav)):
                if prev.get(u.id, "__unset__") != val:
                    if not (name == "PX4_FAILSAFE" and not val and u.id not in prev):
                        self.event(now, name, u.tag, str(val))
                    prev[u.id] = val
        # minimum over all pairs (2 drones: the pair). "airborne" statistics use the pair that is closest while BOTH
        # are above AIRBORNE_ALT_M.
        sep, sep_h, sep_air, sep_air_h = NAN, NAN, math.inf, NAN
        for i in range(len(uavs)):
            for j in range(i + 1, len(uavs)):
                if not (pos[i] and pos[j]):
                    continue
                d = math.dist(pos[i], pos[j])
                if not math.isfinite(sep) or d < sep:
                    sep, sep_h = d, math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1])
                if uavs[i].altitude > self.AIRBORNE_ALT_M and uavs[j].altitude > self.AIRBORNE_ALT_M and d < sep_air:
                    sep_air, sep_air_h = d, math.hypot(pos[i][0] - pos[j][0], pos[i][1] - pos[j][1])
        row.update({
            "sep_3d": _f(sep), "sep_h": _f(sep_h),
            "cpa_valid": "" if r is None else int(r.valid),
            "cpa_d": _f(r.d_cpa) if r else "", "cpa_t": _f(r.t_cpa) if r else "",
            "cpa_t_clamped": _f(r.t_cpa_clamped) if r else "",
            "v_close": _f(r.closing_speed) if r else "",
            "converging": "" if r is None else int(r.is_converging),
            "conflict": "" if r is None else int(r.conflict_predicted),
            "inside_threshold": "" if r is None else int(r.inside_threshold),
            "cpa_shadow": int(node.cpa_shadow), "cpa_trips": node.cpa_trips,
            "cpa_clear_since_s": _f(node.cpa_clear_since - self.t0) if node.cpa_clear_since else "",
            "guard_active": int(node.guard_active), "guard_trips": node.guard_trips,
        })
        if self._tw is None:
            self._tw = csv.DictWriter(self._tf, fieldnames=list(row.keys()))
            self._tw.writeheader()
        self._tw.writerow(row)
        self.rows += 1
        if self.rows % 10 == 0:
            self._tf.flush()
        # statistics
        if math.isfinite(sep):
            if sep_air < self.min_sep[0]:
                self.min_sep = (sep_air, t, node.state, round(sep_air_h, 3))
            if node.state in ("TAKEOFF", "ROUTE", "LANDING", "ABORT") and sep < self.min_sep_any[0]:
                self.min_sep_any = (sep, t, node.state)
        if node.state == "ROUTE":
            if self.route_t[0] is None:
                self.route_t[0] = t
            if r is not None and r.valid and r.conflict_predicted and self.first_conflict is None:
                self.first_conflict = dict(t_s=round(t, 2), sep_m=round(r.current_distance, 3),
                                           d_cpa_m=round(r.d_cpa, 3), t_cpa_s=round(r.t_cpa, 3),
                                           v_close_ms=round(r.closing_speed, 3), shadow=bool(node.cpa_shadow))
        elif self.route_t[0] is not None and self.route_t[1] is None:
            self.route_t[1] = t

    # ------------------------------------------------------------------ end
    def close(self, node):
        """Idempotent. Flushes partial data first so it survives even if computing the summary fails."""
        if self._closed:
            return None
        self._closed = True
        for f in (self._tf, self._ef):
            try:
                f.flush()
            except Exception:
                pass
        now = self.clock()
        self.final_state = node.state
        if self.route_t[0] is not None and self.route_t[1] is None:
            self.route_t[1] = now - self.t0
        holds = [dict(drone=h[2], start_s=round(h[0], 2), end_s=None if h[1] is None else round(h[1], 2),
                      duration_s=None if h[1] is None else round(h[1] - h[0], 2)) for h in self.holds]
        fc = self.first_conflict
        ms = self.min_sep
        summary = dict(
            summary_schema=SUMMARY_SCHEMA,
            measured=True,
            completed_normally=node.state == "DONE",
            controller_faults=getattr(node, "fault_count", 0),
            controller_fault_log=list(getattr(node, "fault_log", []))[:20],
            emergency=bool(getattr(node, "emergency", False)),
            emergency_reason=getattr(node, "emergency_reason", ""),
            plan_tracking=getattr(node, "plan_tracking_summary", None),
            tactical_avoidance_trips=getattr(node, "tac_trips", 0),
            final_state=node.state, exit_code=node.exit_code,
            mission_completed=node.state == "DONE",
            routes_completed=[bool(u.route_done) for u in node.uavs],
            landed_confirmed=[bool(u.landed_confirmed) for u in node.uavs],
            min_sep_airborne_m=None if not math.isfinite(ms[0]) else round(ms[0], 3),
            min_sep_airborne_at_s=None if ms[1] is None else round(ms[1], 2),
            min_sep_airborne_state=ms[2] if len(ms) > 2 else None,
            min_sep_airborne_horizontal_m=ms[3] if len(ms) > 3 else None,
            first_conflict_prediction=fc,
            detection_lead_time_to_min_sep_s=(round(ms[1] - fc["t_s"], 2) if fc and ms[1] is not None
                                              and ms[1] >= fc["t_s"] else None),
            cpa_holds=holds, cpa_trips=node.cpa_trips, cpa_invalid_ticks=node.cpa_invalid_ticks,
            guard_trips=node.guard_trips, guard_would_trip_baseline=node.guard_would_trip,
            route_phase_s=(round(self.route_t[1] - self.route_t[0], 2) if self.route_t[0] is not None
                           and self.route_t[1] is not None else None),
            run_duration_s=round(now - self.t0, 2),
            max_position_age_in_flight_s=[round(a, 3) for a in self.max_pos_age[:len(node.uavs)]],
            event_counts=self.events_count, telemetry_rows=self.rows,
        )
        tmp = os.path.join(self.run_dir, ".summary.json.tmp")
        with open(tmp, "w") as f:
            json.dump(summary, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, os.path.join(self.run_dir, "summary.json"))     # atomic: never a half-written summary
        for f in (self._tf, self._ef):
            try:
                f.close()
            except Exception:
                pass
        return summary
