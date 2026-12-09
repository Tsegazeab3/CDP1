"""SQLite storage. One file; WAL mode so the web server, telemetry and dispatcher can share it."""
import json
import sqlite3
import threading
import time

from . import simclock

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS operators (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, licence_no TEXT NOT NULL, contact TEXT,
  active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE, pw_hash TEXT NOT NULL, display_name TEXT NOT NULL,
  role TEXT NOT NULL CHECK (role IN ('authority','operator','customer')),
  operator_id INTEGER REFERENCES operators(id), active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
  token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created_at REAL NOT NULL, expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS drones (
  id INTEGER PRIMARY KEY, operator_id INTEGER NOT NULL REFERENCES operators(id), serial TEXT NOT NULL UNIQUE,
  model TEXT NOT NULL, mass_kg REAL NOT NULL, max_speed_ms REAL NOT NULL, cruise_speed_ms REAL NOT NULL,
  endurance_s REAL NOT NULL, link TEXT NOT NULL DEFAULT 'virtual',
  status TEXT NOT NULL DEFAULT 'idle' CHECK (status IN ('idle','reserved','flying','grounded')),
  home_hub TEXT, lat REAL, lon REAL, active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS zones (
  id INTEGER PRIMARY KEY, kind TEXT NOT NULL CHECK (kind IN ('airport','restricted','temporary')),
  name TEXT NOT NULL, shape TEXT NOT NULL CHECK (shape IN ('circle','polygon')), geometry TEXT NOT NULL,
  floor_m REAL NOT NULL DEFAULT 0, ceiling_m REAL NOT NULL DEFAULT 10000, active_from REAL, active_to REAL,
  reason TEXT, created_by INTEGER REFERENCES users(id), active INTEGER NOT NULL DEFAULT 1, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS flights (
  id TEXT PRIMARY KEY, operator_id INTEGER NOT NULL REFERENCES operators(id), drone_id INTEGER NOT NULL REFERENCES drones(id),
  state TEXT NOT NULL CHECK (state IN ('proposed','accepted','rejected','activated','nonconforming','contingent','ended','cancelled')),
  priority TEXT NOT NULL DEFAULT 'normal' CHECK (priority IN ('normal','medical','emergency')),
  origin TEXT NOT NULL, destination TEXT NOT NULL, plan TEXT, alt_m REAL, depart_at REAL, arrive_at REAL,
  reason TEXT, receipt TEXT, signature TEXT, order_id INTEGER, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS flights_state ON flights(state);
CREATE TABLE IF NOT EXISTS orders (
  id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES users(id), pickup TEXT NOT NULL, dropoff TEXT NOT NULL,
  priority TEXT NOT NULL DEFAULT 'normal' CHECK (priority IN ('normal','medical')), item TEXT, mass_kg REAL NOT NULL DEFAULT 0.5,
  state TEXT NOT NULL CHECK (state IN ('placed','scheduled','in_flight','delivered','failed','cancelled')),
  flight_id TEXT, note TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS telemetry (
  id INTEGER PRIMARY KEY, drone_id INTEGER NOT NULL, flight_id TEXT, t REAL NOT NULL, lat REAL NOT NULL, lon REAL NOT NULL,
  alt_m REAL NOT NULL, vn REAL, ve REAL, vd REAL, battery REAL, source TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS telemetry_drone_t ON telemetry(drone_id, t);
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY, t REAL NOT NULL, kind TEXT NOT NULL, severity TEXT NOT NULL CHECK (severity IN ('info','warn','alert')),
  key TEXT NOT NULL, flight_id TEXT, drone TEXT, other TEXT, text TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1,
  cleared_at REAL, value REAL);
CREATE INDEX IF NOT EXISTS alerts_active ON alerts(active, key);
CREATE TABLE IF NOT EXISTS commands (
  id INTEGER PRIMARY KEY, t REAL NOT NULL, flight_id TEXT, action TEXT NOT NULL, by TEXT NOT NULL, reason TEXT,
  result TEXT);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY, t REAL NOT NULL, actor TEXT NOT NULL, kind TEXT NOT NULL, subject TEXT, detail TEXT NOT NULL,
  prev_hash TEXT NOT NULL, hash TEXT NOT NULL);
"""

_local = threading.local()


def connect(path=None):
    """One connection per thread (sqlite3 connections must not be shared between threads)."""
    path = str(path or config.DB_PATH)
    cache = getattr(_local, "conns", None)
    if cache is None:
        cache = _local.conns = {}
    conn = cache.get(path)
    if conn is None:
        config.DATA.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10, isolation_level=None)   # autocommit; explicit BEGIN for transactions
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL"); conn.execute("PRAGMA foreign_keys=ON"); conn.execute("PRAGMA busy_timeout=10000")
        cache[path] = conn
    return conn


def open_conn(path=None):
    """A fresh connection usable from any thread (one per web request; the caller closes it)."""
    config.DATA.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path or config.DB_PATH), timeout=10, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON"); conn.execute("PRAGMA busy_timeout=10000")
    return conn


FLIGHT_COLUMNS = {"actual_depart": "REAL", "amendment": "INTEGER NOT NULL DEFAULT 0", "hold": "INTEGER NOT NULL DEFAULT 0",
                  "leg": "INTEGER NOT NULL DEFAULT 0", "ended_at": "REAL"}


def init(conn):
    conn.executescript(SCHEMA)
    have = {r["name"] for r in conn.execute("PRAGMA table_info(flights)")}
    for c, typ in FLIGHT_COLUMNS.items():           # columns added after Day 2 (live operations)
        if c not in have:
            conn.execute(f"ALTER TABLE flights ADD COLUMN {c} {typ}")
    conn.execute("INSERT OR IGNORE INTO meta(k, v) VALUES ('schema_version', '1')")


def now():
    """SkyMind time: wall clock, or the simulation clock when SKYMIND_CLOCK=sim (see simclock.py)."""
    return simclock.now()


def row(r):
    return dict(r) if r is not None else None


def rows(rs):
    return [dict(r) for r in rs]


def dumps(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


class tx:
    """with tx(conn): ... -> BEGIN IMMEDIATE / COMMIT (ROLLBACK on error)."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        self.conn.execute("BEGIN IMMEDIATE")
        return self.conn

    def __exit__(self, et, ev, tb):
        self.conn.execute("ROLLBACK" if et else "COMMIT")
        return False
