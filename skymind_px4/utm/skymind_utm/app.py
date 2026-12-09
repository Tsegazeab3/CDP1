"""SkyMind UTM web service (FastAPI). Run: python3 -m skymind_utm.run"""
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional, Union

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

import hmac
import os
import secrets

from . import __version__, airspace, audit, config, db, flights, live, orders, security, virtual

COOKIE = "skymind_session"
WEB = Path(__file__).parent / "web"

@asynccontextmanager
async def lifespan(app):
    conn = db.connect(); db.init(conn); airspace.ensure_airport_zone(conn)
    security.signing_key(); airspace.get(); fleet_key()
    bg = []
    if os.environ.get("SKYMIND_NO_BACKGROUND") != "1":       # tests drive the monitor and the virtual fleet by hand
        bg = [live.Monitor(), virtual.VirtualFleet(traffic=os.environ.get("SKYMIND_TRAFFIC", "1") == "1")]
        for b in bg:
            b.start()
    yield
    for b in bg:
        b.stop.set()


app = FastAPI(title="SkyMind UTM - Ras Al Khaimah", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB), name="static")


# ---------------------------------------------------------------- startup / helpers
def conn_dep():
    conn = db.open_conn()
    try:
        yield conn
    finally:
        conn.close()


def current_user(request: Request, conn=Depends(conn_dep)):
    u = security.session_user(conn, request.cookies.get(COOKIE))
    if not u:
        raise HTTPException(401, "not signed in")
    return u


def require(*roles):
    def dep(u=Depends(current_user)):
        if u["role"] not in roles:
            raise HTTPException(403, f"needs role: {' or '.join(roles)}")
        return u
    return dep


def actor(u):
    return f"{u['role']}:{u['username']}"


def public_user(u):
    return {k: u[k] for k in ("id", "username", "display_name", "role", "operator_id")}


# ---------------------------------------------------------------- auth
class Login(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=200)


_fails = {}                                   # username -> [count, first_fail_time]
LOCK_N, LOCK_S = 5, 300


@app.post("/api/login")
def login(body: Login, response: Response, conn=Depends(conn_dep)):
    k = body.username.lower(); t = time.time()
    rec = _fails.get(k)
    if rec and t - rec[1] >= LOCK_S:
        _fails.pop(k); rec = None                 # window expired: start again
    if rec and rec[0] >= LOCK_N:
        raise HTTPException(429, "too many failed attempts; wait 5 minutes")
    u = db.row(conn.execute("SELECT * FROM users WHERE lower(username) = ? AND active = 1", (k,)).fetchone())
    if not u or not security.check_password(body.password, u["pw_hash"]):
        if rec:
            rec[0] += 1
        else:
            _fails[k] = [1, t]
        audit.log(conn, "anonymous", "login_failed", k)
        raise HTTPException(401, "wrong username or password")
    _fails.pop(k, None)
    tok = security.new_session(conn, u["id"])
    audit.log(conn, actor(u), "login", u["username"])
    response.set_cookie(COOKIE, tok, httponly=True, samesite="strict", max_age=config.SESSION_HOURS * 3600)
    return public_user(u)


@app.post("/api/logout")
def logout(request: Request, response: Response, conn=Depends(conn_dep)):
    security.end_session(conn, request.cookies.get(COOKIE))
    response.delete_cookie(COOKIE)
    return {"ok": True}


@app.get("/api/me")
def me(u=Depends(current_user)):
    return public_user(u)


class Register(BaseModel):
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$")
    display_name: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=8, max_length=200)


@app.post("/api/register", status_code=201)
def register(body: Register, conn=Depends(conn_dep)):
    """Customers create their own account (operators and authority accounts are created by the authority)."""
    if conn.execute("SELECT 1 FROM users WHERE lower(username) = ?", (body.username.lower(),)).fetchone():
        raise HTTPException(409, "username already taken")
    with db.tx(conn):
        cur = conn.execute("INSERT INTO users(username, pw_hash, display_name, role, created_at) VALUES (?,?,?,?,?)",
                           (body.username, security.hash_password(body.password), body.display_name, "customer", db.now()))
        audit.log(conn, "customer:" + body.username, "register", body.username)
    return {"id": cur.lastrowid, "username": body.username}


class Location(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    name: Optional[str] = Field(default=None, max_length=80)


def _stop(x):
    return x if isinstance(x, str) else x.model_dump()



# ---------------------------------------------------------------- operators
class OperatorIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    licence_no: str = Field(min_length=2, max_length=40)
    contact: Optional[str] = Field(default=None, max_length=120)
    username: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=200)


@app.get("/api/operators")
def list_operators(u=Depends(require("authority")), conn=Depends(conn_dep)):
    return db.rows(conn.execute("""SELECT o.*, (SELECT count(*) FROM drones d WHERE d.operator_id = o.id AND d.active = 1)
                                   AS drones FROM operators o ORDER BY o.id"""))


@app.post("/api/operators", status_code=201)
def create_operator(body: OperatorIn, u=Depends(require("authority")), conn=Depends(conn_dep)):
    if conn.execute("SELECT 1 FROM operators WHERE name = ?", (body.name,)).fetchone():
        raise HTTPException(409, "operator name already registered")
    if conn.execute("SELECT 1 FROM users WHERE lower(username) = ?", (body.username.lower(),)).fetchone():
        raise HTTPException(409, "username already taken")
    with db.tx(conn):
        oid = conn.execute("INSERT INTO operators(name, licence_no, contact, created_at) VALUES (?,?,?,?)",
                           (body.name, body.licence_no, body.contact, db.now())).lastrowid
        conn.execute("""INSERT INTO users(username, pw_hash, display_name, role, operator_id, created_at)
                        VALUES (?,?,?,?,?,?)""", (body.username, security.hash_password(body.password), body.name,
                                                 "operator", oid, db.now()))
        audit.log(conn, actor(u), "operator_registered", oid, name=body.name, licence_no=body.licence_no)
    return {"id": oid}


# ---------------------------------------------------------------- drones
class DroneIn(BaseModel):
    serial: str = Field(min_length=3, max_length=40, pattern=r"^[A-Za-z0-9_.-]+$")
    model: str = Field(min_length=2, max_length=60)
    mass_kg: float = Field(gt=0, le=25)
    max_speed_ms: float = Field(gt=0, le=40)
    cruise_speed_ms: float = Field(gt=0, le=30)
    endurance_s: float = Field(gt=60, le=4 * 3600)
    link: str = Field(default="virtual", pattern=r"^(virtual|px4sitl:[0-9]{1,2})$")
    home: Union[str, Location]                 # a place name or any {lat, lon} in the covered area
    operator_id: Optional[int] = None          # authority only

    @field_validator("cruise_speed_ms")
    @classmethod
    def _cruise(cls, v, info):
        mx = info.data.get("max_speed_ms")
        if mx is not None and v > mx:
            raise ValueError("cruise speed above max speed")
        return v


def _own_operator(u, operator_id=None):
    if u["role"] == "operator":
        return u["operator_id"]
    if operator_id is None:
        raise HTTPException(422, "operator_id is required")
    return operator_id


@app.get("/api/drones")
def list_drones(u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    if u["role"] == "operator":
        return db.rows(conn.execute("SELECT * FROM drones WHERE operator_id = ? AND active = 1 ORDER BY id", (u["operator_id"],)))
    return db.rows(conn.execute("""SELECT d.*, o.name AS operator FROM drones d JOIN operators o ON o.id = d.operator_id
                                   WHERE d.active = 1 ORDER BY d.id"""))


@app.post("/api/drones", status_code=201)
def create_drone(body: DroneIn, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    oid = _own_operator(u, body.operator_id)
    if not conn.execute("SELECT 1 FROM operators WHERE id = ? AND active = 1", (oid,)).fetchone():
        raise HTTPException(404, "operator not found")
    if conn.execute("SELECT 1 FROM drones WHERE serial = ?", (body.serial,)).fetchone():
        raise HTTPException(409, "serial already registered")
    A = airspace.get()
    try:
        h = A.resolve(_stop(body.home), A.active_zones(conn, db.now(), db.now() + 3600))
    except airspace.NoRoute as e:
        raise HTTPException(422, f"home: {e}")
    with db.tx(conn):
        did = conn.execute("""INSERT INTO drones(operator_id, serial, model, mass_kg, max_speed_ms, cruise_speed_ms,
                              endurance_s, link, home_hub, lat, lon, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (oid, body.serial, body.model, body.mass_kg, body.max_speed_ms, body.cruise_speed_ms,
                            body.endurance_s, body.link, h["name"], h["lat"], h["lon"], db.now())).lastrowid
        audit.log(conn, actor(u), "drone_registered", did, serial=body.serial, operator_id=oid, model=body.model)
    return {"id": did}


class DroneStatus(BaseModel):
    status: Literal["idle", "grounded"]
    reason: str = Field(min_length=3, max_length=200)


@app.post("/api/drones/{did}/status")
def set_drone_status(did: int, body: DroneStatus, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    d = db.row(conn.execute("SELECT * FROM drones WHERE id = ? AND active = 1", (did,)).fetchone())
    if not d or (u["role"] == "operator" and d["operator_id"] != u["operator_id"]):
        raise HTTPException(404, "drone not found")
    if d["status"] in ("reserved", "flying") and body.status == "idle":
        raise HTTPException(409, f"drone is {d['status']}")
    with db.tx(conn):
        conn.execute("UPDATE drones SET status = ? WHERE id = ?", (body.status, did))
        audit.log(conn, actor(u), "drone_status", did, status=body.status, reason=body.reason)
    return {"id": did, "status": body.status}


# ---------------------------------------------------------------- airspace and zones
@app.get("/api/airspace")
def get_airspace(u=Depends(current_user), conn=Depends(conn_dep)):
    return airspace.get().geojson(conn)


@app.get("/api/places")
def get_places(u=Depends(current_user)):
    from .geo import to_ll
    A = airspace.get()
    return [dict(name=k, lat=to_ll(*v)[0], lon=to_ll(*v)[1], **A.pad_info[k]) for k, v in A.pads.items()]


@app.get("/api/locate")
def locate(lat: float, lon: float, u=Depends(current_user), conn=Depends(conn_dep)):
    """Check a clicked point: where a drone could actually land there, its name, or why not."""
    A = airspace.get()
    try:
        r = A.resolve({"lat": lat, "lon": lon}, A.active_zones(conn, db.now(), db.now() + 3600))
    except airspace.NoRoute as e:
        return {"ok": False, "reason": str(e)}
    return {"ok": True, **{k: r[k] for k in ("name", "lat", "lon", "moved_m")}}


class ZoneIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    kind: Literal["restricted", "temporary"] = "temporary"
    shape: Literal["circle", "polygon"]
    lat: Optional[float] = None
    lon: Optional[float] = None
    radius_m: Optional[float] = Field(default=None, gt=5, le=20000)
    points: Optional[list[list[float]]] = None
    floor_m: float = Field(default=0, ge=0, le=10000)
    ceiling_m: float = Field(default=10000, gt=0, le=10000)
    active_from: Optional[float] = None
    active_to: Optional[float] = None
    reason: str = Field(min_length=3, max_length=200)


@app.get("/api/zones")
def list_zones(u=Depends(current_user), conn=Depends(conn_dep)):
    zs = db.rows(conn.execute("SELECT * FROM zones WHERE active = 1 ORDER BY id"))
    for z in zs:
        z["geometry"] = json.loads(z["geometry"])
    return zs


@app.post("/api/zones", status_code=201)
def create_zone(body: ZoneIn, u=Depends(require("authority")), conn=Depends(conn_dep)):
    if body.shape == "circle":
        if body.lat is None or body.lon is None or body.radius_m is None:
            raise HTTPException(422, "circle needs lat, lon and radius_m")
        geom = dict(lat=body.lat, lon=body.lon, radius_m=body.radius_m)
    else:
        if not body.points or len(body.points) < 3 or any(len(p) != 2 for p in body.points):
            raise HTTPException(422, "polygon needs at least 3 [lat, lon] points")
        geom = dict(points=body.points)
    if body.ceiling_m <= body.floor_m:
        raise HTTPException(422, "ceiling must be above floor")
    if body.active_from and body.active_to and body.active_to <= body.active_from:
        raise HTTPException(422, "active_to must be after active_from")
    with db.tx(conn):
        zid = conn.execute("""INSERT INTO zones(kind, name, shape, geometry, floor_m, ceiling_m, active_from, active_to,
                              reason, created_by, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                           (body.kind, body.name, body.shape, db.dumps(geom), body.floor_m, body.ceiling_m,
                            body.active_from, body.active_to, body.reason, u["id"], db.now())).lastrowid
        audit.log(conn, actor(u), "zone_created", zid, name=body.name, shape=body.shape, reason=body.reason)
    affected = []
    if not body.active_from or body.active_from <= db.now() + 1:
        affected = live.zone_created(conn, zid, actor(u))      # airborne flights crossing it are re-routed now
    return {"id": zid, "affected": affected}


@app.delete("/api/zones/{zid}")
def delete_zone(zid: int, u=Depends(require("authority")), conn=Depends(conn_dep)):
    z = db.row(conn.execute("SELECT * FROM zones WHERE id = ? AND active = 1", (zid,)).fetchone())
    if not z:
        raise HTTPException(404, "zone not found")
    if z["kind"] == "airport":
        raise HTTPException(409, "the airport zone cannot be removed")
    with db.tx(conn):
        conn.execute("UPDATE zones SET active = 0 WHERE id = ?", (zid,))
        audit.log(conn, actor(u), "zone_removed", zid, name=z["name"])
    return {"ok": True}


# ---------------------------------------------------------------- flights
class FlightIn(BaseModel):
    drone_id: int
    stops: list[Union[str, Location]] = Field(min_length=1, max_length=5)   # destinations; the origin is the drone
    depart_at: Optional[float] = None
    priority: Literal["normal", "medical", "emergency"] = "normal"
    alt_m: Optional[float] = None              # request one altitude layer (40, 55, 70 or 85 m); default: any


@app.post("/api/flights", status_code=201)
def create_flight(body: FlightIn, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    if body.priority == "emergency" and u["role"] != "authority":
        raise HTTPException(403, "only the authority can file emergency flights")
    try:
        return flights.request_flight(conn, u, body.drone_id, [_stop(x) for x in body.stops], body.depart_at, body.priority,
                                      alt_m=body.alt_m)
    except LookupError as e:
        raise HTTPException(404, str(e))


@app.get("/api/flights")
def list_flights(state: Optional[str] = None, limit: int = 100, u=Depends(require("authority", "operator")),
                 conn=Depends(conn_dep)):
    q = "SELECT f.*, d.serial FROM flights f JOIN drones d ON d.id = f.drone_id WHERE 1 = 1"; a = []
    if u["role"] == "operator":
        q += " AND f.operator_id = ?"; a.append(u["operator_id"])
    if state == "live":
        q += f" AND f.state IN ({','.join('?' * len(flights.LIVE_STATES))})"; a += list(flights.LIVE_STATES)
    elif state:
        q += " AND f.state = ?"; a.append(state)
    q += " ORDER BY f.created_at DESC LIMIT ?"; a.append(max(1, min(limit, 1000)))
    return [flights.public(f) for f in db.rows(conn.execute(q, a))]


def _flight_for(u, conn, fid):
    f = db.row(conn.execute("SELECT f.*, d.serial FROM flights f JOIN drones d ON d.id = f.drone_id WHERE f.id = ?",
                            (fid,)).fetchone())
    if not f or (u["role"] == "operator" and f["operator_id"] != u["operator_id"]):
        raise HTTPException(404, "flight not found")
    return f


@app.get("/api/flights/{fid}")
def get_flight(fid: str, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    return flights.public(_flight_for(u, conn, fid))


class Reason(BaseModel):
    reason: str = Field(min_length=3, max_length=200)


@app.post("/api/flights/{fid}/cancel")
def cancel_flight(fid: str, body: Reason, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    _flight_for(u, conn, fid)
    try:
        return flights.cancel(conn, fid, actor(u), body.reason)
    except ValueError as e:
        raise HTTPException(409, str(e))


class ReceiptCheck(BaseModel):
    receipt: dict
    signature: str


@app.post("/api/receipts/verify")
def verify_receipt(body: ReceiptCheck):
    """Anyone (e.g. police on the ground) can check that an approval is genuine and unaltered."""
    return {"valid": flights.verify_receipt(body.receipt, body.signature)}


# ---------------------------------------------------------------- orders
class OrderIn(BaseModel):
    pickup: Union[str, Location]
    dropoff: Union[str, Location]
    item: str = Field(default="Parcel", min_length=1, max_length=80)
    mass_kg: float = Field(default=0.5, gt=0, le=10)
    priority: Literal["normal", "medical"] = "normal"


@app.post("/api/orders", status_code=201)
def create_order(body: OrderIn, u=Depends(require("customer")), conn=Depends(conn_dep)):
    try:
        return orders.place(conn, u, _stop(body.pickup), _stop(body.dropoff), body.item, body.mass_kg, body.priority)
    except orders.OrderError as e:
        raise HTTPException(422, str(e))


@app.get("/api/orders")
def list_orders(u=Depends(current_user), conn=Depends(conn_dep)):
    if u["role"] == "customer":
        rs = conn.execute("SELECT * FROM orders WHERE customer_id = ? ORDER BY id DESC LIMIT 100", (u["id"],))
    else:
        rs = conn.execute("SELECT * FROM orders ORDER BY id DESC LIMIT 300")
    out = []
    for o in db.rows(rs):
        o = orders.public(o)
        if o["flight_id"]:
            f = flights.get(conn, o["flight_id"])
            o["flight"] = {k: f[k] for k in ("id", "state", "serial", "alt_m", "depart_at", "arrive_at", "receipt", "stops", "reason")}
        out.append(o)
    return out


@app.post("/api/orders/{oid}/cancel")
def cancel_order(oid: int, u=Depends(require("customer", "authority")), conn=Depends(conn_dep)):
    o = orders.get(conn, oid)
    if not o or (u["role"] == "customer" and o["customer_id"] != u["id"]):
        raise HTTPException(404, "order not found")
    try:
        return orders.cancel(conn, oid, actor(u))
    except ValueError as e:
        raise HTTPException(409, str(e))


# ---------------------------------------------------------------- live operations
@app.get("/api/live")
def get_live(u=Depends(current_user), conn=Depends(conn_dep)):
    """The live picture: tracks (registered, virtual and detected), live flights with routes, alerts and events."""
    return live.snapshot(conn, u)


class CommandIn(BaseModel):
    action: Literal["hold", "resume", "land_now", "return"]
    reason: Optional[str] = Field(default=None, max_length=200)


@app.post("/api/flights/{fid}/command")
def flight_command(fid: str, body: CommandIn, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    _flight_for(u, conn, fid)
    try:
        return live.command(conn, fid, body.action, actor(u), body.reason)
    except LookupError as e:
        raise HTTPException(404, str(e))
    except (ValueError, flights.Rejected, airspace.NoRoute) as e:
        raise HTTPException(409, str(e))


@app.post("/api/airspace/close")
def airspace_close(body: Reason, u=Depends(require("authority")), conn=Depends(conn_dep)):
    return {"affected": live.close_airspace(conn, actor(u), body.reason)}


@app.post("/api/airspace/reopen")
def airspace_reopen(u=Depends(require("authority")), conn=Depends(conn_dep)):
    return live.reopen_airspace(conn, actor(u))


@app.get("/api/alerts")
def get_alerts(limit: int = 100, u=Depends(require("authority", "operator")), conn=Depends(conn_dep)):
    return db.rows(conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (max(1, min(limit, 1000)),)))


# ---------------------------------------------------------------- fleet link (PX4 fleet service on this machine)
_fleet_key = None


def fleet_key():
    """Shared secret of the fleet link, created on first start (data/fleet_key.txt, readable only by this user)."""
    global _fleet_key
    if _fleet_key is None:
        p = config.FLEET_KEY_PATH
        if not p.exists():
            config.DATA.mkdir(parents=True, exist_ok=True)
            p.write_text(secrets.token_urlsafe(32)); os.chmod(p, 0o600)
        _fleet_key = p.read_text().strip()
    return _fleet_key


def fleet_auth(request: Request):
    k = request.headers.get("x-fleet-key", "")
    if not hmac.compare_digest(k, fleet_key()):
        raise HTTPException(401, "fleet key required")
    return True


@app.get("/api/fleet/tasks")
def fleet_tasks(ok=Depends(fleet_auth), conn=Depends(conn_dep)):
    """Live flights of the PX4 drones with their signed receipts (the fleet verifies each signature before flying it),
    plus every other live track (virtual and detected drones) for the onboard tactical layer."""
    rs = db.rows(conn.execute(
        f"""SELECT f.id, f.state, f.hold, f.amendment, f.leg, f.depart_at, f.receipt, f.signature, f.priority,
                   d.serial, d.link FROM flights f JOIN drones d ON d.id = f.drone_id
            WHERE d.link LIKE 'px4sitl:%' AND f.state IN ({','.join('?' * len(flights.LIVE_STATES))})""", flights.LIVE_STATES))
    for r in rs:
        r["receipt"] = json.loads(r["receipt"]); r["instance"] = int(r["link"].split(":")[1])
    drones = db.rows(conn.execute("SELECT serial, link, home_hub, lat, lon, status FROM drones WHERE active = 1 AND link LIKE 'px4sitl:%'"))
    t = db.now()
    with live._lock:
        traffic = [dict(key=tr["key"], source=tr["source"], lat=tr["lat"], lon=tr["lon"], alt=tr["alt"], vn=tr["vn"],
                        ve=tr["ve"], vd=tr["vd"], age=round(t - tr["rx"], 2))
                   for tr in live.TRACKS.values() if tr["source"] == "virtual" and t - tr["rx"] < 3.0]
    return {"t": t, "tasks": rs, "drones": drones, "traffic": traffic, "airspace_closed": flights.airspace_closed(conn)}


class FleetReport(BaseModel):
    reports: list[dict] = Field(default_factory=list, max_length=50)
    events: list[dict] = Field(default_factory=list, max_length=50)


@app.post("/api/fleet/report")
def fleet_report(body: FleetReport, ok=Depends(fleet_auth), conn=Depends(conn_dep)):
    n = live.ingest(conn, body.reports, "px4")
    out = []
    for e in body.events:
        if e.get("flight_id") and e.get("kind"):
            f = live.flight_event(conn, e["flight_id"], e["kind"], e.get("serial", "?"), e.get("detail"))
            out.append(f["state"] if f else None)
        elif e.get("kind") == "log":
            with db.tx(conn):
                live.event(conn, e.get("type", "fleet"), str(e.get("text", ""))[:300], e.get("flight_id_ref"),
                           e.get("serial"), e.get("severity", "info") if e.get("severity") in ("info", "warn", "alert") else "info")
    return {"accepted": n, "events": out}


# ---------------------------------------------------------------- audit and keys
@app.get("/api/audit")
def get_audit(limit: int = 200, u=Depends(require("authority")), conn=Depends(conn_dep)):
    limit = max(1, min(limit, 2000))
    rs = db.rows(conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)))
    for r in rs:
        r["detail"] = json.loads(r["detail"])
    return rs


@app.get("/api/audit/verify")
def verify_audit(u=Depends(require("authority")), conn=Depends(conn_dep)):
    return audit.verify(conn)


@app.get("/api/public-key")
def public_key():
    return {"algorithm": "Ed25519", "public_key_pem": security.public_key_pem()}


@app.get("/api/health")
def health(conn=Depends(conn_dep)):
    return {"ok": True, "version": __version__, "time": db.now(),
            "flights_active": conn.execute("SELECT count(*) FROM flights WHERE state IN ('accepted','activated','nonconforming','contingent')").fetchone()[0]}


# ---------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(WEB / "login.html")


@app.get("/app")
def app_page(request: Request, conn=Depends(conn_dep)):
    u = security.session_user(conn, request.cookies.get(COOKIE))
    if not u:
        return RedirectResponse("/")
    return FileResponse(WEB / f"{u['role']}.html")
