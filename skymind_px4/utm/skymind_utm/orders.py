"""Delivery orders: customer picks any pickup and drop-off in the covered area; the dispatcher tries the nearest free
drones and asks the traffic-management planner for an approved flight [drone position -> pickup -> drop-off]."""
import json
import math

from . import airspace, audit, db, flights
from .geo import to_ne

MAX_PAYLOAD_KG = 2.5
TRY_DRONES = 4
SYSTEM = dict(role="system", username="dispatcher", operator_id=None)


class OrderError(Exception):
    pass


def public(o):
    if o is None:
        return None
    o = dict(o)
    o["pickup"] = json.loads(o["pickup"]); o["dropoff"] = json.loads(o["dropoff"])
    return o


def get(conn, oid):
    return public(db.row(conn.execute("SELECT * FROM orders WHERE id = ?", (oid,)).fetchone()))


def place(conn, customer, pickup, dropoff, item, mass_kg, priority):
    if mass_kg > MAX_PAYLOAD_KG:
        raise OrderError(f"parcel too heavy ({mass_kg} kg, maximum {MAX_PAYLOAD_KG} kg)")
    A = airspace.get(); t = db.now()
    zones = A.active_zones(conn, t, t + 3600)
    try:
        p = A.resolve(pickup, zones); d = A.resolve(dropoff, zones)
    except airspace.NoRoute as e:
        raise OrderError(str(e))
    if math.dist((p["n"], p["e"]), (d["n"], d["e"])) < 50:
        raise OrderError("pickup and drop-off are less than 50 m apart")
    keep = lambda r: dict(name=r["name"], lat=r["lat"], lon=r["lon"], moved_m=r["moved_m"])
    with db.tx(conn):
        oid = conn.execute("""INSERT INTO orders(customer_id, pickup, dropoff, priority, item, mass_kg, state, note, created_at,
                              updated_at) VALUES (?,?,?,?,?,?,'placed','waiting for a drone',?,?)""",
                           (customer["id"], json.dumps(keep(p)), json.dumps(keep(d)), priority, item, mass_kg, t, t)).lastrowid
        audit.log(conn, f"customer:{customer['username']}", "order_placed", oid, pickup=p["name"], dropoff=d["name"],
                  priority=priority)
    dispatch(conn, oid)
    return get(conn, oid)


def dispatch(conn, oid):
    """Try to get an approved flight for a placed order. Leaves it 'placed' if every drone is busy."""
    o = get(conn, oid)
    if o["state"] != "placed":
        return o
    pick = o["pickup"]; pn, pe = to_ne(pick["lat"], pick["lon"])
    idle = db.rows(conn.execute("SELECT * FROM drones WHERE active = 1 AND status = 'idle' AND lat IS NOT NULL"))
    idle.sort(key=lambda d: math.dist(to_ne(d["lat"], d["lon"]), (pn, pe)))
    reasons = []
    for d in idle[:TRY_DRONES]:
        stops = [{"lat": pick["lat"], "lon": pick["lon"], "name": pick["name"]},
                 {"lat": o["dropoff"]["lat"], "lon": o["dropoff"]["lon"], "name": o["dropoff"]["name"]}]
        f = flights.request_flight(conn, SYSTEM, d["id"], stops, priority=o["priority"], order_id=oid, who="system:dispatcher")
        if f["state"] == "accepted":
            with db.tx(conn):
                conn.execute("UPDATE orders SET state = 'scheduled', flight_id = ?, note = ?, updated_at = ? WHERE id = ?",
                             (f["id"], f"drone {d['serial']} assigned", db.now(), oid))
                audit.log(conn, "system:dispatcher", "order_scheduled", oid, flight=f["id"], drone=d["serial"])
            return get(conn, oid)
        reasons.append(f"{d['serial']}: {f['reason']}")
    if idle and len(reasons) == min(len(idle), TRY_DRONES):
        # every candidate was refused for a reason that waiting for another drone will not fix -> tell the customer
        if all("no conflict-free slot" not in r for r in reasons):
            with db.tx(conn):
                conn.execute("UPDATE orders SET state = 'failed', note = ?, updated_at = ? WHERE id = ?",
                             (reasons[0].split(": ", 1)[1], db.now(), oid))
                audit.log(conn, "system:dispatcher", "order_failed", oid, reasons=reasons)
            return get(conn, oid)
    with db.tx(conn):
        conn.execute("UPDATE orders SET note = ?, updated_at = ? WHERE id = ?",
                     ("waiting for a free drone" if not idle else "waiting for a free slot in the airspace", db.now(), oid))
    return get(conn, oid)


def cancel(conn, oid, who):
    o = get(conn, oid)
    if not o:
        raise LookupError("order not found")
    if o["state"] == "placed":
        with db.tx(conn):
            conn.execute("UPDATE orders SET state = 'cancelled', note = 'cancelled by customer', updated_at = ? WHERE id = ?",
                         (db.now(), oid))
            audit.log(conn, who, "order_cancelled", oid)
    elif o["state"] == "scheduled":
        flights.cancel(conn, o["flight_id"], who, "order cancelled by customer")
    else:
        raise ValueError(f"order is {o['state']}; it can no longer be cancelled")
    return get(conn, oid)
