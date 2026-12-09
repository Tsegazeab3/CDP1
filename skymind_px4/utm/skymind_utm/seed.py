"""First-run setup: authority, one demo operator with drones, one demo customer. Random passwords, written once to
data/initial_credentials.txt (readable only by you). Safe to run again: existing accounts are left alone."""
import os
import secrets

from . import airspace, audit, config, db, security
from .geo import to_ll

FLEET_CATEGORIES = ["hospital", "police", "mall", "supermarket", "civil_defence", "pharmacy", "mall", "supermarket"]


def fleet_homes():
    """One real pad per category, in the order above (different pads, spread over the city)."""
    A = airspace.get(); used = []; out = []
    for cat in FLEET_CATEGORIES:
        for name, info in A.pad_info.items():
            if info["category"] == cat and name not in used:
                used.append(name); out.append(name); break
    for name in A.pads:                      # fill up if a category is missing in the map
        if len(out) >= len(FLEET_CATEGORIES):
            break
        if name not in used:
            used.append(name); out.append(name)
    return out


def _user(conn, username, display, role, operator_id=None):
    if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
        return None
    pw = secrets.token_urlsafe(9)
    conn.execute("INSERT INTO users(username, pw_hash, display_name, role, operator_id, created_at) VALUES (?,?,?,?,?,?)",
                 (username, security.hash_password(pw), display, role, operator_id, db.now()))
    return pw


def run(conn=None, quiet=False):
    conn = conn or db.connect(); db.init(conn); airspace.ensure_airport_zone(conn)
    homes = fleet_homes()
    creds = []
    with db.tx(conn):
        pw = _user(conn, "rak.authority", "RAK Airspace Authority (demo)", "authority")
        if pw:
            creds.append(("authority", "rak.authority", pw))
        op = conn.execute("SELECT id FROM operators WHERE name = 'SkyMind Delivery'").fetchone()
        if op:
            oid = op["id"]
        else:
            oid = conn.execute("INSERT INTO operators(name, licence_no, contact, created_at) VALUES (?,?,?,?)",
                               ("SkyMind Delivery", "DEMO-RAK-0001", "ops@skymind.local", db.now())).lastrowid
            audit.log(conn, "system", "operator_registered", oid, name="SkyMind Delivery", licence_no="DEMO-RAK-0001")
        pw = _user(conn, "skymind.ops", "SkyMind Delivery", "operator", oid)
        if pw:
            creds.append(("operator", "skymind.ops", pw))
        pw = _user(conn, "customer.demo", "Demo Customer", "customer")
        if pw:
            creds.append(("customer", "customer.demo", pw))
        fleet = [("SM-PX4-01", "Holybro X500 (PX4 SITL)", "px4sitl:0"), ("SM-PX4-02", "Holybro X500 (PX4 SITL)", "px4sitl:1")]
        fleet += [(f"SM-V{k:02d}", "Delivery quad (virtual)", "virtual") for k in range(1, 7)]
        for k, (serial, model, link) in enumerate(fleet):
            if conn.execute("SELECT 1 FROM drones WHERE serial = ?", (serial,)).fetchone():
                continue
            home = homes[k % len(homes)]
            lat, lon = to_ll(*airspace.get().pads[home])
            did = conn.execute("""INSERT INTO drones(operator_id, serial, model, mass_kg, max_speed_ms, cruise_speed_ms,
                                  endurance_s, link, home_hub, lat, lon, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                               (oid, serial, model, 2.0, 15.0, 10.0, 1800.0, link, home, lat, lon, db.now())).lastrowid
            audit.log(conn, "system", "drone_registered", did, serial=serial, operator_id=oid, model=model)
    if creds:
        f = config.DATA / "initial_credentials.txt"
        with open(f, "a") as fh:
            for role, user, pw in creds:
                fh.write(f"{role:10s} {user:16s} {pw}\n")
        os.chmod(f, 0o600)
        if not quiet:
            print(f"New accounts written to {f}")
    return creds


if __name__ == "__main__":
    run()
