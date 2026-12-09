"""Demo fleet for the Ras Al Khaimah UTM: six PX4 SITL x500 drones (five registered delivery drones + one UNREGISTERED
'rogue' drone that ignores SkyMind) and six virtual drones.

    python3 -m skymind_utm.demo poses     -> Gazebo spawn poses "E,N;E,N;..." for the six PX4 instances (instance order)
    python3 -m skymind_utm.demo reset     -> clear flights/orders/telemetry/alerts/commands; put every drone on its home
                                             pad (accounts and the audit chain are kept; the reset itself is audited)
"""
import json
import sys

from . import airspace, audit, config, db
from .geo import to_ll

PX4_CRUISE_MS = 12.0            # PX4 default MPC_XY_VEL_MAX; chosen for the demo (see the UTM notes)
VIRTUAL_CRUISE_MS = 12.0

# (serial, model, link, home pad)
PX4_FLEET = [
    ("SM-PX4-01", "Holybro X500 (PX4 SITL)", "px4sitl:0", "Al Manar Mall"),
    ("SM-PX4-02", "Holybro X500 (PX4 SITL)", "px4sitl:1", "HCT Ras Al Khaimah (Higher Colleges of Technology)"),
    ("SM-PX4-03", "Holybro X500 (PX4 SITL)", "px4sitl:2", "Hospital Ibrahim bin Hamad Obaidullah"),
    ("SM-PX4-04", "Holybro X500 (PX4 SITL)", "px4sitl:3", "Lulu Center"),
    ("SM-PX4-05", "Holybro X500 (PX4 SITL)", "px4sitl:4", "Saad Bin Jubair School"),
]
# PX4 instance 5: not registered with SkyMind. Flown by a script (fleet --rogue); SkyMind only sees it as a detected track.
ROGUE = dict(instance=5, label="UNKNOWN-1", home="Ras Al Khaimah American Academy")
VIRTUAL_FLEET = [
    ("SM-V01", "RAK Hospital"), ("SM-V02", "RAK Mall"), ("SM-V03", "Al Naeem Mall"),
    ("SM-V04", "Carrefour"), ("SM-V05", "Al Zahrawi Hospital"), ("SM-V06", "Mamourah Police Office"),
]


def pad_ne(name):
    return airspace.get().pads[name]


def poses():
    """Gazebo poses (x = East, y = North, metres from the world origin = UTM origin) in PX4 instance order."""
    homes = [h for *_, h in PX4_FLEET] + [ROGUE["home"]]
    return ";".join(f"{pad_ne(h)[1]:.1f},{pad_ne(h)[0]:.1f}" for h in homes)


def reset(conn=None):
    conn = conn or db.connect(); db.init(conn)
    op = conn.execute("SELECT id FROM operators WHERE name = 'SkyMind Delivery'").fetchone()
    if not op:
        from . import seed
        seed.run(conn, quiet=True)
        op = conn.execute("SELECT id FROM operators WHERE name = 'SkyMind Delivery'").fetchone()
    oid = op["id"]
    with db.tx(conn):
        for t in ("telemetry", "alerts", "commands", "orders", "flights"):
            conn.execute(f"DELETE FROM {t}")
        conn.execute("DELETE FROM zones")              # re-seeded below from the current map (helipads are numbered)
        conn.execute("DELETE FROM meta WHERE k = 'airspace_closed'")     # the demo starts with the airspace open
        airspace.ensure_airport_zone(conn)
        fleet = [(s, m, l, h, PX4_CRUISE_MS) for s, m, l, h in PX4_FLEET]
        fleet += [(s, "Delivery quad (virtual)", "virtual", h, VIRTUAL_CRUISE_MS) for s, h in VIRTUAL_FLEET]
        keep = [f[0] for f in fleet]
        conn.execute(f"UPDATE drones SET active = 0 WHERE serial NOT IN ({','.join('?' * len(keep))})", keep)
        for serial, model, link, home, cruise in fleet:
            lat, lon = to_ll(*pad_ne(home))
            if conn.execute("SELECT 1 FROM drones WHERE serial = ?", (serial,)).fetchone():
                conn.execute("""UPDATE drones SET model=?, link=?, home_hub=?, lat=?, lon=?, status='idle', cruise_speed_ms=?,
                                max_speed_ms=15.0, endurance_s=1800.0, active=1, operator_id=? WHERE serial=?""",
                             (model, link, home, lat, lon, cruise, oid, serial))
            else:
                conn.execute("""INSERT INTO drones(operator_id, serial, model, mass_kg, max_speed_ms, cruise_speed_ms,
                                endurance_s, link, home_hub, lat, lon, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                             (oid, serial, model, 2.0, 15.0, cruise, 1800.0, link, home, lat, lon, db.now()))
        audit.log(conn, "system", "demo_reset", None, px4=[f[0] for f in PX4_FLEET], virtual=[f[0] for f in VIRTUAL_FLEET])
    return keep


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "poses":
        print(poses())
    elif cmd == "reset":
        print(json.dumps(reset()))
    else:
        print(__doc__)
