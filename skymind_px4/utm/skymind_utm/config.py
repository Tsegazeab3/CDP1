"""Paths and fixed parameters. Everything that is a policy value (separation, altitudes, zone sizes) lives here."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("SKYMIND_DATA", ROOT / "data"))
DB_PATH = DATA / "skymind.db"
KEY_PATH = DATA / "signing_key.pem"
_OSM_DIR = Path.home() / "skymind_recovery/rak_map"
_OSM_WIDE = _OSM_DIR / "city_wide/rak_city_wide_osm.json"   # city map + eastern strip to 56.020 E (around AURAK and HCT)
OSM_PATH = Path(os.environ.get("SKYMIND_OSM", _OSM_WIDE if _OSM_WIDE.exists() else _OSM_DIR / "city/rak_city_osm.json"))

# Real places that are missing from OpenStreetMap, added by hand: (amenity kind, name, lat, lon, source of the position).
EXTRA_PLACES = [
    ("university", "HCT Ras Al Khaimah (Higher Colleges of Technology)", 25.784223, 55.987419, "Google Maps pin from the user, 2026-12-08"),
]

# local tangent frame origin (centre of the Ras Al Khaimah city map, 25.745-25.815 N, 55.925-55.995 E); x = North, y = East
ORIGIN_LAT, ORIGIN_LON = 25.780, 55.960
GRID_CELL_M = 4.0                # planning grid
PLAN_EXTRA_M = 3.0               # planning inflates keep-outs by this (grid sampling, corner cutting)

# Ras Al Khaimah International Airport (OMRK). Default no-drone radius 5 km (configurable by the authority).
AIRPORT = dict(code="OMRK", name="Ras Al Khaimah International Airport", lat=25.6135, lon=55.9388, radius_m=5000.0)
AIRFIELD_BUFFER_M = 600.0        # no-drone buffer around an aerodrome boundary found in the map (Al Saqr Airfield, OMRS)
HELIPAD_RADIUS_M = 60.0          # keep-clear circle around every mapped helipad

BUILDING_MARGIN_M = 8.0          # keep-out around every building
ALT_MIN_M, ALT_MAX_M = 30.0, 120.0   # flight band above ground (120 m = 400 ft)
SEPARATION_M = 10.0              # strategic separation between approved 4-D plans
SESSION_HOURS = 12

# ---------------------------------------------------------------- live operations (Day 3+)
FLEET_KEY_PATH = DATA / "fleet_key.txt"   # shared secret of the fleet link (PX4 fleet service <-> UTM server), local only
TRACK_STALE_S = 5.0              # no telemetry for this long while airborne -> link lost (contingent)
CONTINGENCY_RADIUS_M = 150.0     # protected circle around a drone whose link is lost (planner keeps clear)
CONF_LATERAL_WARN_M = 20.0       # conformance: distance from the approved route (horizontal)
CONF_LATERAL_BAD_M = 35.0
CONF_VERTICAL_BAD_M = 12.0
CONF_TIME_WARN_S = 12.0          # conformance: behind/ahead of the approved 4-D plan (time)
CONF_TIME_BAD_S = 25.0
STRATEGIC_TIME_BUFFER_S = 10.0   # planner: a plan must stay separated even if a drone is up to this early or late
PROX_WARN_M = 30.0               # proximity alert between two airborne tracks (horizontal, vertical < PROX_VSEP_M)
PROX_ALERT_M = 15.0
PROX_VSEP_M = 10.0
LIVE_TRAIL_S = 90.0              # trail length shown on the live map
