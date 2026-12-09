"""Coordinates for the fleet service.

* Shared frame = the UTM server's frame (equirectangular, origin 25.780 N 55.960 E, x = North, y = East, metres); every
  drone, plan and track is compared in it.
* PX4 local frame = North/East/Down from the vehicle's EKF origin (ref_lat, ref_lon from vehicle_local_position).
  PX4 converts with an azimuthal equidistant projection (lib/geo map_projection); the same maths is used here, so a
  target converted with project() lands where PX4 (and QGroundControl) put that latitude/longitude.
"""
import math

ORIGIN_LAT, ORIGIN_LON = 25.780, 55.960          # must equal skymind_utm.config ORIGIN_LAT/LON
R_UTM = 6378137.0                                # WGS84; same formulas as skymind_utm.geo (must stay identical)
_E2 = 6.69437999014e-3
_S = math.sin(math.radians(ORIGIN_LAT))
K_N = math.radians(1) * R_UTM * (1 - _E2) / (1 - _E2 * _S * _S) ** 1.5
K_E = math.radians(1) * R_UTM / math.sqrt(1 - _E2 * _S * _S) * math.cos(math.radians(ORIGIN_LAT))
R_PX4 = 6371000.0                                # PX4 CONSTANTS_RADIUS_OF_EARTH


def to_ne(lat, lon):
    return (lat - ORIGIN_LAT) * K_N, (lon - ORIGIN_LON) * K_E


def to_ll(n, e):
    return ORIGIN_LAT + n / K_N, ORIGIN_LON + e / K_E


def px4_project(ref_lat, ref_lon, lat, lon):
    """lat/lon -> PX4 local (x North, y East) relative to the EKF origin (azimuthal equidistant)."""
    la0, lo0 = math.radians(ref_lat), math.radians(ref_lon)
    la, lo = math.radians(lat), math.radians(lon)
    sin0, cos0 = math.sin(la0), math.cos(la0)
    sinl, cosl = math.sin(la), math.cos(la)
    cos_d = math.cos(lo - lo0)
    arg = max(-1.0, min(1.0, sin0 * sinl + cos0 * cosl * cos_d))
    c = math.acos(arg)
    k = c / math.sin(c) if abs(c) > 1e-12 else 1.0
    x = k * (cos0 * sinl - sin0 * cosl * cos_d) * R_PX4
    y = k * cosl * math.sin(lo - lo0) * R_PX4
    return x, y


def px4_reproject(ref_lat, ref_lon, x, y):
    """PX4 local (x North, y East) -> lat/lon (inverse of px4_project)."""
    la0, lo0 = math.radians(ref_lat), math.radians(ref_lon)
    xr, yr = x / R_PX4, y / R_PX4
    c = math.hypot(xr, yr)
    if c < 1e-12:
        return ref_lat, ref_lon
    sin_c, cos_c = math.sin(c), math.cos(c)
    la = math.asin(cos_c * math.sin(la0) + (xr * sin_c * math.cos(la0)) / c)
    lo = lo0 + math.atan2(yr * sin_c, c * math.cos(la0) * cos_c - xr * math.sin(la0) * sin_c)
    return math.degrees(la), math.degrees(lo)
