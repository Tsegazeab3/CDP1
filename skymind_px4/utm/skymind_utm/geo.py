"""Local tangent-plane conversion (equirectangular with the WGS84 radii of curvature at the map origin).

North uses the meridional radius M and east the prime-vertical radius N at 25.78 N. (Until 2026-12-08 both used the
equatorial radius, which made north-south distances 0.48 % too long - about 5 m per km; found when PX4's GPS put the
Gazebo drones up to 8.8 m from their pads.) Remaining error over the 10 km map: well under 1 m."""
import math

from .config import ORIGIN_LAT, ORIGIN_LON

R = 6378137.0                       # WGS84 semi-major axis (also used by haversine)
_E2 = 6.69437999014e-3              # WGS84 first eccentricity squared
_S = math.sin(math.radians(ORIGIN_LAT))
R_M = R * (1 - _E2) / (1 - _E2 * _S * _S) ** 1.5      # meridional radius of curvature
R_N = R / math.sqrt(1 - _E2 * _S * _S)                # prime-vertical radius of curvature
K_N = math.radians(1) * R_M
K_E = math.radians(1) * R_N * math.cos(math.radians(ORIGIN_LAT))


def to_ne(lat, lon):
    return (lat - ORIGIN_LAT) * K_N, (lon - ORIGIN_LON) * K_E


def to_ll(n, e):
    return ORIGIN_LAT + n / K_N, ORIGIN_LON + e / K_E


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def point_in_polygon(p, poly):
    x, y = p; inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def dist_point_segment(p, a, b):
    ax, ay = a; bx, by = b; px, py = p
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def dist_point_polygon(p, poly):
    if point_in_polygon(p, poly):
        return 0.0
    return min(dist_point_segment(p, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))
