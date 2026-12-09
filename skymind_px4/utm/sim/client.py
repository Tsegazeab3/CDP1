"""Small command-line client for the UTM website API (used by the demo scripts): sign in as a role, then call endpoints."""
import json
import sys
import urllib.request
from http.cookiejar import CookieJar
from pathlib import Path

BASE = "http://127.0.0.1:8800"
CRED = Path(__file__).resolve().parent.parent / "data" / "initial_credentials.txt"


class Client:
    def __init__(self, role):
        self.op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))
        for line in CRED.read_text().splitlines():
            p = line.split()
            if p and p[0] == role:
                self.call("POST", "/api/login", {"username": p[1], "password": p[2]})
                return
        raise SystemExit(f"no credentials for {role}")

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        rq = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
        try:
            with self.op.open(rq, timeout=60) as r:
                t = r.read()
        except urllib.error.HTTPError as e:
            raise SystemExit(f"{method} {path}: {e.code} {e.read().decode()[:300]}")
        return json.loads(t) if t else None

    def drone_id(self, serial):
        return next(d["id"] for d in self.call("GET", "/api/drones") if d["serial"] == serial)

    def fly(self, serial, stops, **kw):
        return self.call("POST", "/api/flights", {"drone_id": self.drone_id(serial), "stops": stops, **kw})


if __name__ == "__main__":                # python3 sim/client.py operator fly SM-PX4-02 "American University of Ras Al Khaimah"
    c = Client(sys.argv[1])
    if sys.argv[2] == "fly":
        f = c.fly(sys.argv[3], sys.argv[4:])
        print(json.dumps({k: f.get(k) for k in ("id", "state", "reason", "alt_m", "depart_at", "arrive_at")}, indent=1))
    else:
        print(json.dumps(c.call(sys.argv[2], sys.argv[3], json.loads(sys.argv[4]) if len(sys.argv) > 4 else None), indent=1)[:3000])
