"""Run the SkyMind UTM demo and record the website (customer, operator, authority pages) while the PX4 drones fly.

The customer and the airspace authority use the real web pages (typing, clicking the map, pressing the buttons); the
operator's bookings go through the same API the operator page uses. Every action is written to timeline.json with its
wall-clock time, so the video can be cut to the right moments and the captions can quote measured numbers.

    python3 sim/record_demo.py --out DIR --ctl CTL.json
"""
import argparse
import json
import math
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "venvs" / "webpkgs"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from playwright.sync_api import sync_playwright   # noqa: E402

import scenario as SC                              # noqa: E402
from client import Client                          # noqa: E402
from shot import login                             # noqa: E402

VW, VH = 1600, 664
TL = []


def mark(kind, **kw):
    TL.append(dict(t=time.time(), sim=SC.simclock.now(), kind=kind, **kw))
    print(f"{time.strftime('%H:%M:%S')} [record] {kind} {kw if kw else ''}", flush=True)


def fly_to(page, lat, lon, zoom, dur=1.5):
    page.evaluate(f"M.m.flyTo([{lat}, {lon}], {zoom}, {{duration: {dur}}})")


def fit(page, pts, pad=0.25, max_zoom=16.5, dur=1.5):
    page.evaluate(f"M.m.flyToBounds(L.latLngBounds({json.dumps(pts)}).pad({pad}), {{duration: {dur}, maxZoom: {max_zoom}}})")


def click_live(page, fid, what):
    """Click a button of the live flights table (redrawn every second, so the click is done inside the page at once)."""
    sel = f"button[onclick=\"cmd('{fid}','{what}')\"]"
    page.wait_for_selector(sel, timeout=30000)
    page.evaluate("s => document.querySelector(s).click()", sel)


def side_top(page):
    page.evaluate("document.querySelector('.side').scrollTo({top: 0, behavior: 'smooth'})")


def track_pair(page, S, keys, X, seconds, until=None):
    """Keep the map framed on two drones (and the crossing point) for `seconds` of wall time, or until until() is true
    (then 12 s more)."""
    t0 = SC.simclock.now(); t_done = None            # SkyMind (simulation) seconds
    while SC.simclock.now() - t0 < seconds:
        d = S["authority"].call("GET", "/api/live")
        pts = [[t["lat"], t["lon"]] for t in d["tracks"] if (t["serial"] or t["key"]) in keys and t["alt"] > 2]
        if X:
            pts.append(list(X))
        if pts:
            fit(page, pts, pad=0.45, max_zoom=17, dur=0.9)
        page.wait_for_timeout(1500)
        if until and t_done is None and until():
            t_done = SC.simclock.now()
        if t_done and SC.simclock.now() - t_done > 14:
            break


def click_map(page, lat, lon):
    p = page.evaluate(f"(() => {{ const q = M.m.latLngToContainerPoint([{lat}, {lon}]); return [q.x, q.y]; }})()")
    box = page.locator("#map").bounding_box()
    page.mouse.click(box["x"] + p[0], box["y"] + p[1])


def typed(page, sel, text, delay=45):
    page.click(sel); page.fill(sel, ""); page.keyboard.type(text, delay=delay)


def ll(n, e):
    return list(SC.to_ll(n, e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctl", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    SC.CTL = a.ctl
    S = {r: Client(r) for r in ("customer", "operator", "authority")}
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pages, starts = {}, {}
        for role in ("authority", "customer", "operator"):
            ctx = br.new_context(viewport={"width": VW, "height": VH}, record_video_dir=str(out / f"video_{role}"),
                                 record_video_size={"width": VW, "height": VH})
            pg = ctx.new_page(); starts[role] = time.time()
            pg.on("dialog", lambda d: d.accept(DIALOG.get(d.type, "")) if d.type == "prompt" else d.accept())
            login(pg, role); pages[role] = pg
        au, cu, op = pages["authority"], pages["customer"], pages["operator"]
        mark("video_start", starts=starts)
        time.sleep(6)
        t0 = SC.simclock.now()
        clocklog = threading.Thread(target=_clock_log, args=(out,), daemon=True); clocklog.start()

        def at(sec):                      # seconds of SkyMind time after the start
            while SC.simclock.now() < t0 + sec:
                for pg in pages.values():
                    pg.wait_for_timeout(100)

        # 1. the customer orders on the website -------------------------------------------------------------
        mark("scene", name="customer_order")
        cu.wait_for_timeout(1500)
        typed(cu, "#pu", "Al Manar Mall"); cu.dispatch_event("#pu", "change"); cu.wait_for_timeout(600)
        typed(cu, "#do", SC.AURAK); cu.dispatch_event("#do", "change"); cu.wait_for_timeout(600)
        typed(cu, "#it", "Textbooks for the AURAK library"); cu.fill("#kg", "1.2"); cu.wait_for_timeout(800)
        cu.click("#go"); mark("order_placed")
        cu.wait_for_selector("#msg.ok", timeout=30000); cu.wait_for_timeout(2500)
        o = S["customer"].call("GET", "/api/orders")[0]
        S["order"] = o; S["f_order"] = S["operator"].call("GET", f"/api/flights/{o['flight_id']}")
        mark("order_approved", order=o["id"], flight=o["flight_id"], note=o["note"])

        # 2. operator bookings (rogue target in 2 min, the crossing pair with a late take-off) ------------------
        at(10); SC.step_rogue(S); mark("rogue_booked", flight=S["f_rogue"]["id"])
        op.reload(); op.wait_for_timeout(1500)

        # 3. authority watches; follow SM-PX4-01 out of Al Manar Mall ---------------------------------------
        at(40); mark("scene", name="authority_overview")
        # 4. police zone, drawn on the authority map ------------------------------------------------------------
        at(78)
        f = S["operator"].call("GET", f"/api/flights/{S['f_order']['id']}")
        spot = choose_zone(S, f)
        fit(au, [spot, ll(*here(S, "SM-PX4-01"))], pad=0.8, max_zoom=16); au.wait_for_timeout(2200)
        mark("scene", name="zone_draw")
        au.click("#mc"); au.wait_for_timeout(300)
        click_map(au, *spot); au.wait_for_timeout(500)
        typed(au, "#zn", "Police operation", 35); typed(au, "#zr", "Police helicopter operating", 30)
        au.fill("#zrad", "120"); au.dispatch_event("#zrad", "input"); au.fill("#zhr", "1"); au.wait_for_timeout(800)
        au.click("#zgo"); mark("zone_created", lat=spot[0], lon=spot[1])
        au.wait_for_timeout(2500); side_top(au); au.wait_for_timeout(6500)
        # 5. hold / resume the delivery drone from the live flights table (the customer sees "on hold") -----------
        fo = S["f_order"]["id"]
        at(max(SC.simclock.now() - t0, 108))
        DIALOG["prompt"] = "Police request: wait"
        mark("scene", name="hold")
        click_live(au, fo, "hold"); mark("hold", flight=fo)
        cu.wait_for_timeout(20000)
        click_live(au, fo, "resume"); mark("resume", flight=fo)
        # 5b. the crossing pair, booked now so that its encounter comes after the rogue's ------------------------
        at(200); SC.step_late(S); fa, fb, first, gap = S["f_late"]
        mark("late_booked", a=fa["id"], b=fb["id"], late=first, gap=gap)
        # 6. the rogue crossing -------------------------------------------------------------------------------
        side_top(au)
        X = wait_rogue_x(a.ctl, S)
        mark("scene", name="rogue", X=X); gz_follow("x500_1")
        track_pair(au, S, ("SM-PX4-02", "UNKNOWN-1"), X, 150, until=lambda: tac_seen(S, "SM-PX4-02/UNKNOWN-1"))
        mark("rogue_tactical_seen")
        # 7. the late crossing ------------------------------------------------------------------------------------
        d, ta, tb, Xl = SC.crossing(fa, fb)
        mark("scene", name="late_crossing", X=ll(*Xl)); gz_follow("x500_2")
        track_pair(au, S, ("SM-PX4-03", "SM-PX4-04"), ll(*Xl), 200,
                   until=lambda: tac_seen(S, "SM-PX4-03/SM-PX4-04", "SM-PX4-04/SM-PX4-03"))
        mark("late_tactical_seen")
        # 8. last booking + delivery ---------------------------------------------------------------------------------
        SC.step_last(S); mark("last_booked", flight=S["f_last"]["id"])
        au.evaluate("M.m.flyToBounds(M.m.getBounds(), {duration: 0.1})")
        fit(au, [ll(*here(S, "SM-PX4-01")), ll(944.4, 3450.6)], pad=0.6); mark("scene", name="delivery")
        SC.wait_state(S["operator"], S["f_order"]["id"], ("ended",), 600)
        mark("delivered"); cu.reload(); cu.wait_for_timeout(6000)
        # 9. close the whole airspace with the button ----------------------------------------------------------------
        au.reload(); au.wait_for_timeout(4000); gz_follow("")
        DIALOG["prompt"] = "Emergency: all drones land"
        mark("scene", name="close")
        au.click("#acl"); mark("airspace_closed")
        au.wait_for_timeout(45000)
        au.click("#aop"); mark("airspace_reopened")
        au.wait_for_timeout(8000)
        mark("end"); CLOCK_STOP.set()
        for pg in pages.values():
            pg.context.close()
        br.close()
    vids = {r: str(next((out / f"video_{r}").glob("*.webm"))) for r in ("authority", "customer", "operator")}
    json.dump(dict(timeline=TL, videos=vids, flights=dict(order=S["f_order"]["id"], rogue=S["f_rogue"]["id"],
                                                         late=[S["f_late"][0]["id"], S["f_late"][1]["id"]],
                                                         late_drone=S["f_late"][2], last=S["f_last"]["id"])),
              open(out / "timeline.json", "w"), indent=1)
    print("done", out)


DIALOG = {"prompt": ""}
CLOCK_STOP = threading.Event()


def _clock_log(out):
    """wall time -> SkyMind (simulation) time, every 0.5 s: the video is retimed with it to true flight time."""
    with open(out / "clock.csv", "w") as f:
        f.write("wall,sim\n")
        while not CLOCK_STOP.is_set():
            f.write(f"{time.time():.3f},{SC.simclock.now():.3f}\n"); f.flush(); time.sleep(0.5)


def gz_follow(model, offset=(-14.0, -14.0, 9.0)):
    """Gazebo GUI camera follows a drone (no effect when Gazebo runs headless)."""
    import subprocess
    try:
        if model:
            subprocess.run(["gz", "service", "-s", "/gui/follow/offset", "--reqtype", "gz.msgs.Vector3d", "--reptype",
                            "gz.msgs.Boolean", "--timeout", "2000", "--req", f"x: {offset[0]}, y: {offset[1]}, z: {offset[2]}"],
                           capture_output=True, timeout=8)
        subprocess.run(["gz", "service", "-s", "/gui/follow", "--reqtype", "gz.msgs.StringMsg", "--reptype", "gz.msgs.Boolean",
                        "--timeout", "2000", "--req", f'data: "{model}"'], capture_output=True, timeout=8)
        mark("gz_follow", model=model)
    except Exception:
        pass


def here(S, serial):
    d = S["authority"].call("GET", "/api/live")
    t = next(x for x in d["tracks"] if x["serial"] == serial)
    return SC.to_ne(t["lat"], t["lon"])


def choose_zone(S, f, radius=120.0, clear=200.0):
    T = SC.traj(f); now = SC.simclock.now()
    others = [x for x in S["operator"].call("GET", "/api/flights?limit=60") if x["id"] != f["id"] and x["state"] in
              ("accepted", "activated", "nonconforming", "contingent") and x.get("plan")]
    segs = [(tuple(a), tuple(b)) for x in others for leg in x["plan"]["legs"] for a, b in zip(leg, leg[1:])]
    best = None
    for ahead in range(40, 150, 5):
        t_at = now + ahead
        if not (T[0, 0] < t_at < T[-1, 0] - 40):
            continue
        i = int(SC.np.searchsorted(T[:, 0], t_at)); n, e = T[i, 1], T[i, 2]
        if T[i, 3] < 30:
            continue
        dmin = min((SC._seg_dist((n, e), a, b) for a, b in segs), default=1e9)
        if dmin > radius + clear:
            best = (n, e); break
        if best is None:
            best = (n, e)
    return ll(*best)


def wait_rogue_x(ctl, S, timeout=60):
    """The crossing point the fleet's rogue announced (from the live events)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        for e in S["authority"].call("GET", "/api/live")["events"]:
            if "will cross SM-PX4-02's route (N" in e["text"]:
                import re
                m = re.search(r"\(N(-?\d+) E(-?\d+)\)", e["text"])
                return ll(float(m.group(1)), float(m.group(2)))
        time.sleep(1)
    return None


def tac_seen(S, *keys):
    ev = S["authority"].call("GET", "/api/live")["events"]
    return any(k in e["text"] and ("open sideways" in e["text"] or "climb" in e["text"] or "descend" in e["text"])
               for e in ev for k in keys)


if __name__ == "__main__":
    main()
