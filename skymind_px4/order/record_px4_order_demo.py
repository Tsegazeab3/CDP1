"""Website order -> PX4 flight, recorded. Two customers order on the customer page (typed and clicked); the dispatcher
reviews the PX4 receipt and clicks 'Approve & launch' (recorded); demo_flight.sh flies both PX4 drones in Gazebo (its
own Gazebo + QGC video); both pages are recorded until both orders are delivered or failed.
Usage: record_px4_order_demo.py BASE_URL OUTDIR"""
import json, os, sys, time, urllib.request
from playwright.sync_api import sync_playwright
base, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)


def st():
    return json.load(urllib.request.urlopen(base + "/api/state"))


with sync_playwright() as p:
    b = p.chromium.launch()
    cd = b.new_context(viewport={"width": 1400, "height": 860}, record_video_dir=out + "/v_d", record_video_size={"width": 1400, "height": 860})
    cc = b.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=out + "/v_c", record_video_size={"width": 1280, "height": 800})
    pd, pc = cd.new_page(), cc.new_page()
    pd.goto(base + "/dispatch"); pd.click("#tabs button[data-v=px4]")
    pc.goto(base + "/"); pc.wait_for_timeout(2000)
    pc.click("#fleet button[data-v=px4]"); pc.wait_for_timeout(800)
    for name, a, z in (("Ferhan", "West", "North-East"), ("Sara", "East", "North-West")):
        pc.fill("#cust", ""); pc.click("#cust"); pc.keyboard.type(name, delay=110)
        pc.select_option("#pick", a); pc.wait_for_timeout(600)
        pc.select_option("#drop", z); pc.wait_for_timeout(600)
        pc.click("#go"); pc.wait_for_timeout(2500)
    pc.screenshot(path=out + "/customer_two_orders.png")
    pd.wait_for_timeout(2500)
    pd.screenshot(path=out + "/dispatch_awaiting_launch.png")
    json.dump(json.load(urllib.request.urlopen(base + "/api/px4_preview")), open(out + "/px4_receipt_preview.json", "w"), indent=1)
    pd.wait_for_timeout(3000)
    pd.click("button.launch"); t_launch = time.time()
    pd.wait_for_timeout(2500); pd.screenshot(path=out + "/dispatch_launched.png")
    shots = set(); attempts = 1; seen_launch = False
    while time.time() - t_launch < 2400:
        s = st()
        px = [o for o in s["orders"] if o["backend"] == "px4"]
        if any(o["status"] in ("launching", "flying") for o in px):
            seen_launch = True
        if seen_launch and px and all(o["status"] == "awaiting_launch" for o in px) and attempts < 3:
            pd.wait_for_timeout(4000); pd.screenshot(path=f"{out}/dispatch_retry{attempts}.png")
            pd.click("button.launch"); attempts += 1; seen_launch = False      # did not take off: operator approves again
            print("re-approved after a flight that did not take off, attempt", attempts, flush=True)
        if "flying" not in shots and any(o["status"] == "flying" for o in px):
            pd.wait_for_timeout(8000); pd.screenshot(path=out + "/dispatch_flying.png"); pc.screenshot(path=out + "/customer_flying.png"); shots.add("flying")
        if px and all(o["status"] in ("delivered", "failed") for o in px):
            break
        pd.wait_for_timeout(1000)
    pd.wait_for_timeout(3000)
    pd.screenshot(path=out + "/dispatch_end.png"); pc.screenshot(path=out + "/customer_end.png")
    vd, vc = pd.video.path(), pc.video.path()
    cd.close(); cc.close(); b.close()
    os.replace(vd, out + "/dispatch.webm"); os.replace(vc, out + "/customer.webm")
s = st(); json.dump(s, open(out + "/final_state.json", "w"), indent=1)
print([(o["id"], o["customer"], o["pickup"], o["dropoff"], o.get("drone"), o["status"]) for o in s["orders"] if o["backend"] == "px4"])
for e in s["events"][-12:]:
    print("  ", e["text"])
