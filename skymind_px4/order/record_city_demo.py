"""Record the SkyMind Order city demo: a customer orders on the website (typed + clicked, recorded) while a random
stream of orders fills the city; the dispatcher dashboard is recorded at the same time. Output: <out>/customer.webm,
dispatch.webm, stills, stream.json. Usage: record_city_demo.py BASE_URL OUTDIR [seconds]"""
import json, os, random, sys, threading, time, urllib.request
from playwright.sync_api import sync_playwright
base, out = sys.argv[1], sys.argv[2]; secs = int(sys.argv[3]) if len(sys.argv) > 3 else 150
os.makedirs(out, exist_ok=True); random.seed(7)
HUBS = list(json.load(urllib.request.urlopen(base + "/api/state"))["hubs"]["city"])     # from the server (grid or real map)
PICK = sys.argv[4] if len(sys.argv) > 4 else "Campus"
DROP = sys.argv[5] if len(sys.argv) > 5 else "Hospital"
NAMES = ["Amal", "Omar", "Sara", "Yousef", "Lina", "Khalid", "Noor", "Hassan", "Maya", "Ali"]
log = []
def stream():
    t_end = time.time() + secs - 25
    while time.time() < t_end:
        a, b = random.sample(HUBS, 2); prio = "medical" if random.random() < 0.15 else "normal"
        body = dict(customer=random.choice(NAMES), pickup=a, dropoff=b, priority=prio, backend="city")
        r = json.load(urllib.request.urlopen(urllib.request.Request(base + "/api/order", json.dumps(body).encode(), method="POST")))
        log.append(dict(t=time.time(), **body, id=(r.get("order") or {}).get("id")))
        time.sleep(random.uniform(2.0, 5.0))
with sync_playwright() as p:
    b = p.chromium.launch()
    cd = b.new_context(viewport={"width": 1400, "height": 860}, record_video_dir=out + "/v_dispatch", record_video_size={"width": 1400, "height": 860})
    cc = b.new_context(viewport={"width": 1280, "height": 800}, record_video_dir=out + "/v_customer", record_video_size={"width": 1280, "height": 800})
    pd, pc = cd.new_page(), cc.new_page()
    pd.goto(base + "/dispatch"); pc.goto(base + "/")
    pc.wait_for_timeout(2500)
    th = threading.Thread(target=stream, daemon=True); th.start()
    t0 = time.time()
    pc.wait_for_timeout(8000)
    pc.click("#cust"); pc.keyboard.type("Ferhan", delay=120)
    pc.select_option("#pick", PICK); pc.wait_for_timeout(700)
    pc.select_option("#drop", DROP); pc.wait_for_timeout(700)
    pc.click("#prio button[data-v=medical]"); pc.wait_for_timeout(900)
    pc.click("#go"); t_order = time.time()
    shots = {"customer_ordered": 4, "customer_flying": 15, "customer_delivered": float(os.environ.get("DELIVERED_SHOT_S", 45))}
    done = set()
    while time.time() - t0 < secs:
        el = time.time() - t_order
        for k, v in shots.items():
            if k not in done and el > v:
                pc.screenshot(path=f"{out}/{k}.png"); done.add(k)
        if "dispatch_mid" not in done and time.time() - t0 > secs * 0.6:
            pd.screenshot(path=f"{out}/dispatch_busy.png"); done.add("dispatch_mid")
        pc.wait_for_timeout(500)
    pd.screenshot(path=f"{out}/dispatch_end.png"); pc.screenshot(path=f"{out}/customer_end.png")
    vd, vc = pd.video.path(), pc.video.path()
    cd.close(); cc.close(); b.close()
    os.replace(vd, out + "/dispatch.webm"); os.replace(vc, out + "/customer.webm")
json.dump(log, open(out + "/stream.json", "w"), indent=1)
st = json.load(urllib.request.urlopen(base + "/api/state")); json.dump(st, open(out + "/final_state.json", "w"), indent=1)
print("orders", st["stats"], "my order:", [(o["id"], o["status"]) for o in st["orders"] if o["customer"] == "Ferhan"])
