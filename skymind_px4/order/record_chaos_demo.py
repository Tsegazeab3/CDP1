"""Live chaos demo on the dispatcher page, recorded: order stream fills the city, then the operator presses
GNSS spoof (jump) -> GNSS spoof (drift) -> SkyMind down (V2V fallback) -> SkyMind up -> Land all now -> Reopen.
Usage: record_chaos_demo.py BASE_URL OUTDIR"""
import json, os, random, sys, threading, time, urllib.request
from playwright.sync_api import sync_playwright
base, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); random.seed(11)
HUBS = ["Hospital", "Lab", "Mall", "Pharmacy", "Campus", "Clinic", "Depot", "Tower"]
stop = threading.Event()
def stream():
    while not stop.is_set():
        a, b = random.sample(HUBS, 2)
        body = dict(customer=random.choice(["Amal", "Omar", "Sara", "Lina", "Noor"]), pickup=a, dropoff=b,
                    priority="medical" if random.random() < 0.15 else "normal", backend="city")
        try: urllib.request.urlopen(urllib.request.Request(base + "/api/order", json.dumps(body).encode(), method="POST"))
        except Exception: pass
        stop.wait(random.uniform(1.5, 3.5))
STEPS = [(35, "spoof_jump", "button:has-text('GNSS spoof: jump')"), (70, "spoof_drift", "button:has-text('GNSS spoof: drift')"),
         (115, "central_down_v2v", "button:has-text('SkyMind down (fallback V2V)')"), (150, "central_up", "button:has-text('SkyMind up')"),
         (175, "land_all", "button:has-text('Land all now')"), (205, "reopen", "button:has-text('Reopen sky')")]
with sync_playwright() as p:
    b = p.chromium.launch()
    c = b.new_context(viewport={"width": 1400, "height": 900}, record_video_dir=out + "/v", record_video_size={"width": 1400, "height": 900})
    pg = c.new_page(); pg.goto(base + "/dispatch")
    th = threading.Thread(target=stream, daemon=True); th.start()
    t0 = time.time(); k = 0
    while time.time() - t0 < 240:
        el = time.time() - t0
        if k < len(STEPS) and el >= STEPS[k][0]:
            name, sel = STEPS[k][1], STEPS[k][2]
            pg.screenshot(path=f"{out}/{k + 1:02d}_before_{name}.png"); pg.click(sel)
            pg.wait_for_timeout(6000); pg.screenshot(path=f"{out}/{k + 1:02d}_after_{name}.png"); k += 1
        pg.wait_for_timeout(500)
    stop.set(); pg.screenshot(path=f"{out}/99_end.png")
    v = pg.video.path(); c.close(); b.close(); os.replace(v, out + "/dispatch_chaos.webm")
s = json.load(urllib.request.urlopen(base + "/api/state")); json.dump(s, open(out + "/final_state.json", "w"), indent=1)
print("stats", s["stats"])
for e in s["events"]:
    if e["kind"] in ("chaos", "detect", "near_miss"): print("  ", e["text"])
