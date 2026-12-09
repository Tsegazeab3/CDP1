"""Screenshot (or record) the website as a role: python3 sim/shot.py ROLE OUT.png [seconds_to_wait] [WxH]"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.home() / "venvs" / "webpkgs"))
from playwright.sync_api import sync_playwright   # noqa: E402

CRED = Path(__file__).resolve().parent.parent / "data" / "initial_credentials.txt"


def login(page, role):
    for line in CRED.read_text().splitlines():
        p = line.split()
        if p and p[0] == role:
            page.goto("http://127.0.0.1:8800/")
            page.fill("#u", p[1]); page.fill("#p", p[2]); page.click("button[type=submit]")
            page.wait_for_url("**/app")
            return
    raise SystemExit("no such role")


if __name__ == "__main__":
    role, out = sys.argv[1], sys.argv[2]
    wait = float(sys.argv[3]) if len(sys.argv) > 3 else 6
    w, h = (int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "1600x900").split("x"))
    with sync_playwright() as pw:
        b = pw.chromium.launch()
        page = b.new_page(viewport={"width": w, "height": h})
        msgs = []
        page.on("console", lambda m: msgs.append(f"{m.type}: {m.text}") if m.type in ("error", "warning") else None)
        page.on("pageerror", lambda e: msgs.append(f"pageerror: {e}"))
        login(page, role)
        time.sleep(wait)
        page.screenshot(path=out)
        for m in msgs[:15]:
            print(m)
        b.close()
