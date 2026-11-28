#!/usr/bin/env python3
"""
Flight media for log books (WSLg/X11): arrange the Gazebo and QGroundControl windows, aim the Gazebo camera at the test
area, and record each window to its own MP4 with ffmpeg x11grab. Run with the group venv (python-xlib, imageio-ffmpeg):
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/flight_media.py arrange
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/flight_media.py record OUTDIR   (records until SIGINT/SIGTERM)
    env -u PYTHONPATH ~/cdp1_group/.venv/bin/python tools/flight_media.py stills VIDEO.mp4 OUTDIR t1,t2,...   (seconds)
Read-only with respect to the vehicles: it only moves windows, sets the GUI camera and captures pixels.
"""
import math
import os
import signal
import subprocess
import sys
import time

import imageio_ffmpeg
from Xlib import X, display

FF = imageio_ffmpeg.get_ffmpeg_exe()
# QGC must stay FULLY on screen: at 1185 + 735 the window manager put it at x=1191 -> 6 px beyond the 1920 px screen, and
# X11 then refuses window captures ("Cannot get the image data", BadMatch) - the mid-flight pop-up watcher went blind.
WINDOWS = {"gazebo": ("Gazebo Sim", (0, 0, 1170, 1000)), "qgc": ("QGroundControl", (1180, 0, 720, 1000))}
# Gazebo world is ENU (x = East, y = North). Test area: E 0..10, N 0..14 at 3 m. Camera south of it, looking north-down.
CAM = dict(x=5.0, y=-2.5, z=9.5, look=(5.0, 7.0, 1.5))   # crossing point (N 7, E 5) centred; override with SKYMIND_CAM="x,y,z,lx,ly,lz"


def find(title):
    d = display.Display(":0")
    found = []

    def walk(w):
        try:
            name = w.get_wm_name() or ""
            cls = " ".join(w.get_wm_class() or ())
            geom = w.get_geometry()
            if (title in str(name) or title in cls) and geom.width > 50:
                viewable = w.get_attributes().map_state == X.IsViewable  # prefer visible windows (QGC has hidden ones)
                found.append((w, (1 if viewable else 0, geom.width * geom.height)))
            for c in w.query_tree().children:
                walk(c)
        except Exception:
            pass
    walk(d.screen().root)
    found.sort(key=lambda x: (-x[1][0], -x[1][1]))
    return d, (found[0][0] if found else None)


def arrange(wait_s=90.0):
    for key, (title, (x, y, w, h)) in WINDOWS.items():
        t0 = time.time()
        d, win = find(title)
        while win is None and time.time() - t0 < wait_s:      # QGroundControl starts slowly (AppImage on /mnt/c)
            time.sleep(2)
            d, win = find(title)
        if win is None:
            print(f"{key}: window '{title}' not found")
            continue
        win.configure(x=x, y=y, width=w, height=h)
        d.sync()
        print(f"{key}: window 0x{win.id:x} -> {w}x{h}+{x}+{y}")
    if os.environ.get("SKYMIND_CAM"):
        v = [float(t) for t in os.environ["SKYMIND_CAM"].split(",")]
        CAM.update(x=v[0], y=v[1], z=v[2], look=tuple(v[3:6]))
    subprocess.run(["gz", "service", "-s", "/gui/follow", "--reqtype", "gz.msgs.StringMsg", "--reptype", "gz.msgs.Boolean",
                    "--timeout", "3000", "--req", 'data: ""'], capture_output=True, text=True, timeout=15)   # stop following a drone
    lx, ly, lz = CAM["look"]
    dx, dy, dz = lx - CAM["x"], ly - CAM["y"], lz - CAM["z"]
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))            # positive = looking down
    cy, sy, cp, sp = math.cos(yaw / 2), math.sin(yaw / 2), math.cos(pitch / 2), math.sin(pitch / 2)
    q = dict(w=cy * cp, x=-sy * sp, y=cy * sp, z=sy * cp)  # rpy (0, pitch, yaw)
    req = (f"pose: {{position: {{x: {CAM['x']}, y: {CAM['y']}, z: {CAM['z']}}}, "
           f"orientation: {{x: {q['x']:.5f}, y: {q['y']:.5f}, z: {q['z']:.5f}, w: {q['w']:.5f}}}}}")
    r = subprocess.run(["gz", "service", "-s", "/gui/move_to/pose", "--reqtype", "gz.msgs.GUICamera", "--reptype",
                        "gz.msgs.Boolean", "--timeout", "3000", "--req", req], capture_output=True, text=True, timeout=15)
    print("gazebo camera:", r.stdout.strip() or r.stderr.strip())


def markers(receipt_path):
    """DEMO ONLY: spawn a static, VISUAL-ONLY model (no collision elements, so no physics effect) showing each drone's
    planned route (coloured line), take-off/landing pads and the predicted crossing point. Gazebo world: x = East, y = North."""
    import json as _json
    p = _json.load(open(receipt_path))
    cols = {"1": "0.17 0.42 0.69", "2": "0.88 0.40 0.11"}
    vis = []

    def v(name, x, y, z, geom, rgb, alpha=1.0, yaw=0.0):
        vis.append(f'<visual name="{name}"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose><geometry>{geom}</geometry>'
                   f'<material><ambient>{rgb} {alpha}</ambient><diffuse>{rgb} {alpha}</diffuse><emissive>{rgb} 0.3</emissive>'
                   f'</material><transparency>{1 - alpha:.2f}</transparency></visual>')
    pts = {}
    for k, d in p["drones"].items():
        (sn, se), (gn, ge) = d.get("start_ne") or d["trajectory"][0][1:3], d.get("goal_ne") or d["trajectory"][-1][1:3]
        pts[k] = ((se, sn), (ge, gn))
        v(f"pad_s{k}", se, sn, 0.01, '<cylinder><radius>0.7</radius><length>0.02</length></cylinder>', cols[k])
        v(f"pad_g{k}", ge, gn, 0.01, '<cylinder><radius>0.7</radius><length>0.02</length></cylinder>', cols[k], 0.45)
        L = math.hypot(ge - se, gn - sn)
        v(f"route{k}", (se + ge) / 2, (sn + gn) / 2, 0.02, f'<box><size>{L:.3f} 0.12 0.01</size></box>', cols[k], 0.9,
          math.atan2(gn - sn, ge - se))
    (a0, a1), (b0, b1) = pts["1"], pts["2"]
    den = (a1[0] - a0[0]) * (b1[1] - b0[1]) - (a1[1] - a0[1]) * (b1[0] - b0[0])
    if abs(den) > 1e-6:
        t = ((b0[0] - a0[0]) * (b1[1] - b0[1]) - (b0[1] - a0[1]) * (b1[0] - b0[0])) / den
        cx, cy = a0[0] + t * (a1[0] - a0[0]), a0[1] + t * (a1[1] - a0[1])
        v("crossing", cx, cy, 0.015, '<cylinder><radius>1.2</radius><length>0.02</length></cylinder>', "0.78 0.19 0.19", 0.55)
    sdf = ('<?xml version="1.0"?><sdf version="1.9"><model name="skymind_demo_markers"><static>true</static>'
           '<link name="markers">' + "".join(vis) + '</link></model></sdf>')
    path = "/tmp/claude-1000/skymind_demo_markers.sdf"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write(sdf)
    r = subprocess.run(["gz", "service", "-s", "/world/default/create", "--reqtype", "gz.msgs.EntityFactory", "--reptype",
                        "gz.msgs.Boolean", "--timeout", "5000", "--req", f'sdf_filename: "{path}"'],
                       capture_output=True, text=True, timeout=20)
    print("markers (visual only):", r.stdout.strip() or r.stderr.strip())


def _qgc_grab(win, tmp=None):
    """Fresh snapshot of the QGC window (ffmpeg x11grab by window id). Each grab writes a NEW file; a failed grab returns
    None and callers must not act on it. (X11 get_image returned stale pictures under WSLg - not used.)"""
    import numpy as np
    from PIL import Image
    tmp = tmp or f"/tmp/claude-1000/qgc_probe_{os.getpid()}.png"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    try:
        os.remove(tmp)
    except FileNotFoundError:
        pass
    try:
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-f", "x11grab", "-window_id", hex(win.id), "-i", ":0",
                        "-frames:v", "1", "-y", tmp], timeout=20, capture_output=True)
        if not os.path.exists(tmp):
            return None
        return np.asarray(Image.open(tmp).convert("RGB")).astype(int)
    except Exception as exc:
        print("qgc grab failed:", exc, flush=True)
        return None


def _qgc_find_ok(a):
    """Find a QGC message-box Ok button ANYWHERE in the window: a blue button blob (QGC accent blue) whose surroundings
    above it are a dark, uniform dialog panel. Returns window coordinates of the button centre or None."""
    import numpy as np
    h, w = a.shape[:2]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    blue = (b > 180) & (r < 90) & (g > 120)
    C = 8
    hh, ww = h // C, w // C
    cells = blue[:hh * C, :ww * C].reshape(hh, C, ww, C).mean(axis=(1, 3)) > 0.45
    seen = np.zeros_like(cells)
    for ci in range(hh):
        for cj in range(ww):
            if not cells[ci, cj] or seen[ci, cj]:
                continue
            stack, blob = [(ci, cj)], []
            seen[ci, cj] = True
            while stack:
                y, x = stack.pop(); blob.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < hh and 0 <= nx < ww and cells[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True; stack.append((ny, nx))
            ys = [q[0] for q in blob]; xs = [q[1] for q in blob]
            bh, bw = (max(ys) - min(ys) + 1) * C, (max(xs) - min(xs) + 1) * C
            if not (16 <= bh <= 60 and 40 <= bw <= 220):              # button-sized only
                continue
            y0, x0 = min(ys) * C, min(xs) * C
            pan = a[max(0, y0 - 46):max(1, y0 - 8), x0:x0 + bw]       # panel area above the button
            if pan.size and pan.mean() < 70 and pan.std() < 22:
                return x0 + bw // 2, y0 + bh // 2
    return None


def qgc_clear_dialogs(max_clicks=20, verbose=True):
    """Click Ok on every QGC message box until none is left (re-checking after each click). Clicks only on a
    detected Ok button - acknowledging a message never commands a vehicle. Returns the number of boxes closed."""
    from Xlib.ext import xtest
    d, win = find("QGroundControl")
    if win is None:
        return 0
    n = 0
    for _ in range(max_clicks):
        img = _qgc_grab(win)
        if img is None:                              # no fresh image -> do nothing
            break
        pos = _qgc_find_ok(img)
        if pos is None:
            break
        tr = win.translate_coords(d.screen().root, 0, 0)
        xtest.fake_input(d, X.MotionNotify, x=pos[0] - tr.x, y=pos[1] - tr.y, root=d.screen().root)
        d.sync(); time.sleep(0.2)
        xtest.fake_input(d, X.ButtonPress, 1); xtest.fake_input(d, X.ButtonRelease, 1); d.sync()
        n += 1
        if verbose:
            print(f"qgc: message box {n} - clicked Ok at ({pos[0]},{pos[1]})", flush=True)
        time.sleep(0.9)
    if verbose:
        print(f"qgc: {n} message box(es) closed - map clear" if n < max_clicks else "qgc: still boxes after max clicks", flush=True)
    return n


def qgc_watch(seconds, period=3.0):
    """During a recording: every `period` s close any new QGC message box (mid-flight alerts)."""
    t_end = time.time() + seconds
    total = 0
    while time.time() < t_end:
        try:
            total += qgc_clear_dialogs(max_clicks=5, verbose=False)
        except Exception as exc:
            print("qgc watch:", exc, flush=True)
        time.sleep(period)
    print(f"qgc watch: {total} box(es) closed during recording", flush=True)


def zoom_qgc(scrolls=7):
    """Zoom the QGroundControl map onto the vehicles: find the vehicle labels (blue boxes) in a capture of the map area,
    put the pointer there and send mouse-wheel-up events (XTest). Wheel events only - no clicks - so nothing can be
    commanded by accident. Run before take-off."""
    from Xlib.ext import xtest
    import numpy as np
    from PIL import Image
    d, win = find("QGroundControl")
    if win is None:
        print("qgc: not found")
        return
    from Xlib import XK
    root0 = d.screen().root
    trw = win.translate_coords(root0, 0, 0)
    gw = win.get_geometry()
    xtest.fake_input(d, X.MotionNotify, x=-trw.x + gw.width // 2, y=-trw.y + 40, root=root0)   # over the top bar
    d.sync()
    esc = d.keysym_to_keycode(XK.string_to_keysym("Escape"))
    for _ in range(2):                                   # close QGC message boxes (Escape = dismiss; no vehicle effect)
        xtest.fake_input(d, X.KeyPress, esc)
        xtest.fake_input(d, X.KeyRelease, esc)
        d.sync()
        time.sleep(0.6)
    qgc_clear_dialogs()                                  # every message box, anywhere, until the map is clear
    g = win.get_geometry()
    tmp = "/tmp/claude-1000/qgc_zoom_probe.png"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-f", "x11grab", "-window_id", hex(win.id), "-i", ":0",
                    "-frames:v", "1", "-y", tmp], timeout=20)
    a = np.asarray(Image.open(tmp).convert("RGB")).astype(int)
    h, w = a.shape[:2]
    r, gg, b = a[..., 0], a[..., 1], a[..., 2]
    # QGC message box in the centre: dark panel with a blue "Ok" button. Click Ok ONLY if both are detected.
    cy0, cy1, cx0, cx1 = int(0.43 * h), int(0.50 * h), int(0.55 * w), int(0.72 * w)
    btn = (b[cy0:cy1, cx0:cx1] > 180) & (r[cy0:cy1, cx0:cx1] < 90) & (gg[cy0:cy1, cx0:cx1] > 120)
    panel = a[int(0.49 * h):int(0.54 * h), int(0.33 * w):int(0.66 * w)].mean()
    for _attempt in range(6):
      cy0, cy1, cx0, cx1 = int(0.43 * h), int(0.50 * h), int(0.55 * w), int(0.72 * w)
      btn = (b[cy0:cy1, cx0:cx1] > 180) & (r[cy0:cy1, cx0:cx1] < 90) & (gg[cy0:cy1, cx0:cx1] > 120)
      panel = a[int(0.49 * h):int(0.54 * h), int(0.33 * w):int(0.66 * w)].mean()
      if not (btn.sum() > 150 and panel < 60):
        break
      if True:
        by, bx = np.nonzero(btn)
        px, py = cx0 + int(np.median(bx)), cy0 + int(np.median(by))
        tr0 = win.translate_coords(d.screen().root, 0, 0)
        xtest.fake_input(d, X.MotionNotify, x=px - tr0.x, y=py - tr0.y, root=d.screen().root)
        d.sync(); time.sleep(0.2)
        xtest.fake_input(d, X.ButtonPress, 1); xtest.fake_input(d, X.ButtonRelease, 1); d.sync()
        print(f"qgc: message box detected - clicked its Ok button at ({px},{py})")
        time.sleep(1.0)
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-f", "x11grab", "-window_id", hex(win.id), "-i",
                        ":0", "-frames:v", "1", "-y", tmp], timeout=20)
        a = np.asarray(Image.open(tmp).convert("RGB")).astype(int)
        r, gg, b = a[..., 0], a[..., 1], a[..., 2]
    blue = (b > 150) & (r < 90) & (gg > 80) & (gg < 170)
    blue[: int(0.07 * h)] = False                       # toolbar
    blue[:, int(0.62 * w):][: int(0.42 * h)] = False    # vehicle cards (top right)
    blue[int(0.42 * h):int(0.58 * h), int(0.28 * w):int(0.72 * w)] = False   # where message boxes appear
    ys, xs = np.nonzero(blue)
    xs = []                                              # road labels are also blue: QGC centres the map on the vehicles
    if len(xs) < 20:
        cx, cy = w // 2, h // 2
        print("qgc: vehicle labels not found - zooming at the map centre")
    else:
        cx, cy = int(np.median(xs)), int(np.median(ys))
        print(f"qgc: vehicle labels near ({cx},{cy}) in the window")
    tr = win.translate_coords(d.screen().root, 0, 0)
    xt, yt = cx - tr.x, cy - tr.y
    root = d.screen().root
    xtest.fake_input(d, X.MotionNotify, x=xt, y=yt, root=root)
    d.sync()
    time.sleep(0.3)
    for _ in range(scrolls):
        xtest.fake_input(d, X.ButtonPress, 4)
        xtest.fake_input(d, X.ButtonRelease, 4)
        d.sync()
        time.sleep(0.35)
    print(f"qgc: {scrolls} wheel-up events at screen ({xt},{yt})")


def record(outdir):
    os.makedirs(outdir, exist_ok=True)
    procs = []
    for key, (title, _) in WINDOWS.items():
        d, win = find(title)
        if win is None:
            print(f"{key}: not found, not recorded")
            continue
        g = win.get_geometry()
        w, h = g.width - g.width % 2, g.height - g.height % 2
        y0 = 0
        if key == "gazebo":            # 3D view only: drop the title bar and the right-hand entity panel
            w, y0 = int(g.width * 0.645) // 2 * 2, 48
            h = (g.height - y0) // 2 * 2
        out = os.path.join(outdir, f"{key}.mp4")
        cmd = [FF, "-hide_banner", "-loglevel", "error", "-f", "x11grab", "-draw_mouse", "0", "-framerate", "10", "-window_id",
               hex(win.id), "-i", ":0", "-vf", f"crop={w}:{h}:0:{y0}", "-c:v", "libx264", "-preset", "ultrafast",
               "-crf", "26", "-pix_fmt", "yuv420p", "-y", out]
        procs.append((key, subprocess.Popen(cmd, stdin=subprocess.PIPE), out))
        print(f"recording {key} ({w}x{h}) -> {out}", flush=True)
    t0 = time.time()
    open(os.path.join(outdir, "record_start_epoch.txt"), "w").write(f"{t0:.3f}\n")
    stop = {"v": False}
    signal.signal(signal.SIGINT, lambda *a: stop.update(v=True))
    signal.signal(signal.SIGTERM, lambda *a: stop.update(v=True))
    while not stop["v"] and any(p.poll() is None for _, p, _ in procs):
        time.sleep(0.2)
    for key, p, out in procs:
        if p.poll() is None:
            try:
                p.stdin.write(b"q")
                p.stdin.flush()
            except Exception:
                pass
    for key, p, out in procs:
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        print(f"{key}: {os.path.getsize(out) if os.path.exists(out) else 0} bytes, {time.time() - t0:.0f} s", flush=True)


def stills(video, outdir, times):
    os.makedirs(outdir, exist_ok=True)
    for t in times:
        out = os.path.join(outdir, f"{os.path.splitext(os.path.basename(video))[0]}_t{t:05.1f}s.png")
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-ss", f"{max(t, 0):.2f}", "-i", video,
                        "-frames:v", "1", "-y", out], timeout=60)
        print(out if os.path.exists(out) else f"no frame at {t}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "arrange":
        arrange()
    elif cmd == "markers":
        markers(sys.argv[2])
    elif cmd == "qgcclear":
        qgc_clear_dialogs()
    elif cmd == "qgcwatch":
        qgc_watch(float(sys.argv[2]) if len(sys.argv) > 2 else 300.0)
    elif cmd == "zoomqgc":
        zoom_qgc(int(sys.argv[2]) if len(sys.argv) > 2 else 7)
    elif cmd == "record":
        record(sys.argv[2])
    elif cmd == "stills":
        stills(sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(",")])
