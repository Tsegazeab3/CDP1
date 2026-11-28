const META = DATA.meta, SET = DATA.setups, HALF = META.half;
const ORDER = ["none", "cpa_hold", "orca", "skymind", "full", "full_corridor", "full_v2"].filter(k => SET[k]);
const _top = AGG.slice().sort((a, b) => (b.zero_collision_runs - a.zero_collision_runs) || (a.collisions - b.collisions) || (b.delivered - a.delivered))[0];
const BESTS = new Set(AGG.filter(a => a.zero_collision_runs === _top.zero_collision_runs && a.collisions === _top.collisions && a.delivered === _top.delivered).map(a => a.key));
const ROLE = {0: "medical", 1: "lost", 2: "lowbat"};
const grid = document.getElementById("grid");
const P = ORDER.map(k => {
  const s = SET[k], el = document.createElement("section");
  el.className = "panel" + (BESTS.has(k) ? " best" : "");
  el.innerHTML = `<div class="ph"><h2>${s.label}</h2><span class="tag">seed 1</span></div><canvas aria-label="${s.label} city view"></canvas>
    <div class="counters"><div class="c bad"><span>Collisions</span><b data-k="col">0</b></div><div class="c bad"><span>Crashed</span><b data-k="cr">0</b></div>
    <div class="c"><span>Near misses</span><b data-k="nm">0</b></div><div class="c good"><span>Delivered</span><b data-k="dl">0</b></div>
    <div class="c"><span>Avoiding / holding</span><b data-k="av">0</b></div></div>`;
  grid.appendChild(el);
  return { k, s, el, cv: el.querySelector("canvas"), out: Object.fromEntries([...el.querySelectorAll("[data-k]")].map(b => [b.dataset.k, b])) };
});
const DUR = Math.max(...ORDER.map(k => SET[k].frames[SET[k].frames.length - 1][0]));
const tok = () => { const s = getComputedStyle(document.documentElement), g = n => s.getPropertyValue(n).trim();
  return Object.fromEntries(["panel","ink","muted","grid","block","drone","avoid","hold","done","crash","medical","lowbat","lost","mono"].map(n => [n, g("--" + n)])); };
function frameAt(fr, t) { let i = Math.min(fr.length - 1, Math.max(0, Math.round(t / META.frame_dt) - 1)); while (i > 0 && fr[i][0] > t) i--; return fr[i]; }
function fit(cv) { const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1, w = Math.round(r.width * d), h = Math.round(r.height * d);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; } const c = cv.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); return [c, r.width, r.height]; }
function draw(p, t, C) {
  const [c, w, h] = fit(p.cv), m = 14, s = (Math.min(w, h) - 2 * m) / (2 * HALF + 4);
  const X = e => w / 2 + e * s, Y = n => h / 2 - n * s;           // x = North (up), y = East (right)
  c.fillStyle = C.panel; c.fillRect(0, 0, w, h);
  c.fillStyle = C.block;                                            // city blocks between streets (every 6 m)
  for (let a = -HALF; a < HALF; a += 6) for (let b = -HALF; b < HALF; b += 6) c.fillRect(X(a + 1), Y(b + 5), 4 * s, 4 * s);
  c.strokeStyle = C.grid; c.lineWidth = 1; c.strokeRect(X(-HALF), Y(HALF), 2 * HALF * s, 2 * HALF * s);
  c.font = `11px ${C.mono}`; c.fillStyle = C.muted; c.textAlign = "left"; c.fillText("N ↑", X(-HALF) + 4, Y(HALF) + 13);
  c.fillStyle = C.medical; c.font = `600 12px ${C.mono}`; c.textAlign = "center";
  const hs = META.starts[0]; c.fillText("H", X(hs[1]), Y(hs[0]) + 16);
  const f = frameAt(p.s.frames, t), fr = p.s.frames, i0 = fr.indexOf(f);
  let av = 0, dl = 0, cr = 0;
  for (let k = 0; k < META.starts.length; k++) {                  // trails (last 3 s)
    c.beginPath(); let st = false;
    for (let j = Math.max(0, i0 - 15); j <= i0; j++) { const q = fr[j][k + 1]; if (!st) { c.moveTo(X(q[1]), Y(q[0])); st = true; } else c.lineTo(X(q[1]), Y(q[0])); }
    c.strokeStyle = C.muted; c.globalAlpha = .25; c.lineWidth = 1.5; c.stroke(); c.globalAlpha = 1;
  }
  const lostOn = t >= META.chaos.lost[1] && t < META.chaos.lost[1] + META.chaos.lost[2], batOn = t >= META.chaos.lowbat[1];
  for (let k = 0; k < META.starts.length; k++) {
    const [n, e, st] = f[k + 1], px = X(e), py = Y(n);
    if (st === 2 || st === 1) av++; if (st === 3) dl++; if (st === 4) cr++;
    let col = [C.drone, C.hold, C.avoid, C.done, C.crash][st];
    if (st === 4) { c.strokeStyle = C.crash; c.lineWidth = 2.5; c.beginPath(); c.moveTo(px - 5, py - 5); c.lineTo(px + 5, py + 5); c.moveTo(px + 5, py - 5); c.lineTo(px - 5, py + 5); c.stroke(); continue; }
    c.globalAlpha = .14; c.fillStyle = col; c.beginPath(); c.arc(px, py, 1.0 * s, 0, 7); c.fill(); c.globalAlpha = 1;   // 2 m near-miss bubble
    c.fillStyle = col; c.beginPath(); c.arc(px, py, Math.max(3.5, 0.39 * s), 0, 7); c.fill();
    const role = ROLE[k];
    if (role === "medical") { c.strokeStyle = C.medical; c.lineWidth = 2.5; c.beginPath(); c.arc(px, py, 8, 0, 7); c.stroke();
      c.fillStyle = C.medical; c.fillRect(px - 1.2, py - 5, 2.4, 10); c.fillRect(px - 5, py - 1.2, 10, 2.4); }
    if (role === "lost" && lostOn) { c.strokeStyle = C.lost; c.lineWidth = 2; c.setLineDash([3, 3]); c.beginPath(); c.arc(px, py, 8, 0, 7); c.stroke();
      const g = f[META.starts.length + 1]; if (g) { c.beginPath(); c.arc(X(g[1]), Y(g[0]), 6, 0, 7); c.stroke(); } c.setLineDash([]); }
    if (role === "lowbat" && batOn && st !== 3) { c.strokeStyle = C.lowbat; c.lineWidth = 2.5; c.beginPath(); c.arc(px, py, 8, 0, 7); c.stroke(); }
  }
  const evs = p.s.events.filter(x => x.t <= t);
  for (const x of evs) if (x.kind === "collision" && t - x.t < 1.5) { c.strokeStyle = C.crash; c.lineWidth = 3; c.globalAlpha = 1 - (t - x.t) / 1.5;
    c.beginPath(); c.arc(X(x.y), Y(x.x), 10 + 20 * (t - x.t), 0, 7); c.stroke(); c.globalAlpha = 1; }
  p.out.col.textContent = evs.filter(x => x.kind === "collision").length; p.out.cr.textContent = cr;
  p.out.nm.textContent = evs.filter(x => x.kind === "near_miss").length; p.out.dl.textContent = `${dl}/${META.starts.length}`; p.out.av.textContent = av;
}
let t = 0, speed = 2, playing = false, last = null;
const scrub = document.getElementById("scrub"), clock = document.getElementById("clock"), play = document.getElementById("play");
scrub.max = DUR.toFixed(1);
function render() { const C = tok(); P.forEach(p => draw(p, t, C)); clock.textContent = `${t.toFixed(1)} s`; scrub.value = t;
  document.getElementById("evM").classList.toggle("on", true);
  document.getElementById("evL").classList.toggle("on", t >= META.chaos.lost[1] && t < META.chaos.lost[1] + META.chaos.lost[2]);
  document.getElementById("evB").classList.toggle("on", t >= META.chaos.lowbat[1]); }
function loop(ts) { if (!playing) return; if (last != null) t = Math.min(DUR, t + (ts - last) / 1000 * speed); last = ts; render();
  if (t >= DUR) { setPlay(false); return; } requestAnimationFrame(loop); }
function setPlay(v) { playing = v; last = null; play.textContent = v ? "Pause" : "Play"; if (v) { if (t >= DUR) t = 0; requestAnimationFrame(loop); } }
play.onclick = () => setPlay(!playing);
document.getElementById("restart").onclick = () => { t = 0; render(); setPlay(true); };
scrub.oninput = () => { t = parseFloat(scrub.value); render(); };
document.querySelectorAll("[data-speed]").forEach(b => b.onclick = () => { speed = +b.dataset.speed;
  document.querySelectorAll("[data-speed]").forEach(x => x.setAttribute("aria-pressed", String(x === b))); });
addEventListener("resize", render);
new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
const tb = document.querySelector("#score tbody");
for (const a of AGG) { const tr = document.createElement("tr"); if (BESTS.has(a.key)) tr.className = "best";
  tr.innerHTML = `<td>${a.label}</td><td>${a.zero_collision_runs}/${a.seeds}</td><td>${a.collisions}</td><td>${a.crashed}</td><td>${a.near}</td>
    <td>${a.delivered}/${a.drones}</td><td>${a.medical_arrived}/${a.seeds}</td><td>${a.wait}</td>`; tb.appendChild(tr); }
t = 14; render();
