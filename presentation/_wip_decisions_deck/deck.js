(() => {
"use strict";
const W = 800, H = 500, DUR = 2000, HOLD = 700;
const C = {
  bg: "#fbfcfe", grid: "#e8edf4", gridStrong: "#cbd5e1", net: "#94a3b8",
  text: "#0f172a", muted: "#5b6b82",
  scout: "#0891b2", courier: "#059669", heavy: "#ea580c",
  violet: "#7c3aed", gold: "#ca8a04", sky: "#2563eb", pink: "#db2777", lime: "#65a30d",
  bad: "#dc2626", ok: "#16a34a"
};
const PAL = [C.scout, C.courier, C.heavy, C.violet, C.gold, C.sky, C.pink, C.lime];
const MONO = '"IBM Plex Mono", ui-monospace, monospace';
const SANS = '"IBM Plex Sans", system-ui, sans-serif';

/* ---------- helpers ---------- */
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const seg = (p, a, b) => clamp((p - a) / (b - a));
const lerp = (a, b, t) => a + (b - a) * t;
const ease = t => (t < .5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
function rng(seed) {
  return function () {
    seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) { let u = 0, v = 0; while (!u) u = r(); while (!v) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
function rgba(hex, a) { const n = parseInt(hex.slice(1), 16); return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`; }
const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r); ctx.closePath();
}
function line(ctx, pts, col, w = 2, a = 1, dash = null) {
  if (a <= 0) return;
  ctx.save(); ctx.strokeStyle = rgba(col, a); ctx.lineWidth = w; ctx.lineJoin = "round"; ctx.lineCap = "round";
  if (dash) ctx.setLineDash(dash);
  ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke(); ctx.restore();
}
function along(pts, t) {
  const ls = []; let L = 0;
  for (let i = 1; i < pts.length; i++) { const l = dist(pts[i], pts[i - 1]); ls.push(l); L += l; }
  let d = clamp(t) * L;
  for (let i = 0; i < ls.length; i++) {
    if (d <= ls[i] || i === ls.length - 1) { const u = ls[i] ? Math.min(1, d / ls[i]) : 0; return [lerp(pts[i][0], pts[i + 1][0], u), lerp(pts[i][1], pts[i + 1][1], u)]; }
    d -= ls[i];
  }
  return pts[0];
}
function bez(p0, c, p1, n = 36) {
  const out = [];
  for (let i = 0; i <= n; i++) { const t = i / n, m = 1 - t; out.push([m * m * p0[0] + 2 * m * t * c[0] + t * t * p1[0], m * m * p0[1] + 2 * m * t * c[1] + t * t * p1[1]]); }
  return out;
}
function text(ctx, s, x, y, col = C.muted, size = 12, align = "left", font = SANS, weight = 400) {
  ctx.save(); ctx.fillStyle = col; ctx.font = `${weight} ${size}px ${font}`; ctx.textAlign = align; ctx.fillText(s, x, y); ctx.restore();
}
function pill(ctx, s, x, y, col, alpha = 1) {
  if (alpha <= 0) return;
  ctx.save(); ctx.globalAlpha = alpha; ctx.font = `500 11px ${MONO}`;
  const w = ctx.measureText(s).width + 16;
  x = clamp(x, 6, W - w - 6);
  ctx.fillStyle = "rgba(255,255,255,.94)"; roundRect(ctx, x, y - 13, w, 20, 10); ctx.fill();
  ctx.fillStyle = rgba(col, .16); ctx.fill(); ctx.strokeStyle = rgba(col, .75); ctx.lineWidth = 1; ctx.stroke();
  ctx.fillStyle = col; ctx.fillText(s, x + 8, y + 1); ctx.restore();
}
function backdrop(ctx) {
  ctx.fillStyle = C.bg; ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1;
  for (let x = 0; x <= W; x += 40) { ctx.beginPath(); ctx.moveTo(x + .5, 0); ctx.lineTo(x + .5, H); ctx.stroke(); }
  for (let y = 0; y <= H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y + .5); ctx.lineTo(W, y + .5); ctx.stroke(); }
}
function drone(ctx, x, y, col, label, ring = 0) {
  ctx.save(); ctx.translate(x, y); ctx.strokeStyle = col; ctx.lineWidth = 1.5;
  for (const [dx, dy] of [[-7, -7], [7, -7], [-7, 7], [7, 7]]) {
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(dx, dy); ctx.stroke();
    ctx.beginPath(); ctx.arc(dx, dy, 3.2, 0, 7); ctx.stroke();
  }
  ctx.fillStyle = col; ctx.beginPath(); ctx.arc(0, 0, 3.5, 0, 7); ctx.fill();
  if (ring) { ctx.strokeStyle = rgba(col, .55); ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(0, 0, ring, 0, 7); ctx.stroke(); ctx.setLineDash([]); }
  if (label) { ctx.fillStyle = col; ctx.font = `500 11px ${MONO}`; ctx.fillText(label, 11, -10); }
  ctx.restore();
}
function padMark(ctx, x, y, col) { ctx.save(); ctx.strokeStyle = rgba(col, .55); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, 11, 0, 7); ctx.stroke(); ctx.restore(); }
function target(ctx, x, y, col) { ctx.save(); ctx.strokeStyle = rgba(col, .85); ctx.lineWidth = 1.5; ctx.strokeRect(x - 6, y - 6, 12, 12); ctx.fillStyle = rgba(col, .25); ctx.fillRect(x - 6, y - 6, 12, 12); ctx.restore(); }
function burst(ctx, x, y, a = 1, r = 13) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a; ctx.fillStyle = rgba(C.bad, .25); ctx.strokeStyle = C.bad; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke();
  ctx.fillStyle = C.bad; ctx.font = `700 13px ${SANS}`; ctx.textAlign = "center"; ctx.fillText("!", x, y + 5); ctx.restore();
}
/* plan between two points bent sideways by `offset` (to the drone's right), with optional noise */
function planPts(S, G, offset, noise, seed, n = 36) {
  const mid = [(S[0] + G[0]) / 2, (S[1] + G[1]) / 2];
  const dx = G[0] - S[0], dy = G[1] - S[1], L = Math.hypot(dx, dy) || 1;
  const r = [-dy / L, dx / L];
  const base = bez(S, [mid[0] + r[0] * 2 * offset, mid[1] + r[1] * 2 * offset], G, n);
  if (!noise) return base;
  const R = rng(seed), ph = [R() * 6.28, R() * 6.28, R() * 6.28, R() * 6.28], am = [gauss(R), gauss(R), gauss(R), gauss(R)];
  return base.map((p, i) => {
    const u = i / n, env = Math.sin(Math.PI * u);
    const nx = noise * env * (am[0] * Math.sin(3 * Math.PI * u + ph[0]) * .6 + am[1] * Math.sin(6 * Math.PI * u + ph[1]) * .4);
    const ny = noise * env * (am[2] * Math.sin(3 * Math.PI * u + ph[2]) * .6 + am[3] * Math.sin(6 * Math.PI * u + ph[3]) * .4);
    return [p[0] + nx, p[1] + ny];
  });
}
/* time-synchronised conflicts: same index = same moment */
function conflictsOf(paths, thr) {
  const out = [];
  for (let i = 0; i < paths.length; i++) for (let j = i + 1; j < paths.length; j++) {
    let best = Infinity, at = null;
    for (let k = 0; k < paths[i].length; k++) {
      const d = dist(paths[i][k], paths[j][k]);
      if (d < best) { best = d; at = [(paths[i][k][0] + paths[j][k][0]) / 2, (paths[i][k][1] + paths[j][k][1]) / 2]; }
    }
    if (best < thr) out.push({ i, j, x: at[0], y: at[1] });
  }
  return out;
}
function drawBursts(ctx, conf, a = 1) {
  const shown = [];
  conf.forEach(c => { if (!shown.some(s => Math.hypot(s[0] - c.x, s[1] - c.y) < 14)) { shown.push([c.x, c.y]); burst(ctx, c.x, c.y, a); } });
}

/* ---------- 1. FCFS ---------- */
function drawFCFS(ctx, p) {
  const D = [
    { s: [120, 250], g: [680, 250], c: C.scout, n: "UAV-1" },
    { s: [400, 60], g: [400, 440], c: C.courier, n: "UAV-2" },
    { s: [600, 430], g: [720, 110], c: C.heavy, n: "UAV-3" }
  ];
  const fil = [seg(p, 0, .08), seg(p, .1, .18), seg(p, .26, .32)];
  const fly = p >= .34;
  D.forEach((d, i) => {
    padMark(ctx, d.s[0], d.s[1], d.c); target(ctx, d.g[0], d.g[1], d.c);
    const f = ease(fil[i]);
    if (f > 0) {
      const e = [lerp(d.s[0], d.g[0], f), lerp(d.s[1], d.g[1], f)];
      line(ctx, [d.s, e], d.c, 28, fly ? .08 : .18);
      line(ctx, [d.s, e], d.c, 1.5, .7, [6, 5]);
    }
  });
  if (p >= .18 && p < .34) {
    const k = seg(p, .18, .21);
    ctx.save(); ctx.fillStyle = rgba(C.bad, .25 + .25 * k * Math.abs(Math.sin(p * 60)));
    ctx.fillRect(386, 236, 28, 28); ctx.strokeStyle = C.bad; ctx.lineWidth = 2; ctx.strokeRect(386, 236, 28, 28); ctx.restore();
    pill(ctx, "Overlaps Plan 1 in space and time", 424, 226, C.bad);
  }
  if (p >= .08) pill(ctx, "Plan 1 approved", 96, 222, C.scout);
  if (p >= .26) pill(ctx, "Plan 2 delayed +12 s", 420, 100, C.courier);
  if (p >= .32) pill(ctx, "Plan 3 approved", 520, 466, C.heavy);
  const a = along([D[0].s, D[0].g], seg(p, .34, .84));
  const b = along([D[1].s, D[1].g], seg(p, .58, 1));
  const c = along([D[2].s, D[2].g], seg(p, .34, .8));
  if (p >= .34 && p < .58) {
    ctx.save(); ctx.strokeStyle = C.courier; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(400, 60, 17, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * (1 - seg(p, .34, .58))); ctx.stroke(); ctx.restore();
    text(ctx, "waiting on pad", 424, 64, C.courier, 11, "left", MONO);
  }
  drone(ctx, a[0], a[1], C.scout, "UAV-1");
  drone(ctx, b[0], b[1], C.courier, p < .34 ? "UAV-2" : "");
  drone(ctx, c[0], c[1], C.heavy, "UAV-3");
  pill(ctx, p < .34 ? "Strategic phase · plans filed in order" : "Flight phase · approved plans never meet", 14, 26, fly ? C.ok : C.text);
}

/* ---------- 2. SIPP ---------- */
function drawSIPP(ctx, p) {
  const x0 = 120, y0 = 60, cs = 40, cols = 14, rows = 9;
  const exp = seg(p, .12, .35), maxd = 15;
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const d = Math.abs(c - 7) + r;
    if (exp > 0 && d / maxd <= exp) { ctx.fillStyle = rgba(C.courier, .09); ctx.fillRect(x0 + c * cs + 1, y0 + r * cs + 1, cs - 2, cs - 2); }
  }
  ctx.strokeStyle = C.gridStrong; ctx.lineWidth = 1;
  for (let c = 0; c <= cols; c++) { ctx.beginPath(); ctx.moveTo(x0 + c * cs + .5, y0); ctx.lineTo(x0 + c * cs + .5, y0 + rows * cs); ctx.stroke(); }
  for (let r = 0; r <= rows; r++) { ctx.beginPath(); ctx.moveTo(x0, y0 + r * cs + .5); ctx.lineTo(x0 + cols * cs, y0 + r * cs + .5); ctx.stroke(); }
  line(ctx, [[140, 240], [660, 240]], C.scout, 2, .55, [6, 6]);
  pill(ctx, "UAV-1 planned first (priority 1)", 128, 212, C.scout);
  ctx.save(); ctx.strokeStyle = C.gold; ctx.lineWidth = 2; ctx.strokeRect(400, 220, 40, 40); ctx.restore();
  text(ctx, "C", 404, 234, C.gold, 12, "left", MONO, 500);
  padMark(ctx, 420, 80, C.courier); target(ctx, 420, 400, C.courier);
  if (exp >= 1) line(ctx, [[420, 80], [420, 400]], C.courier, 2, .6);
  if (exp > 0 && exp < 1) pill(ctx, "A* search over (cell, time window)", 470, 96, C.courier);

  // timeline of cell C
  const tx0 = 120, tx1 = 680, ty = 456, map = t => lerp(tx0, tx1, seg(t, .35, 1));
  text(ctx, "Cell C over time", tx0, ty - 8, C.muted, 11, "left", MONO);
  ctx.fillStyle = rgba(C.ok, .28); roundRect(ctx, tx0, ty, tx1 - tx0, 14, 4); ctx.fill();
  ctx.fillStyle = rgba(C.bad, .75); ctx.fillRect(map(.604), ty, map(.742) - map(.604), 14);
  text(ctx, "busy: UAV-1", map(.604), ty - 8, C.bad, 11, "left", MONO);
  text(ctx, "safe", tx0 + 6, ty + 11, C.ok, 10, "left", MONO, 500);
  text(ctx, "safe", map(.742) + 6 + 70, ty + 11, C.ok, 10, "left", MONO, 500);
  if (exp >= 1) {
    ctx.save(); ctx.strokeStyle = C.courier; ctx.lineWidth = 2; ctx.strokeRect(map(.75), ty - 2, map(.79) - map(.75), 18); ctx.restore();
    text(ctx, "UAV-2 crosses", map(.79) + 6, ty - 8, C.courier, 11, "left", MONO);
  }
  if (p >= .35) { ctx.fillStyle = C.text; ctx.fillRect(map(p) - 1, ty - 4, 2, 22); }

  // drones
  const ax = lerp(140, 660, seg(p, .35, .95));
  let r;
  if (p < .47) r = 3 * seg(p, .35, .47);
  else if (p < .75) r = 3;
  else r = 3 + 5 * seg(p, .75, .95);
  const waiting = p >= .47 && p < .75;
  drone(ctx, ax, 240, C.scout, "");
  drone(ctx, 420, 80 + 40 * r, C.courier, "UAV-2", waiting ? 16 : 0);
  if (waiting) pill(ctx, "waits for a safe interval", 446, 196, C.courier);
  pill(ctx, p < .12 ? "Step 1 · find free time windows" : p < .35 ? "Step 2 · search" : "Step 3 · fly the timed path", 14, 26, C.text);
}

/* ---------- 3. Corridor SIPP ---------- */
const CN = Array.from({ length: 8 }, (_, k) => [400 + 190 * Math.cos(k * Math.PI / 4), 250 + 190 * Math.sin(k * Math.PI / 4)]);
const CH = Array.from({ length: 8 }, (_, k) => [400 + 40 * Math.cos(k * Math.PI / 4), 250 + 40 * Math.sin(k * Math.PI / 4)]);
function drawCorridor(ctx, p) {
  const corridor = (a, b) => { line(ctx, [a, b], C.text, 10, .05); line(ctx, [a, b], C.net, 1.2, 1); };
  for (let k = 0; k < 8; k++) { corridor(CN[k], CH[k]); corridor(CN[k], CN[(k + 1) % 8]); }
  ctx.save(); ctx.strokeStyle = C.net; ctx.lineWidth = 1.2; ctx.beginPath(); ctx.arc(400, 250, 40, 0, 7); ctx.stroke(); ctx.restore();
  text(ctx, "HUB", 400, 254, C.muted, 10, "center", MONO);
  CN.forEach(n => { ctx.fillStyle = C.net; ctx.beginPath(); ctx.arc(n[0], n[1], 3, 0, 7); ctx.fill(); });

  const A = [CN[4], CH[4], CH[0], CN[0]];
  const B = [CN[6], CH[6], CH[2], CN[2]];
  const Cc = [CN[3], CN[2], CN[1]];
  const res = [seg(p, 0, .1), seg(p, .1, .2), seg(p, .2, .3)];
  [[A, C.scout], [B, C.courier], [Cc, C.heavy]].forEach(([pts, col], i) => { if (res[i] > 0) line(ctx, pts, col, 6, .35 * res[i]); });
  if (res[0] > 0) pill(ctx, "UAV-1 · hub 10–14 s", 450, 206, C.scout, res[0]);
  if (res[1] > 0) pill(ctx, "UAV-2 · hub 15–19 s", 450, 306, C.courier, res[1]);
  if (p >= .2) {
    line(ctx, [CN[3], CN[1]], C.muted, 1.5, .8, [5, 6]);
    pill(ctx, "direct line is free, but not a corridor", 280, 372, C.muted, seg(p, .2, .26));
  }
  const a = along(A, seg(p, .3, .8));
  let b;
  if (p < .63) b = along([B[0], B[1]], seg(p, .3, .63));
  else if (p < .71) b = along([B[1], B[2]], seg(p, .63, .71));
  else b = along([B[2], B[3]], seg(p, .71, .86));
  const c = along(Cc, seg(p, .3, .9));
  drone(ctx, a[0], a[1], C.scout, "UAV-1");
  drone(ctx, b[0], b[1], C.courier, "UAV-2");
  drone(ctx, c[0], c[1], C.heavy, "UAV-3");
  if (p >= .3 && p < .63) pill(ctx, "slows down to meet its hub slot", b[0] + 16, b[1] + 22, C.courier);
  pill(ctx, p < .3 ? "Reserve corridor segments and hub slots" : "Fly only along corridors", 14, 26, C.text);
}

/* ---------- 4/5. MPPI & CEM ---------- */
const OB = { x: 400, y: 272, r: 58 };
function sceneCurve(a, b, c) {
  const pts = [];
  for (let i = 0; i <= 40; i++) { const u = i / 40; pts.push([lerp(110, 690, u), 250 - a * Math.sin(Math.PI * u) + b * Math.sin(2 * Math.PI * u) + c * Math.sin(3 * Math.PI * u)]); }
  return pts;
}
function curveCost(pts) {
  let L = 0, pen = 0;
  pts.forEach((p, i) => { if (i) L += dist(p, pts[i - 1]); const d = Math.hypot(p[0] - OB.x, p[1] - OB.y); if (d < OB.r + 16) pen += OB.r + 16 - d; });
  return { cost: L / 580 + pen / 40, hit: pen > 0 };
}
function buildSampling(kind) {
  const means = kind === "mppi" ? [0, 42, 74, 96, 106] : [0, 58, 92, 106, 110];
  const sig = kind === "mppi" ? [55, 55, 55, 55, 55] : [55, 32, 16, 8, 5];
  const iters = [];
  for (let k = 0; k < 4; k++) {
    const R = rng(100 + k + (kind === "cem" ? 50 : 0));
    const samples = [];
    for (let n = 0; n < 28; n++) {
      const pts = sceneCurve(means[k] + sig[k] * gauss(R), sig[k] * .4 * gauss(R), sig[k] * .3 * gauss(R));
      samples.push(Object.assign({ pts }, curveCost(pts)));
    }
    const mn = Math.min(...samples.map(s => s.cost));
    samples.forEach(s => (s.w = Math.exp(-(s.cost - mn) / .12)));
    const mx = Math.max(...samples.map(s => s.w));
    samples.forEach(s => (s.w /= mx));
    [...samples].sort((x, y) => x.cost - y.cost).slice(0, 4).forEach(s => (s.elite = true));
    iters.push(samples);
  }
  return { means, sig, iters };
}
const SAMP = { mppi: buildSampling("mppi"), cem: buildSampling("cem") };
function drawSampling(ctx, p, kind) {
  const S = SAMP[kind];
  ctx.save(); ctx.fillStyle = rgba(C.bad, .12); ctx.strokeStyle = rgba(C.bad, .7); ctx.setLineDash([5, 5]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(OB.x, OB.y, OB.r, 0, 7); ctx.fill(); ctx.stroke(); ctx.restore();
  text(ctx, "reserved by another drone", OB.x, OB.y + OB.r + 18, C.bad, 11, "center", MONO);
  padMark(ctx, 110, 250, C.scout); target(ctx, 690, 250, C.scout);
  const k = p >= 1 ? 3 : Math.floor(p * 4), q = p >= 1 ? 1 : (p * 4) % 1;
  const fadeIn = seg(q, 0, .3), judge = seg(q, .45, .6), fadeOut = seg(q, .75, 1), upd = ease(seg(q, .7, 1));
  const m = lerp(S.means[k], S.means[k + 1], upd);
  const sg = lerp(S.sig[k], S.sig[k + 1], upd);
  if (kind === "cem") {
    const up = sceneCurve(m + 2 * sg, 0, 0), dn = sceneCurve(m - 2 * sg, 0, 0).reverse();
    ctx.save(); ctx.fillStyle = rgba(C.gold, .07); ctx.beginPath();
    up.concat(dn).forEach((pt, i) => (i ? ctx.lineTo(pt[0], pt[1]) : ctx.moveTo(pt[0], pt[1]))); ctx.closePath(); ctx.fill(); ctx.restore();
  }
  S.iters[k].forEach(s => {
    let col = C.muted, a = .35, w = 1.2;
    if (kind === "mppi") {
      if (judge > 0) col = s.hit ? C.bad : C.scout;
      a = lerp(.35, .06 + .85 * s.w, judge);
    } else {
      if (judge > 0) col = s.elite ? C.gold : s.hit ? C.bad : C.muted;
      a = lerp(.35, s.elite ? .95 : .07, judge);
      if (s.elite && judge > 0) w = 2;
    }
    line(ctx, s.pts, col, w, a * fadeIn * (1 - .85 * fadeOut));
  });
  line(ctx, sceneCurve(m, 0, 0), C.text, 3, .95);
  drone(ctx, 110, 250, C.scout, "UAV-1");
  pill(ctx, `Iteration ${k + 1} / 4`, 14, 26, C.text);
  const phase = q < .45 ? "sample copies" : q < .7 ? (kind === "mppi" ? "weight by score" : "keep the elite") : (kind === "mppi" ? "weighted average" : "refit mean + spread");
  pill(ctx, phase, 120, 26, kind === "mppi" ? C.scout : C.gold);
  text(ctx, kind === "mppi" ? "sampling spread (fixed)" : "sampling spread (shrinks)", 786, 22, C.muted, 11, "right", MONO);
  ctx.fillStyle = rgba(C.text, .15); ctx.fillRect(786 - 110, 30, 110, 6);
  ctx.fillStyle = kind === "mppi" ? C.scout : C.gold; ctx.fillRect(786 - 110, 30, 110 * sg / 55, 6);
  text(ctx, "dark line = current plan", 14, 486, C.muted, 11, "left", MONO);
}

/* ---------- 6. D4ORM ---------- */
const D6 = Array.from({ length: 6 }, (_, k) => { const t = k * Math.PI / 3; return { S: [400 + 180 * Math.cos(t), 250 + 180 * Math.sin(t)], G: [400 - 180 * Math.cos(t), 250 - 180 * Math.sin(t)], c: PAL[k] }; });
function noiseBar(ctx, frac, label2) {
  const x = 30, y1 = 110, y2 = 390;
  text(ctx, "noise", x + 5, y1 - 12, C.muted, 11, "center", MONO);
  ctx.fillStyle = rgba(C.text, .12); roundRect(ctx, x, y1, 10, y2 - y1, 5); ctx.fill();
  const h = (y2 - y1) * clamp(frac);
  ctx.fillStyle = C.violet; roundRect(ctx, x, y2 - h, 10, Math.max(h, 2), 5); ctx.fill();
  text(ctx, label2, x + 5, y2 + 18, C.muted, 11, "center", MONO);
}
function drawD4ORM(ctx, p) {
  let it, q, o0, o1, nmax;
  if (p < .5) { it = 1; q = seg(p, 0, .46); o0 = 0; o1 = 36; nmax = 48; }
  else { it = 2; q = seg(p, .5, .96); o0 = 36; o1 = 62; nmax = 26; }
  const step = Math.min(7, Math.floor(q * 8));
  const nu = nmax * Math.pow(1 - q, 1.3), off = lerp(o0, o1, ease(q));
  D6.forEach((d, k) => {
    padMark(ctx, d.S[0], d.S[1], d.c); target(ctx, d.G[0], d.G[1], d.c);
    if (nu > 4) for (let s = 0; s < 3; s++) line(ctx, planPts(d.S, d.G, off, nu * 1.5, k * 1000 + step * 10 + s + it * 7), d.c, 1, .2);
  });
  D6.forEach((d, k) => line(ctx, planPts(d.S, d.G, off, nu * .6, k * 1000 + step * 10 + 9 + it * 7), d.c, 2.2, .9));
  const conf = conflictsOf(D6.map(d => planPts(d.S, d.G, off, 0)), 44);
  drawBursts(ctx, conf);
  D6.forEach((d, k) => drone(ctx, d.S[0], d.S[1], d.c, ""));
  noiseBar(ctx, nu / 48, `${step + 1}/8`);
  pill(ctx, `Iteration ${it} · denoising step ${step + 1} of 8`, 14, 26, C.violet);
  if (p >= .46 && p < .5) pill(ctx, "restart from the improved plan", 300, 26, C.text);
  pill(ctx, conf.length ? `${conf.length} conflicting pair${conf.length > 1 ? "s" : ""}` : "0 conflicts", 640, 26, conf.length ? C.bad : C.ok);
  text(ctx, "No neural network: each variation is scored by simulating all drones together", 14, 486, C.muted, 11, "left", MONO);
}

/* ---------- 7. D4ORM-D ---------- */
const deg = a => a * Math.PI / 180, cpos = a => [400 + 190 * Math.cos(deg(a)), 250 + 190 * Math.sin(deg(a))];
const GOALS = { 0: 180, 1: 135, 2: 270, 3: 45, 4: 0, 5: 200, 6: 90, 7: 340 };
const D8 = Array.from({ length: 8 }, (_, k) => ({ S: cpos(k * 45), G: cpos(GOALS[k]), c: PAL[k] }));
const DD = (() => {
  const straight = D8.map(d => planPts(d.S, d.G, 0, 0));
  const conf = conflictsOf(straight, 30);
  const par = D8.map((_, i) => i), find = i => (par[i] === i ? i : (par[i] = find(par[i])));
  conf.forEach(c => { par[find(c.i)] = find(c.j); });
  const failed = D8.map((_, i) => conf.some(c => c.i === i || c.j === i));
  const groups = {};
  D8.forEach((_, i) => { if (failed[i]) (groups[find(i)] = groups[find(i)] || []).push(i); });
  const glist = Object.values(groups).sort((a, b) => b.length - a.length).map((m, gi) => {
    const pts = conf.filter(c => m.includes(c.i));
    const cx = pts.reduce((s, c) => s + c.x, 0) / pts.length, cy = pts.reduce((s, c) => s + c.y, 0) / pts.length;
    return { members: m, cx, cy, name: String.fromCharCode(65 + gi), off: m.length >= 3 ? 60 : 25 };
  });
  const off = D8.map((_, i) => { const g = glist.find(g => g.members.includes(i)); return g ? g.off : 0; });
  const finalConf = conflictsOf(D8.map((d, i) => planPts(d.S, d.G, off[i], 0)), 30);
  return { conf, failed, glist, off, finalConf };
})();
function drawD4ORMD(ctx, p) {
  D8.forEach(d => { padMark(ctx, d.S[0], d.S[1], d.c); target(ctx, d.G[0], d.G[1], d.c); });
  if (p < .3) {
    const q = seg(p, 0, .3), step = Math.min(5, Math.floor(q * 6));
    D8.forEach((d, k) => line(ctx, planPts(d.S, d.G, 0, (1 - q) * 34, k * 77 + step), d.c, 2, .85));
    pill(ctx, "Phase 1 · D4ORM pass, collisions ignored", 14, 26, C.violet);
  } else if (p < .45) {
    const a = seg(p, .3, .38);
    D8.forEach((d, k) => line(ctx, planPts(d.S, d.G, 0, 0), d.c, 2, DD.failed[k] ? .5 : .95, DD.failed[k] ? [6, 5] : null));
    drawBursts(ctx, DD.conf, a);
    DD.glist.forEach(g => {
      ctx.save(); ctx.globalAlpha = a; ctx.strokeStyle = C.bad; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(g.cx, g.cy, 44, 0, 7); ctx.stroke(); ctx.restore();
      pill(ctx, `Group ${g.name} · ${g.members.length} drones`, g.cx + 40, g.cy - 48, C.bad, a);
    });
    pill(ctx, "Phase 2 · find failed drones, group by collision", 14, 26, C.bad);
  } else {
    const q = seg(p, .45, .95), step = Math.min(7, Math.floor(q * 8));
    D8.forEach((d, k) => {
      if (DD.failed[k]) line(ctx, planPts(d.S, d.G, DD.off[k] * ease(q), (1 - q) * 28, k * 91 + step), d.c, 2.2, .9);
      else line(ctx, planPts(d.S, d.G, 0, 0), d.c, 2, .95);
    });
    DD.glist.forEach(g => {
      const a = 1 - seg(q, 0, .5);
      ctx.save(); ctx.globalAlpha = a; ctx.strokeStyle = C.bad; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(g.cx, g.cy, 44, 0, 7); ctx.stroke(); ctx.restore();
    });
    if (p >= .95) {
      const n = DD.finalConf.length;
      pill(ctx, n ? `${n} conflicts left` : "0 conflicts · all drones succeed", 560, 26, n ? C.bad : C.ok);
    }
    pill(ctx, "Phase 3 · re-plan only the failed groups", 14, 26, C.violet);
  }
  D8.forEach((d, k) => {
    drone(ctx, d.S[0], d.S[1], d.c, "");
    if (p >= .3 && !DD.failed[k]) pill(ctx, "fixed", d.S[0] + 12, d.S[1] + 24, C.ok);
  });
  if (p >= .45) text(ctx, "Fixed drones stay put and act as moving obstacles for the groups", 14, 486, C.muted, 11, "left", MONO);
}

/* ---------- 8. ECBS ---------- */
function box(ctx, x, y, w, h, l1, l2, col, a, strong) {
  if (a <= 0) return;
  ctx.save(); ctx.globalAlpha = a;
  ctx.fillStyle = "#f1f5f9"; roundRect(ctx, x, y, w, h, 8); ctx.fill();
  ctx.strokeStyle = col; ctx.lineWidth = strong ? 2.5 : 1.2; ctx.stroke();
  ctx.fillStyle = C.text; ctx.font = `600 12px ${SANS}`; ctx.textAlign = "center"; ctx.fillText(l1, x + w / 2, y + 20);
  ctx.fillStyle = C.muted; ctx.font = `400 11px ${MONO}`; ctx.fillText(l2, x + w / 2, y + 38);
  ctx.restore();
}
function drawECBS(ctx, p) {
  const As = [90, 250], Ag = [490, 250], Bs = [290, 50], Bg = [290, 450], M = [290, 250];
  const aDet = bez(As, [290, 110], Ag), bDet = bez(Bs, [400, 250], Bg);
  ctx.strokeStyle = C.gridStrong; ctx.beginPath(); ctx.moveTo(535.5, 20); ctx.lineTo(535.5, 480); ctx.stroke();
  text(ctx, "Constraint tree", 675, 50, C.muted, 11, "center", MONO);
  padMark(ctx, ...As, C.scout); target(ctx, ...Ag, C.scout); padMark(ctx, ...Bs, C.courier); target(ctx, ...Bg, C.courier);
  const flying = p >= .62;
  line(ctx, [As, Ag], C.scout, 2, flying ? .9 : .6, flying ? null : [6, 5]);
  if (!flying) line(ctx, [Bs, Bg], C.courier, 2, .6, [6, 5]);
  if (p < .62) burst(ctx, M[0], M[1], seg(p, .06, .12));
  if (p >= .06 && p < .62) pill(ctx, "conflict at C, t = 5 s", 306, 236, C.bad, seg(p, .06, .12));
  if (p >= .2 && p < .38) { line(ctx, aDet, C.gold, 2.5, .9, [4, 4]); pill(ctx, "re-plan UAV-1 around C", 210, 96, C.gold); }
  if (p >= .38 && p < .55) { line(ctx, bDet, C.gold, 2.5, .9, [4, 4]); pill(ctx, "re-plan UAV-2 around C", 330, 160, C.gold); }
  if (flying) line(ctx, bDet, C.courier, 2, .9);
  // tree
  const ra = seg(p, .1, .2), c1 = seg(p, .2, .26), c2 = seg(p, .38, .44), pick = p >= .55;
  box(ctx, 585, 70, 180, 50, "Root", "cost 20 · 1 conflict", C.muted, ra, false);
  if (c1 > 0) line(ctx, [[675, 120], [615, 190]], C.muted, 1.2, c1);
  if (c2 > 0) line(ctx, [[675, 120], [735, 190]], C.muted, 1.2, c2);
  box(ctx, 558, 190, 114, 52, "UAV-1 avoids C", "cost 23", pick ? C.gridStrong : C.gold, c1 * (pick ? .45 : 1), false);
  box(ctx, 678, 190, 114, 52, "UAV-2 avoids C", "cost 21 · 0 conf.", pick ? C.ok : C.gold, c2, pick);
  if (pick) { pill(ctx, "cheapest conflict-free node", 600, 274, C.ok); text(ctx, "ECBS may also accept nodes within", 675, 320, C.muted, 11, "center", MONO); text(ctx, "w × best cost to search faster", 675, 336, C.muted, 11, "center", MONO); }
  const a = flying ? along([As, Ag], seg(p, .62, .95)) : As;
  const b = flying ? along(bDet, seg(p, .62, .95)) : Bs;
  drone(ctx, a[0], a[1], C.scout, "UAV-1");
  drone(ctx, b[0], b[1], C.courier, "UAV-2");
  pill(ctx, p < .2 ? "Plan each drone alone" : p < .55 ? "Branch on the conflict" : p < .62 ? "Pick the best branch" : "Fly the solution", 14, 26, C.text);
}

const ALGOS = [
  { id: "fcfs", tab: "FCFS", name: "FCFS on 4D operational intents", family: "search · rules", role: "industry baseline",
    idea: "Flight plans are booked like meeting rooms. A plan that overlaps an approved one in space and time is delayed until it doesn't.",
    steps: [[0, .18, "Each drone files its 4D plan, in order of request"], [.18, .34, "An overlap with an approved plan delays the newcomer"], [.34, 1.01, "Fly: approved plans never meet"]],
    pro: "What U-space and ASTM F3548-21 actually do; separation is guaranteed.", con: "Resolves conflicts by waiting; the first request always wins.",
    cite: "[ASTM-F3548]", draw: drawFCFS },
  { id: "sipp", tab: "SIPP", name: "SIPP · Safe Interval Path Planning", family: "search", role: "classical baseline",
    idea: "List when each cell is free (its safe intervals), then search over (cell, time window) pairs for the earliest arrival. Drones are planned one at a time.",
    steps: [[0, .12, "Mark when each cell is busy because of higher-priority drones"], [.12, .35, "A* search over (cell, safe interval) pairs"], [.35, 1.01, "Fly: UAV-2 waits until cell C is free, then crosses"]],
    pro: "Fast, exact separation checks, optimal for one drone on its graph.", con: "One drone at a time: the priority order decides who gets the good route.",
    cite: "[Phillips11] · any-angle 3D version [Yakovlev17]", draw: drawSIPP },
  { id: "corridor-sipp", tab: "Corridor SIPP", name: "Corridor SIPP", family: "search", role: "structured-airspace concept",
    idea: "The same SIPP search, but drones may only fly along corridors. Each corridor segment and the hub are booked for a time slot.",
    steps: [[0, .3, "Reserve corridor segments and hub slots in time"], [.3, .62, "UAV-2 slows down so it reaches the hub when its slot opens"], [.62, 1.01, "UAV-3 follows the ring even though the direct line is free"]],
    pro: "Predictable, easy to supervise, cheap in dense constrained cities.", con: "Rigid: drones detour even through free airspace.",
    cite: "[Phillips11] · [Sacharny-Lanes] · [Sunil15]", draw: drawCorridor },
  { id: "mppi", tab: "MPPI", name: "MPPI · Model Predictive Path Integral", family: "sampling", role: "sampling baseline", cycles: 4,
    idea: "Make many noisy copies of the plan, score each one, and replace the plan with a weighted average where good copies count most.",
    steps: [[0, .45, "Sample 28 noisy copies of the current plan"], [.45, .7, "Score them: copies through reserved space get almost no weight"], [.7, 1.01, "New plan = weighted average of all copies"]],
    pro: "Simple, parallel, works with any drone model.", con: "Fixed noise explores poorly; separation is only a penalty.",
    cite: "[Williams18] · baseline in [Zhang26]", draw: (c, p) => drawSampling(c, p, "mppi") },
  { id: "cem", tab: "CEM", name: "CEM · Cross-Entropy Method", family: "sampling", role: "sampling baseline", cycles: 4,
    idea: "Sample copies around the current plan, keep only the best few (the elite), and refit both the plan and the sampling spread to them.",
    steps: [[0, .45, "Sample copies from the current mean ± spread"], [.45, .7, "Keep the elite (5 % of samples in our code)"], [.7, 1.01, "Refit the mean and shrink the spread"]],
    pro: "Adapts its own exploration; very few parameters.", con: "Can lock in too early and throws most samples away.",
    cite: "[DeBoer05] · baseline in [Zhang26]", draw: (c, p) => drawSampling(c, p, "cem") },
  { id: "d4orm", tab: "D4ORM", name: "D4ORM · diffusion denoising", family: "sampling · diffusion", role: "ablation of main method",
    idea: "Start from a very noisy version of everyone's plan and remove the noise step by step, each time nudging all drones toward better-scoring variations. Then repeat from the improved plan.",
    steps: [[0, .25, "Sample noisy variations of all drones' plans at once"], [.25, .46, "Lower the noise each step and move toward high-scoring variations"], [.46, 1.01, "Iteration 2: deform the improved plan again with smaller changes"]],
    pro: "Big exploratory moves early, fine ones late, so it escapes traps that catch MPPI.", con: "Joint optimisation of every drone weakens as the fleet grows.",
    cite: "[Zhang26] Alg. 1–2", draw: drawD4ORM },
  { id: "d4orm-d", tab: "D4ORM-D", name: "D4ORM-D · decoupled", family: "sampling · diffusion", role: "main method",
    idea: "Run D4ORM once, find the drones that failed, group the ones that collide with each other, and re-plan only those groups while the rest stay fixed.",
    steps: [[0, .3, "One D4ORM pass, ignoring collisions"], [.3, .45, "Find failed drones and group them by collision"], [.45, 1.01, "Re-plan only the failed groups; fixed drones are moving obstacles"]],
    pro: "Scales to large fleets by working on small groups.", con: "Still a soft separation penalty; needs a final safety check.",
    cite: "[Zhang26] Alg. 3", draw: drawD4ORMD },
  { id: "ecbs", tab: "ECBS", name: "ECBS · Enhanced Conflict-Based Search", family: "search", role: "optional",
    idea: "Plan every drone alone. When two plans conflict, branch: one branch makes drone A avoid the spot, the other makes drone B avoid it. Keep the cheapest conflict-free branch.",
    steps: [[0, .2, "Plan each drone alone and find the first conflict"], [.2, .55, "Branch: UAV-1 avoids C, or UAV-2 avoids C"], [.55, .62, "Pick the cheapest conflict-free branch"], [.62, 1.01, "Fly the solution"]],
    pro: "The standard multi-agent baseline; proven on quadrotor swarms.", con: "Can blow up in very congested airspace.",
    cite: "[Hoenig18] · [Moldagalieva24]", draw: drawECBS }
];

/* ---------- process animations (SkyMind deck) ---------- */
function packet(ctx, a, b, t, col) {
  if (t <= 0 || t >= 1) return;
  const e = ease(t), x = lerp(a[0], b[0], e), y = lerp(a[1], b[1], e);
  ctx.save(); ctx.shadowColor = col; ctx.shadowBlur = 16; ctx.fillStyle = col;
  ctx.beginPath(); ctx.arc(x, y, 6, 0, 7); ctx.fill(); ctx.restore();
}
function node(ctx, x, y, w, h, title, sub, col, on) {
  ctx.save(); ctx.fillStyle = on ? rgba(col, .16) : "#f1f5f9"; roundRect(ctx, x, y, w, h, 10); ctx.fill();
  ctx.strokeStyle = on ? col : C.gridStrong; ctx.lineWidth = on ? 2.2 : 1.2; ctx.stroke();
  if (on) { ctx.shadowColor = col; ctx.shadowBlur = 18; ctx.stroke(); ctx.shadowBlur = 0; }
  ctx.textAlign = "center"; ctx.fillStyle = on ? C.text : C.muted; ctx.font = `600 15px ${SANS}`;
  ctx.fillText(title, x + w / 2, y + h / 2 - (sub ? 4 : -5));
  if (sub) { ctx.font = `400 11px ${MONO}`; ctx.fillStyle = on ? col : C.muted; ctx.fillText(sub, x + w / 2, y + h / 2 + 15); }
  ctx.restore();
}
function ring(ctx, x, y, r, col, a) {
  if (a <= 0) return;
  ctx.save(); ctx.strokeStyle = rgba(col, a); ctx.lineWidth = 1.6; ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke(); ctx.restore();
}
function rings(ctx, x, y, rate, p, col, maxR, n) {
  for (let k = 0; k < n; k++) { const ph = (p * rate + k / n) % 1; ring(ctx, x, y, 8 + ph * maxR, col, (1 - ph) * .6); }
}
function bubble(ctx, x, y, r, col, a = .12, dash = null) {
  ctx.save(); ctx.fillStyle = rgba(col, a); ctx.strokeStyle = rgba(col, .8); ctx.lineWidth = 1.5;
  if (dash) ctx.setLineDash(dash); ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill(); ctx.stroke(); ctx.restore();
}
function bird(ctx, x, y, t) {
  const f = Math.sin(t * 60) * 7;
  ctx.save(); ctx.strokeStyle = "#334155"; ctx.lineWidth = 2.5; ctx.lineCap = "round";
  ctx.beginPath(); ctx.moveTo(x - 14, y - f); ctx.quadraticCurveTo(x - 6, y - 4, x, y); ctx.quadraticCurveTo(x + 6, y - 4, x + 14, y - f); ctx.stroke(); ctx.restore();
}
function battery(ctx, x, y, level, col) {
  ctx.save(); ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.strokeRect(x, y, 26, 12); ctx.fillStyle = col; ctx.fillRect(x + 26, y + 3, 3, 6);
  ctx.fillRect(x + 2, y + 2, 22 * level, 8); ctx.restore();
}

/* 1. request -> receipt -> flight */
function drawWorkflow(ctx, p) {
  ctx.save(); ctx.strokeStyle = C.gridStrong; ctx.setLineDash([5, 5]); roundRect(ctx, 200, 28, 584, 176, 14); ctx.stroke(); ctx.restore();
  text(ctx, "SKYMIND SERVER", 216, 50, C.muted, 11, "left", MONO);
  node(ctx, 24, 84, 140, 72, "Operator", "phone / web app", C.sky, p < .15);
  node(ctx, 216, 84, 168, 72, "Registry", "class · battery · limits", C.violet, p >= .13 && p < .3);
  node(ctx, 400, 84, 168, 72, "Planner", "4D trajectory", C.scout, p >= .28 && p < .5);
  node(ctx, 584, 84, 184, 72, "Validator", p >= .5 ? "0 violations ✓" : "swept separation check", C.ok, p >= .48 && p < .64);
  line(ctx, [[164, 120], [216, 120]], C.gridStrong, 1.5); line(ctx, [[384, 120], [400, 120]], C.gridStrong, 1.5); line(ctx, [[568, 120], [584, 120]], C.gridStrong, 1.5);
  packet(ctx, [164, 120], [216, 120], seg(p, .03, .13), C.sky);
  packet(ctx, [384, 120], [400, 120], seg(p, .26, .3), C.violet);
  packet(ctx, [568, 120], [584, 120], seg(p, .46, .5), C.scout);
  if (p < .15) pill(ctx, "drone ID · start · destination", 24, 186, C.sky, seg(p, 0, .03));
  if (p >= .13 && p < .3) pill(ctx, "registration: mass, rotors, battery, max speed", 216, 186, C.violet);
  if (p >= .3 && p < .5) pill(ctx, "plan against every approved flight", 400, 186, C.scout);
  // airspace map
  text(ctx, "AIRSPACE", 24, 246, C.muted, 11, "left", MONO);
  const A = [100, 430], B = [710, 330], O1 = [420, 240], O2 = [420, 494];
  line(ctx, [O1, O2], C.heavy, 2, .55, [6, 5]); text(ctx, "approved flight", 432, 262, C.heavy, 11, "left", MONO);
  padMark(ctx, ...A, C.scout); target(ctx, ...B, C.scout);
  text(ctx, "vertiport", 70, 462, C.muted, 11, "left", MONO); text(ctx, "destination", 680, 360, C.muted, 11, "left", MONO);
  if (p >= .3) {
    const k = seg(p, .3, .46);
    line(ctx, [A, along([A, B], k)], C.scout, 2.5, p >= .64 ? .35 : .9, [7, 5]);
  }
  if (p >= .38 && p < .64) pill(ctx, "ground wait 2 s → cross after it passes", 240, 404, C.gold, seg(p, .38, .42));
  if (p >= .5 && p < .64) pill(ctx, "battery reserve OK", 600, 186, C.ok);
  // receipt
  packet(ctx, [676, 156], [A[0], A[1] - 12], seg(p, .62, .74), C.gold);
  if (p >= .62 && p < .8) pill(ctx, "signed receipt: 4D path · departure · thresholds", 300, 226, C.gold, seg(p, .62, .65));
  // flight
  const o = p < .66 ? O1 : along([O1, O2], seg(p, .66, .9));
  drone(ctx, o[0], o[1], C.heavy, "UAV-7", 0);
  const d = p < .8 ? A : along([A, B], seg(p, .8, .99));
  drone(ctx, d[0], d[1], C.scout, "UAV-1", p >= .8 ? 22 : 0);
  if (p >= .8) pill(ctx, "flies the receipt · ORCA on board for surprises", 110, 300, C.scout, seg(p, .8, .84));
  if (p >= .99) { ctx.save(); ctx.fillStyle = C.ok; ctx.font = `700 18px ${SANS}`; ctx.fillText("✓", B[0] + 14, B[1] - 12); ctx.restore(); }
}

/* 2. delay-compensated ORCA */
function drawTactical(ctx, p) {
  const A0 = [90, 260], A1 = [270, 260], AG = [720, 260], B0 = [420, 30], B1 = [420, 150], BG = [420, 480];
  line(ctx, [A0, AG], C.scout, 1.5, .25, [5, 5]); line(ctx, [B0, BG], C.heavy, 1.5, .25, [5, 5]);
  const pre = seg(p, 0, .68);
  const aPath = bez(A1, [420, 70], AG);
  const a = p < .68 ? [lerp(A0[0], A1[0], pre), 260] : along(aPath, seg(p, .68, 1));
  const b = p < .68 ? [420, lerp(B0[1], B1[1], pre)] : [420, lerp(B1[1], BG[1], seg(p, .68, 1))];
  if (p < .68) { burst(ctx, 420, 260, .55); text(ctx, "predicted conflict", 440, 290, C.bad, 11, "left", MONO); }
  if (p >= .68) line(ctx, aPath.slice(0, Math.max(2, Math.round(seg(p, .68, 1) * aPath.length))), C.scout, 2.5, .8);
  // 1 broadcast
  if (p < .24) {
    rings(ctx, b[0], b[1], 14, p, C.heavy, 240, 3);
    pill(ctx, "UAV-2 broadcasts its state (ESP-NOW)", 470, b[1] + 4, C.heavy, seg(p, 0, .03));
    pill(ctx, "packet arrives 120 ms old", 60, 220, C.muted, seg(p, .1, .14));
  }
  // 2 extrapolate
  const ghost = [b[0], b[1] - 40];
  if (p >= .2 && p < .68) {
    ctx.save(); ctx.globalAlpha = .35; drone(ctx, ghost[0], ghost[1], C.heavy, ""); ctx.restore();
    line(ctx, [ghost, b], C.gold, 2, .9, [3, 3]);
    pill(ctx, "p̂ = p + v·Δt", 450, b[1] - 26, C.gold, seg(p, .2, .24));
  }
  // 3 inflate
  const R = 30 + 30 * seg(p, .38, .5);
  if (p >= .38) bubble(ctx, b[0], b[1], R, C.bad, .1);
  else bubble(ctx, b[0], b[1], 30, C.heavy, .05, [4, 4]);
  if (p >= .38 && p < .68) pill(ctx, "R + v_max·Δt  (older data → bigger bubble)", 456, b[1] + R + 20, C.bad, seg(p, .38, .42));
  // 4 alpha
  if (p >= .52) {
    battery(ctx, b[0] - 62, b[1] - 6, .15, C.bad);
    if (p < .86) pill(ctx, "UAV-2 low battery: α = 0, it will not yield", 460, 70, C.bad, seg(p, .52, .56));
    if (p < .86) pill(ctx, "UAV-1 healthy: takes 100 % of the avoidance", 40, 312, C.scout, seg(p, .56, .6));
  }
  // 5 LP
  if (p >= .68) pill(ctx, "closest safe velocity to the plan (small LP)", 200, 470, C.ok, seg(p, .68, .72));
  drone(ctx, b[0], b[1], C.heavy, "UAV-2");
  drone(ctx, a[0], a[1], C.scout, "UAV-1", 24);
}

/* 3. adaptive telemetry */
function drawComm(ctx, p) {
  ctx.save(); ctx.fillStyle = rgba(C.gold, .06); roundRect(ctx, 420, 50, 340, 260, 16); ctx.fill();
  ctx.strokeStyle = rgba(C.gold, .6); ctx.setLineDash([6, 5]); ctx.stroke(); ctx.restore();
  text(ctx, "DENSE ZONE (tagged by server)", 436, 74, C.gold, 11, "left", MONO);
  const t = p * 6.28;
  const dense = [[500, 140 + Math.sin(t * 2) * 6, C.courier, "UAV-3"], [660, 170 + Math.cos(t * 2) * 6, C.violet, "UAV-4"], [580, 260 + Math.sin(t * 2 + 1) * 6, C.pink, "UAV-5"]];
  const quiet = [[150, 120 + Math.sin(t) * 5, C.sky, "UAV-6"]];
  const mover = along([[110, 300], [300, 260], [520, 210]], seg(p, .05, .55));
  const moverActive = p >= .5;
  const G = [96, 440];
  // links to ground logger
  const all = dense.concat(quiet).concat([[mover[0], mover[1], C.scout, "UAV-1"]]);
  all.forEach(d => line(ctx, [[d[0], d[1]], G], C.net, 1, .35, [2, 6]));
  dense.forEach(d => { rings(ctx, d[0], d[1], 22, p, d[2], 60, 3); drone(ctx, d[0], d[1], d[2], d[3]); });
  quiet.forEach(d => { rings(ctx, d[0], d[1], 3, p, d[2], 90, 1); drone(ctx, d[0], d[1], d[2], d[3]); });
  if (moverActive) rings(ctx, mover[0], mover[1], 22, p, C.scout, 60, 3); else rings(ctx, mover[0], mover[1], 3, p, C.scout, 90, 1);
  drone(ctx, mover[0], mover[1], C.scout, "UAV-1");
  pill(ctx, "quiet: ~1 Hz beacon, radio always listening", 40, 60, C.sky, seg(p, 0, .04));
  if (p >= .3) pill(ctx, "near others: 20–50 Hz", 560, 340, C.courier, seg(p, .3, .34));
  if (p >= .5 && p < .75) pill(ctx, "UAV-1 enters → switches to high rate", 300, 180, C.scout, seg(p, .5, .54));
  // ground logger
  ctx.save(); ctx.fillStyle = "#f1f5f9"; roundRect(ctx, G[0] - 70, G[1] - 26, 140, 52, 10); ctx.fill(); ctx.strokeStyle = C.net; ctx.stroke(); ctx.restore();
  text(ctx, "ground node", G[0], G[1] - 4, C.text, 13, "center", SANS, 600);
  text(ctx, `${Math.floor(p * 1840)} frames logged`, G[0], G[1] + 14, C.muted, 11, "center", MONO);
  // packet layout
  if (p >= .6) {
    const a = seg(p, .6, .7), fields = [["ID", 1], ["seq", 1], ["time", 1.4], ["position", 2.6], ["velocity", 2.2], ["α", .7], ["flags", 1]];
    const x0 = 230, w = 540, tot = fields.reduce((s, f) => s + f[1], 0); let x = x0;
    ctx.save(); ctx.globalAlpha = a;
    text(ctx, "ONE FRAME ≤ 32 BYTES", x0, 410, C.muted, 11, "left", MONO);
    fields.forEach((f, i) => { const fw = f[1] / tot * w; ctx.fillStyle = rgba(PAL[i % PAL.length], .18); ctx.strokeStyle = PAL[i % PAL.length]; roundRect(ctx, x + 2, 422, fw - 4, 38, 6); ctx.fill(); ctx.stroke();
      ctx.fillStyle = C.text; ctx.font = `500 12px ${MONO}`; ctx.textAlign = "center"; ctx.fillText(f[0], x + fw / 2, 446); x += fw; });
    ctx.restore();
  }
}

/* 4. non-cooperative intruders */
function drawDAA(ctx, p) {
  const G = [70, 455];
  const bp = along([[690, 50], [330, 320]], p);
  // ground sensor cone
  const cone = seg(p, .22, .3);
  if (cone > 0) { ctx.save(); ctx.globalAlpha = cone * (p < .55 ? .9 : .4); ctx.fillStyle = rgba(C.violet, .1); ctx.strokeStyle = rgba(C.violet, .5);
    ctx.beginPath(); ctx.moveTo(G[0], G[1]); ctx.lineTo(bp[0] - 50, bp[1] - 20); ctx.lineTo(bp[0] + 40, bp[1] + 40); ctx.closePath(); ctx.fill(); ctx.stroke(); ctx.restore(); }
  ctx.save(); ctx.fillStyle = "#f1f5f9"; roundRect(ctx, G[0] - 50, G[1] - 22, 100, 44, 9); ctx.fill(); ctx.strokeStyle = C.violet; ctx.stroke(); ctx.restore();
  text(ctx, "ground sensor", G[0], G[1] + 4, C.text, 12, "center", SANS, 600);
  // UAV-1 path with avoidance
  const ax = lerp(70, 730, p), bump = Math.sin(Math.PI * seg(p, .42, .82)) * (p >= .42 ? 1 : 0);
  const a = [ax, 190 - 80 * bump];
  // UAV-3 heading to obstacle
  const OB = [600, 360];
  const cx = lerp(70, 540, seg(p, 0, .8)), c = [cx, 360];
  ctx.save(); ctx.fillStyle = "#e2e8f0"; ctx.strokeStyle = "#64748b"; roundRect(ctx, OB[0] - 10, OB[1] - 50, 20, 120, 4); ctx.fill(); ctx.stroke(); ctx.restore();
  text(ctx, "unmapped pole", OB[0] + 18, OB[1] - 40, C.muted, 11, "left", MONO);
  // bird
  if (p >= .26) {
    rings(ctx, G[0], G[1], 14, p, C.violet, 110, 2);
    bubble(ctx, bp[0], bp[1], 30 + 22 * seg(p, .3, .4), C.bad, .1);
  }
  bird(ctx, bp[0], bp[1], p);
  if (p < .3) pill(ctx, "intruder: sends no telemetry", bp[0] - 80, bp[1] - 30, C.muted, seg(p, 0, .04));
  if (p >= .28 && p < .55) pill(ctx, "injected as virtual drone 0xFF · α = 0", 150, 430, C.violet, seg(p, .28, .32));
  if (p >= .45 && p < .8) pill(ctx, "UAV-1 takes all of the avoidance", a[0] - 60, a[1] - 34, C.scout, seg(p, .45, .5));
  // ToF beam
  if (p >= .7) {
    const hit = p >= .8;
    line(ctx, [[c[0] + 12, c[1]], [OB[0] - 10, c[1]]], hit ? C.bad : C.lime, 2.5, .9, [3, 3]);
    if (hit) { burst(ctx, OB[0] - 14, c[1], seg(p, .8, .83), 11); rings(ctx, c[0], c[1], 16, p, C.bad, 160, 3); }
    pill(ctx, hit ? "ToF trip: stop + warn neighbours" : "short-range ToF", c[0] - 120, c[1] + 46, hit ? C.bad : C.lime, seg(p, .7, .74));
  }
  drone(ctx, a[0], a[1], C.scout, "UAV-1", 22);
  drone(ctx, c[0], c[1], C.courier, "UAV-3", 22);
}

const EXTRA = [
  { id: "workflow", name: "From request to receipt to flight", family: "traffic management layer", role: "process", dur: 7500,
    idea: "The operator chooses only where to go. SkyMind fills in the rest, plans around approved flights and returns a signed receipt.",
    steps: [[0, .14, "Operator sends drone ID, start and destination"], [.14, .3, "Registry supplies the drone's class and limits"], [.3, .5, "Planner builds a 4D path around approved flights"], [.5, .64, "Validator: zero violations, battery reserve OK"], [.64, .8, "Signed receipt goes to the drone"], [.8, 1.01, "Drone flies the receipt"]],
    draw: drawWorkflow },
  { id: "tactical", name: "Tactical layer: delay-compensated ORCA", family: "swarm coordination layer", role: "on every drone", dur: 7500,
    idea: "Strategic plans remove planned conflicts. When a drone drifts, ORCA on board avoids neighbours, even when their radio data is late.",
    steps: [[0, .2, "Neighbours broadcast position and velocity"], [.2, .38, "Extrapolate the late packet to now"], [.38, .52, "Inflate the safety bubble with data age"], [.52, .68, "Share effort by α: a degraded drone does not yield"], [.68, 1.01, "Pick the closest safe velocity and fly"]],
    pro: "Linear in the number of neighbours; small enough for the ESP32-S3.", con: "Targets (≥ 20 Hz loop, < 50 ms response) still to be measured.",
    cite: "van den Berg et al. 2011 (ORCA) · Bareiss & van den Berg 2015 (GRCA)", draw: drawTactical },
  { id: "comm", name: "Communication: adaptive ESP-NOW telemetry", family: "communication layer", role: "drone ↔ drone ↔ ground", dur: 7500,
    idea: "Drones talk directly over ESP-NOW. They whisper when alone and speak fast near others, saving battery and radio channel.",
    steps: [[0, .3, "Alone: ~1 Hz presence beacon, receiver always on"], [.3, .5, "Near others or in a dense zone: 20–50 Hz"], [.5, .6, "Entering a dense zone switches the rate"], [.6, 1.01, "Compact frames; a ground node logs everything"]],
    pro: "Connectionless, no access point, millisecond-scale frames.", con: "Shared 2.4 GHz channel: loss grows with drones and rate.",
    cite: "Espressif ESP-NOW · ASTM F3411-22a Remote ID", draw: drawComm },
  { id: "daa", name: "Non-cooperative traffic: birds and obstacles", family: "swarm coordination layer", role: "safety net", dur: 7500,
    idea: "Not everything in the sky broadcasts. A ground sensor turns intruders into virtual drones that never yield; a short-range ToF sensor is the last line.",
    steps: [[0, .26, "Intruder sends no telemetry"], [.26, .42, "Ground sensor injects it as a virtual drone, α = 0"], [.42, .7, "Drones take all of the avoidance"], [.7, 1.01, "Onboard ToF trips: stop and warn neighbours"]],
    pro: "Uses the same ORCA layer; no heavy sensors on 35 g drones.", con: "Prototype only, not certified detect-and-avoid.",
    cite: "Report §3.1.4 (proposed for CDP II)", draw: drawDAA },
];
ALGOS.push(...EXTRA);
const BY = Object.fromEntries(ALGOS.map(a => [a.id, a]));
const stage = document.getElementById("stage");
const slides = [...document.querySelectorAll(".slide")];
let cur = 0, scale = 1;
slides.forEach(s => [...s.querySelectorAll(".f")].forEach((f, i) => f.style.setProperty("--i", i)));

const anims = slides.filter(s => s.classList.contains("anim")).map(s => {
  const a = BY[s.dataset.algo], q = c => s.querySelector(c);
  q(".a-name").textContent = a.name; q(".a-family").textContent = a.family; q(".a-role").textContent = a.role;
  q(".a-idea").textContent = a.idea;
  if (a.pro) { q(".a-pro").textContent = a.pro; q(".a-con").textContent = a.con; } else q(".pc").classList.add("none");
  q(".a-cite").textContent = a.cite ? "Source: " + a.cite : "";
  q(".a-steps").innerHTML = a.steps.map(st => `<li>${st[2]}</li>`).join("");
  const cv = q("canvas"), box = q(".cvbox");
  const st = { el: s, a, cv, ctx: cv.getContext("2d"), box, lis: [...q(".a-steps").children], p: 0, hold: 0, playing: true, last: -2 };
  box.addEventListener("click", e => { e.stopPropagation(); st.stopAt = null; toggle(st); });
  st.lis.forEach((li, i) => li.addEventListener("click", e => {
    e.stopPropagation();
    const [s0, s1] = a.steps[i], cyc = a.cycles || 1;
    st.p = s0 / cyc + 1e-4; st.hold = 0;
    st.stopAt = s1 >= 1 ? 1 : s1 / cyc - 5e-4;
    setPlay(st, true);
  }));
  s.querySelector(".apanel").addEventListener("click", e => e.stopPropagation());
  return st;
});
function setPlay(st, v) { st.playing = v; st.box.classList.toggle("paused", !v); st.box.querySelector(".cvhint").textContent = v ? "click animation to pause · click a step (or press 1–9) to play just that step" : "paused · click to continue"; }
function toggle(st) { if (!st.playing && st.p >= 1) { st.p = 0; st.hold = 0; } setPlay(st, !st.playing); }

function fit() {
  scale = Math.min(innerWidth / 1600, innerHeight / 900);
  stage.style.transform = `scale(${scale})`;
  const dpr = window.devicePixelRatio || 1;
  anims.forEach(st => {
    const w = Math.round(944 * scale * dpr), h = Math.round(590 * scale * dpr);
    st.cv.width = w; st.cv.height = h;
    const s = Math.min(w / W, h / H);
    st.ctx.setTransform(s, 0, 0, s, (w - W * s) / 2, (h - H * s) / 2);
  });
}
function countUp(el) {
  const c = +el.dataset.c, d = +el.dataset.d || 0; let t0 = null;
  el.textContent = (0).toFixed(d);
  requestAnimationFrame(function u(t) { if (t0 === null) t0 = t; const k = Math.max(0, Math.min(1, (t - t0) / 1400)), e = 1 - Math.pow(1 - k, 3); el.textContent = (c * e).toFixed(d); if (k < 1) requestAnimationFrame(u); });
}
// preliminary-results bars (40 drones, violations)
const BARS = [["SIPP", 0, "#16a34a", 100], ["FCFS", 0, "#ca8a04", 45], ["D4ORM-D", 0.6, "#7c3aed", 99], ["D4ORM", 62.2, "#7c3aed", 99], ["MPPI", 65.8, "#2563eb", 100], ["CEM", 159, "#2563eb", 100]];
const barsEl = document.getElementById("bars");
if (barsEl) barsEl.innerHTML = BARS.map(b => `<div class="bar" style="--c:${b[2]}"><span class="bn">${b[0]}</span><span class="bt"><i data-w="${Math.max(1.2, b[1] / 159 * 100)}"></i></span><span class="bv">${b[1]}<small>${b[3]} % goals</small></span></div>`).join("");

function show(i) {
  cur = Math.max(0, Math.min(slides.length - 1, i));
  slides.forEach((s, j) => { s.classList.toggle("on", j === cur); s.classList.toggle("past", j < cur); });
  const s = slides[cur];
  document.getElementById("bar").style.width = ((cur + 1) / slides.length * 100) + "%";
  document.getElementById("num").textContent = `${cur + 1} / ${slides.length} · ${s.dataset.sec}`;
  const st = anims.find(a => a.el === s);
  if (st) { st.p = 0; st.hold = 0; st.last = -2; st.stopAt = null; setPlay(st, true); }
  s.querySelectorAll(".n[data-c]").forEach(el => setTimeout(() => countUp(el), 400));
  document.querySelectorAll(".bar i").forEach(el => el.style.width = "0");
  s.querySelectorAll(".bar i").forEach(el => setTimeout(() => el.style.width = el.dataset.w + "%", 450));
  const xv = document.getElementById("xv");
  if (xv) { xv.classList.remove("go"); if (s.contains(xv)) setTimeout(() => xv.classList.add("go"), 700); }
  try { history.replaceState(null, "", "#" + (cur + 1)); } catch (e) {}
}
function renderAnim(st) {
  const ctx = st.ctx;
  ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = C.bg; ctx.fillRect(0, 0, st.cv.width, st.cv.height); ctx.restore();
  backdrop(ctx); st.a.draw(ctx, st.p);
  const q = st.a.cycles ? (st.p >= 1 ? 1 : (st.p * st.a.cycles) % 1) : st.p;
  let idx = -1; st.a.steps.forEach((s, i) => { if (q >= s[0] && q < s[1]) idx = i; });
  if (idx !== st.last) { st.lis.forEach((li, i) => li.classList.toggle("on", i === idx)); st.last = idx; }
}
/* swarm background (title + end) */
const swarms = [...document.querySelectorAll(".swarm")].map(c => {
  const x = c.getContext("2d"), cols = [C.scout, C.courier, C.heavy, C.violet, C.gold, C.sky, C.pink, C.lime, C.scout, C.courier];
  const D = cols.map(col => ({ x: 700 + Math.random() * 900, y: Math.random() * 900, vx: 0, vy: 0, gx: 700 + Math.random() * 900, gy: Math.random() * 900, col }));
  return { c, x, D, slide: c.closest(".slide") };
});
function stepSwarm(S) {
  const x = S.x; x.fillStyle = "rgba(244,246,250,.22)"; x.fillRect(0, 0, 1600, 900);
  S.D.forEach(a => {
    let dx = a.gx - a.x, dy = a.gy - a.y, d = Math.hypot(dx, dy) || 1;
    if (d < 40) { a.gx = 650 + Math.random() * 920; a.gy = 40 + Math.random() * 820; }
    let vx = dx / d * 2.4, vy = dy / d * 2.4;
    S.D.forEach(b => { if (a === b) return; const ex = a.x - b.x, ey = a.y - b.y, r = Math.hypot(ex, ey) || 1; if (r < 140) { vx += ex / r * (140 - r) * .045; vy += ey / r * (140 - r) * .045; } });
    a.vx += (vx - a.vx) * .07; a.vy += (vy - a.vy) * .07; a.x += a.vx; a.y += a.vy;
    x.strokeStyle = rgba(a.col, .12); x.lineWidth = 1; x.beginPath(); x.arc(a.x, a.y, 70, 0, 7); x.stroke();
    x.fillStyle = a.col; x.beginPath(); x.arc(a.x, a.y, 4.5, 0, 7); x.fill();
  });
}
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
let lastTs = null;
function frame(ts) {
  if (lastTs === null) lastTs = ts;
  const dt = Math.min(64, ts - lastTs); lastTs = ts;
  const s = slides[cur], st = anims.find(a => a.el === s);
  if (st) {
    const dur = st.a.dur || DUR;
    if (reduced && st.playing) st.p = 1;
    else if (st.playing && st.stopAt != null) { st.p = Math.min(st.stopAt, st.p + dt / dur); if (st.p >= st.stopAt) { st.stopAt = null; setPlay(st, false); } }
    else if (st.playing) { if (st.p < 1) st.p = Math.min(1, st.p + dt / dur); else { st.hold += dt; if (st.hold > HOLD * (st.a.dur ? 2 : 1)) { st.hold = 0; st.p = 0; } } }
    renderAnim(st);
  }
  if (!reduced) swarms.forEach(S => { if (S.slide === s) stepSwarm(S); });
  requestAnimationFrame(frame);
}
document.addEventListener("keydown", e => {
  const k = e.key;
  if (["ArrowRight", "PageDown", " ", "Enter"].includes(k)) { show(cur + 1); e.preventDefault(); }
  else if (["ArrowLeft", "PageUp", "Backspace"].includes(k)) { show(cur - 1); e.preventDefault(); }
  else if (k === "Home") show(0);
  else if (k === "End") show(slides.length - 1);
  else if (k === "f" || k === "F") fs();
  else if (k === "p" || k === "P") { const st = anims.find(a => a.el === slides[cur]); if (st) { st.stopAt = null; toggle(st); } }
  else if (/^[1-9]$/.test(k)) { const st = anims.find(a => a.el === slides[cur]); if (st && st.lis[+k - 1]) st.lis[+k - 1].click(); }
});
document.getElementById("viewport").addEventListener("click", e => {
  if (e.target.closest("button")) return;
  show(e.clientX < innerWidth * 0.25 ? cur - 1 : cur + 1);
});
function fs() { try { document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen(); } catch (e) {} }
document.getElementById("fsb").addEventListener("click", fs);
document.getElementById("prevb").addEventListener("click", () => show(cur - 1));
document.getElementById("nextb").addEventListener("click", () => show(cur + 1));
const xb = document.getElementById("xb");
if (xb) xb.addEventListener("click", e => { e.stopPropagation(); document.getElementById("xv").classList.toggle("go"); });
document.querySelectorAll(".pi").forEach(pi => {
  const hs = document.querySelector(`.hs[data-k="${pi.dataset.k}"]`);
  const on = v => { pi.classList.toggle("hot", v); if (hs) hs.classList.toggle("hot", v); };
  pi.addEventListener("mouseenter", () => on(true)); pi.addEventListener("mouseleave", () => on(false));
  pi.addEventListener("click", e => { e.stopPropagation(); const v = !pi.classList.contains("hot"); document.querySelectorAll(".pi.hot,.hs.hot").forEach(x => x.classList.remove("hot")); on(v); });
});
document.querySelectorAll(".hs").forEach(hs => hs.addEventListener("click", e => { e.stopPropagation(); document.querySelector(`.pi[data-k="${hs.dataset.k}"]`).click(); }));
addEventListener("resize", fit);
fit();
const h0 = parseInt(location.hash.slice(1), 10);
show(isNaN(h0) ? 0 : h0 - 1);
requestAnimationFrame(frame);
})();
