// Small fetch wrapper: JSON in/out, readable errors, redirect to login on 401.
async function api(path, opts = {}) {
  const o = { credentials: "same-origin", headers: {}, ...opts };
  if (o.body && typeof o.body !== "string") { o.body = JSON.stringify(o.body); o.headers["Content-Type"] = "application/json"; }
  const r = await fetch(path, o);
  if (r.status === 401 && !path.endsWith("/login")) { location.href = "/"; throw new Error("not signed in"); }
  const t = await r.text(); let d = null; try { d = t ? JSON.parse(t) : null; } catch { d = t; }
  if (!r.ok) {
    let m = d && d.detail; if (Array.isArray(m)) m = m.map(e => `${(e.loc || []).slice(-1)[0]}: ${e.msg}`).join("; ");
    throw new Error(m || `${r.status} ${r.statusText}`);
  }
  return d;
}
function esc(s) { return String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function fmtTime(t) { return t ? new Date(t * 1000).toLocaleString() : "-"; }
async function header(title) {
  const me = await api("/api/me");
  document.querySelector("header").innerHTML =
    `<b>SkyMind UTM</b><span>${esc(title)}</span><span class="sp"></span><span class="role">${esc(me.display_name)} (${me.role})</span>
     <button id="logout">Sign out</button>`;
  document.getElementById("logout").onclick = async () => { await api("/api/logout", { method: "POST" }); location.href = "/"; };
  return me;
}
// SkyMind time (the server's clock: the simulation clock when the PX4 simulation runs). Learned from /api/live.
let SERVER_OFF = 0;
function serverNow() { return Date.now() / 1000 + SERVER_OFF; }
