// Real Ras Al Khaimah map (OpenStreetMap street tiles or Esri satellite) with SkyMind airspace layers.
const CAT = { hospital: "#dc2626", police: "#1d4ed8", civil_defence: "#ea580c", mall: "#7c3aed", supermarket: "#16a34a",
  pharmacy: "#0d9488", bank: "#ca8a04", education: "#92400e", community: "#64748b", market: "#16a34a" };
const CAT_NAME = { hospital: "Hospital / clinic", police: "Police", civil_defence: "Civil defence", mall: "Mall",
  supermarket: "Supermarket", pharmacy: "Pharmacy", bank: "Bank", education: "School / university", community: "Community", market: "Market" };
const IMPORTANT = ["mall", "hospital", "education"];
function shortName(n) { return n.replace(" (Higher Colleges of Technology)", "").replace("American University of Ras Al Khaimah", "AURAK")
  .replace("University of RAK Medecine and Science", "RAK Medical University").replace("Hospital Ibrahim bin Hamad Obaidullah", "Ibrahim bin Hamad Obaidullah Hospital"); }
const FOCUS = ["Al Manar Mall", "American University of Ras Al Khaimah", "HCT Ras Al Khaimah (Higher Colleges of Technology)",
  "Hospital Ibrahim bin Hamad Obaidullah", "Lulu Center", "Saad Bin Jubair School", "Ras Al Khaimah American Academy"];
const ROUTE_COLORS = ["#0891b2", "#db2777", "#65a30d", "#9333ea", "#ea580c", "#0f766e", "#b91c1c", "#4f46e5"];

class SkyMap {
  constructor(el) {
    const m = this.m = L.map(el, { zoomControl: true });
    const street = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png",
      { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" });
    const sat = L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { maxZoom: 19, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics" });
    street.addTo(m);
    this.L = { zones: L.layerGroup().addTo(m), places: L.layerGroup().addTo(m), buildings: L.layerGroup(),
      routes: L.layerGroup().addTo(m), drones: L.layerGroup().addTo(m), picks: L.layerGroup().addTo(m) };
    L.control.layers({ "Street map": street, "Satellite": sat },
      { "No-fly zones": this.L.zones, "Places (landing pads)": this.L.places, "Buildings known to the planner": this.L.buildings,
        "Flight routes": this.L.routes, "Drones": this.L.drones }).addTo(m);
    L.control.scale({ imperial: false }).addTo(m);
    this.onPlace = null; this.onClick = null;
    m.on("click", e => this.onClick && this.onClick(e.latlng));
  }
  async load() {
    const g = this.geo = await api("/api/airspace");
    const [lon0, lat0, lon1, lat1] = g.bbox;
    this.bounds = L.latLngBounds([lat0, lon0], [lat1, lon1]);
    if (!this.fitted) { this.m.fitBounds(this.bounds); this.fitted = true; this.focusLater = true; }
    L.rectangle(this.bounds, { color: "#0f172a", weight: 1.5, dashArray: "8 6", fill: false, interactive: false }).addTo(this.m);
    this.places = g.features.filter(f => f.properties.kind === "pad").map(f => ({ name: f.properties.name, category: f.properties.category,
      lat: f.geometry.coordinates[1], lon: f.geometry.coordinates[0] }));
    this.L.buildings.clearLayers();
    for (const f of g.features) if (f.properties.kind === "building")
      L.polygon(f.geometry.coordinates[0].map(([x, y]) => [y, x]), { color: "#475569", weight: 1, fillOpacity: .25, interactive: false }).addTo(this.L.buildings);
    this.L.places.clearLayers();
    for (const p of this.places) {
      const mk = L.circleMarker([p.lat, p.lon], { radius: 7, color: "#fff", weight: 2, fillColor: CAT[p.category] || "#0891b2", fillOpacity: 1 });
      if (IMPORTANT.includes(p.category))     // malls, hospitals, universities: name always shown; the rest on hover
        mk.bindTooltip(esc(shortName(p.name)), { permanent: true, direction: "right", offset: [6, 0], className: "plabel" });
      else mk.bindTooltip(`<b>${esc(p.name)}</b><br>${CAT_NAME[p.category] || p.category}`);
      mk.addTo(this.L.places);
      mk.on("click", e => { L.DomEvent.stopPropagation(e); this.onPlace ? this.onPlace(p) : null; });
    }
    this.drawZones(g.features.filter(f => f.properties.kind === "zone"));
    if (this.focusLater) {              // open on the demo district: Al Manar Mall - HCT - AURAK and the drones' home places
      this.focusLater = false;
      const f = this.places.filter(p => FOCUS.includes(p.name));
      if (f.length >= 2) this.m.fitBounds(L.latLngBounds(f.map(p => [p.lat, p.lon])).pad(0.12));
    }
    return g;
  }
  async reloadZones() { const g = await api("/api/airspace"); this.drawZones(g.features.filter(f => f.properties.kind === "zone")); return g; }
  drawZones(zs) {
    this.L.zones.clearLayers();
    for (const f of zs) {
      const p = f.properties, col = p.zone_kind === "airport" ? "#dc2626" : p.zone_kind === "temporary" ? "#d97706" : "#7c3aed";
      const st = { color: col, weight: 2, dashArray: "6 4", fillColor: col, fillOpacity: .15 };
      const until = p.active_to ? `<br>until ${fmtTime(p.active_to)}` : "";
      const tip = `<b>${esc(p.name)}</b><br>${esc(p.reason || "")}<br>${p.floor_m}–${p.ceiling_m >= 10000 ? "all heights" : p.ceiling_m + " m"}${until}`;
      const lay = f.geometry.type === "Point" ? L.circle([f.geometry.coordinates[1], f.geometry.coordinates[0]], { radius: p.radius_m, ...st })
        : L.polygon(f.geometry.coordinates[0].map(([x, y]) => [y, x]), st);
      lay.bindTooltip(tip).addTo(this.L.zones);
    }
  }
  route(f, color, layer) {
    const tr = f.receipt && f.receipt.trajectory_t_lat_lon_alt; if (!tr) return null;
    const pts = tr.map(r => [r[1], r[2]]);
    const g = L.layerGroup().addTo(layer || this.L.routes);
    L.polyline(pts, { color: "#fff", weight: 7, opacity: .8 }).addTo(g);
    L.polyline(pts, { color, weight: 4 }).bindTooltip(`<b>${f.id}</b> ${esc(f.serial || "")}<br>${f.alt_m} m, departs ${fmtTime(f.depart_at)}`).addTo(g);
    (f.stops || []).forEach((s, i) => L.marker([s.lat, s.lon], { icon: L.divIcon({ className: "", html:
      `<div class="stopdot" style="background:${color}">${i === 0 ? "D" : i}</div>`, iconSize: [20, 20], iconAnchor: [10, 10] }) })
      .bindTooltip(`${i === 0 ? "Drone start" : "Stop " + i}: ${esc(s.name)}`).addTo(g));
    return g;
  }
  pick(latlng, label, color = "#0f172a") {
    return L.marker(latlng, { icon: L.divIcon({ className: "", html: `<div class="pick" style="background:${color}">${esc(label)}</div>`,
      iconSize: null, iconAnchor: [0, 24] }) }).addTo(this.L.picks);
  }
  drawDrones(ds, live) {            // parked drones; any drone with a live track is drawn by LiveLayer instead
    this.L.drones.clearLayers();
    for (const d of ds) if (d.lat != null && !(live && live.has(d.serial))) L.marker([d.lat, d.lon], { icon: L.divIcon({ className: "", html:
      `<div class="drone ${d.status}">✈</div>`, iconSize: [22, 22], iconAnchor: [11, 11] }) })
      .bindTooltip(`<b>${esc(d.serial)}</b> (${d.status})<br>${esc(d.home_hub || "")}`).addTo(this.L.drones);
  }
}
function placeDatalist(id, places) {
  const dl = document.getElementById(id);
  dl.innerHTML = places.slice().sort((a, b) => a.name.localeCompare(b.name)).map(p => `<option value="${esc(p.name)}">${CAT_NAME[p.category] || ""}</option>`).join("");
}
function pill(state) {
  const c = { accepted: "ok", scheduled: "ok", delivered: "ok", ended: "ok", activated: "ok", in_flight: "ok", rejected: "bad", failed: "bad",
    cancelled: "", nonconforming: "warn", contingent: "bad", placed: "warn", medical: "med", emergency: "bad" }[state] ?? "";
  return `<span class="pill ${c}">${esc(state)}</span>`;
}

// ---------------------------------------------------------------- live picture (Day 3+): tracks, routes, alerts
const SRC = { px4: { c: "#0369a1", t: "PX4 drone (simulated in Gazebo)" }, virtual: { c: "#64748b", t: "virtual drone" },
  detected: { c: "#dc2626", t: "UNREGISTERED drone (detected)" } };
const PHASE = { preflight: "pre-flight", takeoff: "taking off", climb: "climbing", cruise: "cruising", stop: "at a stop",
  descend: "descending", landing: "landing", hold: "HOLDING", avoid: "AVOIDING", brake: "BRAKING", landed: "landed", idle: "on the ground" };
class LiveLayer {
  constructor(map, opts = {}) {
    this.M = map; this.opts = opts; this.colors = {}; this.n = 0;
    this.g = { routes: L.layerGroup().addTo(map.m), trails: L.layerGroup().addTo(map.m), prox: L.layerGroup().addTo(map.m),
               tracks: L.layerGroup().addTo(map.m) };
    this.data = null; this.onData = null; this.follow = null; this.keys = new Set();
  }
  color(fid) { if (!this.colors[fid]) this.colors[fid] = ROUTE_COLORS[this.n++ % ROUTE_COLORS.length]; return this.colors[fid]; }
  async poll() {
    try { this.data = await api("/api/live"); } catch (e) { return; }
    SERVER_OFF = this.data.t - Date.now() / 1000;
    this.draw(this.data); if (this.onData) this.onData(this.data);
  }
  start(ms = 1000) { this.poll(); this.timer = setInterval(() => this.poll(), ms); }
  draw(d) {
    const g = this.g; g.routes.clearLayers(); g.trails.clearLayers(); g.prox.clearLayers(); g.tracks.clearLayers();
    for (const f of d.flights) {
      if (!f.route.length) continue;
      const col = f.state === "nonconforming" || f.state === "contingent" ? "#dc2626" : this.color(f.id);
      L.polyline(f.route, { color: "#fff", weight: 7, opacity: .75, interactive: false }).addTo(g.routes);
      L.polyline(f.route, { color: col, weight: 4, opacity: f.state === "accepted" ? .55 : .95, dashArray: f.state === "accepted" ? "8 6" : null })
        .bindTooltip(`<b>${f.id}</b> ${esc(f.serial)} · ${f.alt_m} m${f.amendment ? ` · amendment ${f.amendment}` : ""}<br>${(f.stops || []).map(s => esc(s.name)).join(" → ")}`)
        .addTo(g.routes);
      const last = f.stops[f.stops.length - 1];
      L.marker([last.lat, last.lon], { icon: L.divIcon({ className: "", html: `<div class="stopdot" style="background:${col}">⚑</div>`,
        iconSize: [20, 20], iconAnchor: [10, 10] }) }).bindTooltip(`Destination of ${esc(f.serial)}: ${esc(last.name)}`).addTo(g.routes);
    }
    const byKey = {}; this.keys = new Set(d.tracks.filter(t => t.age < 10).map(t => t.serial || t.key));
    for (const t of d.tracks) {
      byKey[t.key] = t;
      const s = SRC[t.source] || SRC.virtual;
      if (t.trail.length > 1) L.polyline(t.trail, { color: s.c, weight: 2.5, opacity: .7, interactive: false }).addTo(g.trails);
      const air = t.alt > 2, stale = t.age > 5;
      const cls = `trk ${t.source}${t.phase === "avoid" || t.phase === "brake" ? " avoid" : ""}${t.phase === "hold" ? " hold" : ""}${stale ? " stale" : ""}`;
      const lab = t.source === "detected" ? "?" : t.source === "virtual" ? "V" : "";
      const big = air || this.M.m.getZoom() >= 17;      // parked drones: label only when zoomed in (they stand 12 m apart)
      const html = `<div class="${cls}${air ? "" : " parked"}"><div class="arrow" style="transform:rotate(${t.heading}deg)">${air ? "▲" : ""}</div><span>${lab}</span></div>
        ${big ? `<div class="tlab">${esc(t.serial || t.key)}<br><small>${air ? `${t.alt.toFixed(0)} m · ${t.speed.toFixed(0)} m/s` : "on the ground"}</small></div>` : ""}`;
      const conf = t.conformance ? `<br>route: ${t.conformance.lateral} m off · ${t.conformance.time > 0 ? t.conformance.time + " s late" : -t.conformance.time + " s early"}` : "";
      L.marker([t.lat, t.lon], { icon: L.divIcon({ className: "", html, iconSize: [26, 26], iconAnchor: [13, 13] }), zIndexOffset: 1000 })
        .bindTooltip(`<b>${esc(t.serial || t.key)}</b> – ${s.t}<br>${PHASE[t.phase] || esc(t.phase)} · ${t.alt.toFixed(1)} m · ${t.speed.toFixed(1)} m/s${t.flight_id ? `<br>flight ${t.flight_id}` : ""}${conf}${t.offset_m > 0.5 ? `<br>tactical sidestep ${t.offset_m} m` : ""}${stale ? `<br><b>no data for ${t.age.toFixed(0)} s</b>` : ""}`)
        .on("click", () => { this.follow = this.follow === t.key ? null : t.key; })
        .addTo(g.tracks);
    }
    for (const a of d.alerts) if (a.kind === "proximity" && byKey[a.drone] && byKey[a.other]) {
      const p = [[byKey[a.drone].lat, byKey[a.drone].lon], [byKey[a.other].lat, byKey[a.other].lon]];
      L.polyline(p, { color: a.severity === "alert" ? "#dc2626" : "#d97706", weight: 3, dashArray: "4 5" }).addTo(g.prox);
      L.marker([(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2], { icon: L.divIcon({ className: "", html:
        `<div class="proxlab ${a.severity}">${a.value != null ? a.value.toFixed(0) + " m" : ""}</div>`, iconSize: null }) }).addTo(g.prox);
    }
    if (this.follow && byKey[this.follow]) this.M.m.panTo([byKey[this.follow].lat, byKey[this.follow].lon], { animate: false });
  }
}
function alertList(el, alerts, events) {
  const ic = { alert: "⛔", warn: "⚠️", info: "•" };
  const a = alerts.map(x => `<div class="al ${x.severity}"><b>${ic[x.severity]} ${esc(x.kind.replace("_", " "))}</b> ${esc(x.text)}<small> · ${new Date(x.t * 1000).toLocaleTimeString()}</small></div>`).join("");
  // routine take-offs / landings of the virtual background traffic are left out of the feed (alerts are always shown)
  const e = (events || []).filter(x => !/^SM-V\d+ (took off|landed)/.test(x.text)).slice(0, 14).map(x => `<div class="ev ${x.severity}"><small>${new Date(x.t * 1000).toLocaleTimeString()}</small> ${esc(x.text)}</div>`).join("");
  el.innerHTML = (a || '<div class="hint">No active alerts. All flights conform to their approvals.</div>') + (e ? `<h3>Recent events</h3>${e}` : "");
}
