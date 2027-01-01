/* Mekong Sand Watch – web app. Data comes from data/data.js (window.SW_DATA),
   produced by pipeline/p07_hotspots.py and patched by pipeline/p10_ml_forecast.py. No Planet imagery is used here. */
(function () {
  "use strict";
  const D = window.SW_DATA;
  if (!D) { document.body.innerHTML = "<p style='padding:20px'>No data found. Run the pipeline to create webapp/data/data.js.</p>"; return; }

  const $ = (s, el = document) => el.querySelector(s);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const fmtDate = (d) => { const [y, m, dd] = d.split("-"); return `${+dd} ${MONTHS[+m - 1]} ${y}`; };
  const fmtShort = (d) => { const [, m, dd] = d.split("-"); return `${+dd} ${MONTHS[+m - 1]}`; };
  const monthKey = (d) => d.slice(0, 7);
  const monthLabel = (k) => { const [y, m] = k.split("-"); return `${MONTHS[+m - 1]} ${y}`; };
  const pct = (x) => `${Math.round(x * 100)}%`;
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

  const hotspots = D.hotspots.features.map((f) => ({ ...f.properties, lon: f.geometry.coordinates[0], lat: f.geometry.coordinates[1] }));
  const byId = Object.fromEntries(hotspots.map((h) => [h.id, h]));
  const dates = D.dates;

  const state = { period: "all", reach: "all", hideFixed: false, showDets: false, showMl: false, selected: null };

  /* ---------- period helpers ---------- */
  function periodDates() {
    if (state.period === "all") return dates;
    if (state.period.startsWith("m:")) return dates.filter((d) => monthKey(d) === state.period.slice(2));
    return dates.filter((d) => d === state.period.slice(2));
  }
  function filteredHotspots() {
    const pd = new Set(periodDates());
    return hotspots.filter((h) =>
      (state.reach === "all" || h.reach === state.reach) &&
      !(state.hideFixed && h.possible_fixed_structure) &&
      h.dates_seen.some((d) => pd.has(d)));
  }
  function filteredDetections() {
    const pd = new Set(periodDates());
    return D.detections.filter((d) => pd.has(d.date) && matchesReach(d));
  }
  // The one river-branch rule for sightings: summary, chart and map all use it.
  // Older data has no d.river, so fall back to the branch of the hotspot.
  function matchesReach(d) {
    return state.reach === "all" || (d.river || (byId[d.hotspot] || {}).reach) === state.reach;
  }
  const pClass = (p) => (p >= 0.999 ? "p3" : p >= 0.8 ? "p2" : "p1");
  const sightings = (n) => `${n} sighting${+n === 1 ? "" : "s"}`;
  // Mean sightings per clear date in the chosen period
  function periodMean(h) {
    if (state.period === "all") return h.mean_boats;
    const clear = periodDates().filter((d) => h.dates_clear.includes(d));
    return clear.length ? clear.reduce((sum, d) => sum + (h.boats_per_date[d] || 0), 0) / clear.length : 0;
  }
  const fmtMean = (m) => (m < 1 ? m.toFixed(1) : String(Math.round(m)));
  const periodLabel = (h) => (state.period.startsWith("d:") ? `${sightings(periodMean(h))} on this date` : `${sightings(fmtMean(periodMean(h)))} a date`);
  const isPartial = (d) => (D.per_date[d] || {}).clear_pct < 90;
  const atBank = (p) => (p.detections != null ? p.detections - p.mid_river : "–");

  // The fixed-structure filter and legend entry only make sense when such places exist
  if (!hotspots.some((h) => h.possible_fixed_structure)) {
    $("#f-fixed-wrap").hidden = true;
    $("#lg-fixed").hidden = true;
  }
  const hasCells = !!(D.ml && D.ml.cells && D.ml.cells.length);
  $("#f-ml-wrap").hidden = !hasCells;

  /* ---------- filters ---------- */
  const periodSel = $("#f-period");
  (function buildPeriod() {
    const months = [...new Set(dates.map(monthKey))];
    let html = `<option value="all">Whole dry season (${dates.length} dates)</option><optgroup label="Month">`;
    months.forEach((m) => { html += `<option value="m:${m}">${monthLabel(m)}</option>`; });
    html += `</optgroup><optgroup label="Single image date">`;
    dates.forEach((d) => { html += `<option value="d:${d}">${fmtDate(d)}</option>`; });
    periodSel.innerHTML = html + "</optgroup>";
  })();
  (D.reaches || [...new Set(hotspots.map((h) => h.reach))].sort()).forEach((r) => { $("#f-reach").insertAdjacentHTML("beforeend", `<option value="${esc(r)}">${esc(r)}</option>`); });
  periodSel.addEventListener("change", () => { state.period = periodSel.value; render(); });
  $("#f-reach").addEventListener("change", (e) => { state.reach = e.target.value; render(); });
  $("#f-fixed").addEventListener("change", (e) => { state.hideFixed = e.target.checked; render(); });
  $("#f-dets").addEventListener("change", (e) => { state.showDets = e.target.checked; renderMap(); });
  $("#f-ml").addEventListener("change", (e) => { state.showMl = e.target.checked; $("#ml-legend").hidden = !state.showMl; renderMap(); });

  /* ---------- map ---------- */
  const map = L.map("map", { zoomControl: true, preferCanvas: true });
  const bases = {
    light: L.layerGroup([
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
        maxNativeZoom: 16, maxZoom: 19, zIndex: 1,
        attribution: "Basemap &copy; Esri, HERE, Garmin, &copy; OpenStreetMap contributors",
      }),
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {
        maxNativeZoom: 16, maxZoom: 19, zIndex: 2,
      }),
    ]),
    satellite: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      maxZoom: 19, zIndex: 1, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics (basemap only, not our data)" }),
  };
  let currentBase = "light";
  bases.light.addTo(map);
  const BaseSwitch = L.Control.extend({
    options: { position: "topright" },
    onAdd() {
      const div = L.DomUtil.create("div", "basemap-switch");
      div.innerHTML = `<button data-b="light" class="on">Map</button><button data-b="satellite">Satellite</button>`;
      L.DomEvent.disableClickPropagation(div);
      div.addEventListener("click", (e) => {
        const b = e.target.dataset.b; if (!b || b === currentBase) return;
        map.removeLayer(bases[currentBase]); bases[b].addTo(map); currentBase = b;
        div.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.b === b));
      });
      return div;
    },
  });
  map.addControl(new BaseSwitch());

  const river = L.geoJSON(D.river, { style: { color: css("--accent"), weight: 1.5, opacity: 0.6, fill: false, dashArray: "4 4" } }).addTo(map);
  map.fitBounds(river.getBounds(), { padding: [20, 20] });
  const mlLayer = L.layerGroup().addTo(map);
  const detLayer = L.layerGroup().addTo(map);
  const hsLayer = L.layerGroup().addTo(map);
  const labelLayer = L.layerGroup().addTo(map);
  const markers = {};
  map.attributionControl.setPrefix('<a href="https://leafletjs.com">Leaflet</a>');

  function radius(h) { return 6 + Math.min(10, Math.sqrt(periodMean(h)) * 3); }

  function renderMap() {
    mlLayer.clearLayers(); detLayer.clearLayers(); hsLayer.clearLayers();
    Object.keys(markers).forEach((id) => delete markers[id]);
    // forecast cells first, so sightings and hotspots stay on top
    if (state.showMl && hasCells) {
      D.ml.cells.forEach(({ b: [w, s, e, n], e: expected }) => {
        L.rectangle([[s, w], [n, e]], { stroke: false, fillColor: css(expected >= 1 ? "--ml2" : "--ml1"), fillOpacity: 0.6 })
          .bindTooltip(`<b>AI forecast</b>about ${sightings(expected.toFixed(1))} expected a date in this cell`, { className: "map-tip", sticky: true })
          .addTo(mlLayer);
      });
    }
    if (state.showDets) {
      filteredDetections().forEach((d) => {
        L.circleMarker([d.lat, d.lon], { radius: 2.5, weight: 0, fillColor: css("--det"), fillOpacity: 0.75 })
          .bindTooltip(`<b>Detection, ${fmtDate(d.date)}</b>about ${Math.round(d.length_m)} m long${d.length_m > 75 ? " (may be several boats side by side)" : ""}${d.at_bank ? ", at the bank" : ""}${d.hotspot ? `<br>part of ${d.hotspot}` : ""}`, { className: "map-tip" })
          .addTo(detLayer);
      });
    }
    const hs = filteredHotspots();
    // zone outlines first, so the circles sit on top
    hs.forEach((h) => {
      if (!h.zone) return;
      L.geoJSON(h.zone, {
        interactive: false,
        style: { color: css("--" + pClass(h.persistence)), weight: state.selected === h.id ? 2.5 : 1, opacity: state.selected === h.id ? 1 : 0.55, fillOpacity: state.selected === h.id ? 0.22 : 0.06 },
      }).addTo(hsLayer);
    });
    hs.slice().reverse().forEach((h) => {
      const fill = css("--" + pClass(h.persistence));
      const m = L.circleMarker([h.lat, h.lon], {
        radius: radius(h),
        color: h.possible_fixed_structure ? fill : css("--surface-1"),
        weight: 2,
        fillColor: fill,
        fillOpacity: h.possible_fixed_structure ? 0.08 : 0.9,
      });
      m.bindTooltip(`<b>#${h.rank} ${h.id}</b>seen on ${h.n_seen} of ${h.n_clear} clear dates · ${periodLabel(h)}`, { className: "map-tip" });
      m.on("click", () => select(h.id));
      m.addTo(hsLayer);
      markers[h.id] = m;
    });
    placeLabels();
  }

  // Rank labels for the top 10, placed in rank order; a label that would
  // overlap one already placed is skipped at this zoom (the list still has it).
  function placeLabels() {
    labelLayer.clearLayers();
    const placed = [];
    filteredHotspots().slice(0, 10).forEach((h) => {
      const r = radius(h);
      const p = map.latLngToContainerPoint([h.lat, h.lon]);
      const box = { x: p.x + r + 3, y: p.y - 9, w: 8 + 7 * String(h.rank).length, h: 18 };
      const hits = placed.some((b) => box.x < b.x + b.w + 2 && box.x + box.w + 2 > b.x && box.y < b.y + b.h && box.y + box.h > b.y);
      if (hits) return;
      placed.push(box);
      L.marker([h.lat, h.lon], {
        interactive: false, keyboard: false,
        icon: L.divIcon({ className: "rank-label", html: String(h.rank), iconSize: null, iconAnchor: [-(r + 3), 9] }),
      }).addTo(labelLayer);
    });
  }
  map.on("zoomend", placeLabels);

  /* ---------- tiles ---------- */
  function renderSummary() {
    const hs = filteredHotspots();
    const dets = filteredDetections();
    const pd = periodDates();
    const kpis = [
      { icon: "📍", val: hs.length.toLocaleString(), label: "Hotspots" },
      { icon: "🚢", val: dets.length.toLocaleString(), label: "Sightings" },
      { icon: "📐", val: `${D.channel_km2.toLocaleString()} km²`, label: "Monitored" },
      { icon: "📅", val: pd.length.toLocaleString(), label: "Image dates" },
    ];
    $("#summary").innerHTML = kpis
      .map((k) => `<div class="kpi-item"><span class="kpi-icon" aria-hidden="true">${k.icon}</span><div class="kpi-val">${k.val}</div><div class="kpi-label">${k.label}</div></div>`)
      .join("");
  }

  /* ---------- chart: sightings per date (single series, one axis) ---------- */
  const tip = $("#chart-tip");
  const perKm2 = (p) => (p.per_km2 != null ? p.per_km2.toFixed(1) : "–");
  const partial = dates.filter(isPartial);
  const cloudNote = partial.length
    ? `* Partly under cloud: ${partial.map((d) => `${D.per_date[d].clear_pct}% of the river was clear on ${fmtShort(d)}`).join(", ")}. Boats under the cloud are missing from the count.`
    : "";
  const DATE_NOTES = { "2026-02-20": "3 days after Tết (Lunar New Year): fewer boats out" };
  function renderChart() {
    const pd = new Set(periodDates());
    const counts = dates.map((d) => ({
      d, n: D.detections.filter((x) => x.date === d && matchesReach(x)).length,
      clear: (D.per_date[d] || {}).clear_pct,
      star: isPartial(d) ? "*" : "",
    }));
    // at-bank counts and densities only exist for the whole river
    const whole = state.reach === "all";
    const W = 372, H = 150, ml = 30, mr = 6, mt = 14, mb = 22;
    const max = Math.max(1, ...counts.map((c) => c.n));
    const step = niceStep(max);
    const top = Math.ceil(max / step) * step;
    const iw = W - ml - mr, ih = H - mt - mb;
    const bw = Math.min(26, (iw / counts.length) * 0.6);
    const x = (i) => ml + (iw / counts.length) * (i + 0.5);
    const y = (v) => mt + ih - (v / top) * ih;
    let g = `<g class="grid">`;
    for (let v = 0; v <= top; v += step) g += `<line x1="${ml}" x2="${W - mr}" y1="${y(v)}" y2="${y(v)}"/>`;
    g += `</g><g class="axis">`;
    for (let v = 0; v <= top; v += step) g += `<text x="${ml - 5}" y="${y(v) + 3}" text-anchor="end">${v}</text>`;
    counts.forEach((c, i) => { g += `<text x="${x(i)}" y="${H - 6}" text-anchor="middle">${fmtShort(c.d)}${c.star}</text>`; });
    g += `</g>`;
    const maxI = counts.reduce((a, c, i) => (c.n > counts[a].n ? i : a), 0);
    counts.forEach((c, i) => {
      const h = Math.max(0, y(0) - y(c.n)), r = Math.min(4, h / 2, bw / 2);
      const x0 = x(i) - bw / 2, y0 = y(c.n);
      const path = h > 0
        ? `M${x0},${y(0)} V${y0 + r} Q${x0},${y0} ${x0 + r},${y0} H${x0 + bw - r} Q${x0 + bw},${y0} ${x0 + bw},${y0 + r} V${y(0)} Z`
        : "";
      g += `<path class="bar${pd.has(c.d) ? "" : " dim"}" d="${path}"/>`;
      g += `<text class="val" x="${x(i)}" y="${y0 - 4}" text-anchor="middle">${c.n}</text>`;
      g += `<rect class="hit" data-i="${i}" x="${ml + (iw / counts.length) * i}" y="${mt}" width="${iw / counts.length}" height="${ih}"/>`;
    });
    const el = $("#chart");
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${g}</svg>`;
    el.querySelectorAll(".hit").forEach((r) => {
      const c = counts[+r.dataset.i];
      r.addEventListener("mouseenter", () => {
        const pdI = (D.per_date[c.d] || {});
        tip.innerHTML = `<b>${fmtDate(c.d)}</b>${sightings(c.n)} mid-river<br>${whole ? `${pdI.per_km2 != null ? `${pdI.per_km2.toFixed(1)} per km² of clear river<br>` : ""}${atBank(pdI)} more at the bank (not counted)<br>` : ""}river clear: ${c.clear ?? "–"}%${c.star ? " (partly under cloud)" : ""}${DATE_NOTES[c.d] ? `<br><i>${DATE_NOTES[c.d]}</i>` : ""}`;
        tip.hidden = false;
        const box = el.getBoundingClientRect(), rb = r.getBoundingClientRect(), card = el.parentElement.getBoundingClientRect();
        tip.style.left = Math.min(card.width - 150, rb.left - card.left + rb.width / 2 - 70) + "px";
        tip.style.top = box.top - card.top - 6 + "px";
      });
      r.addEventListener("mouseleave", () => { tip.hidden = true; });
      r.addEventListener("click", () => { state.period = "d:" + c.d; periodSel.value = state.period; render(); });
    });
    $("#chart-table").innerHTML = `<tr><th>Date</th><th>Mid-river sightings</th>${whole ? "<th>Per km² of clear river</th><th>At bank (not counted)</th>" : ""}<th>River clear</th></tr>` +
      counts.map((c) => { const p = D.per_date[c.d] || {}; return `<tr><td>${fmtDate(c.d)}${c.star}</td><td>${c.n}</td>${whole ? `<td>${perKm2(p)}</td><td>${atBank(p)}</td>` : ""}<td>${c.clear ?? "–"}%</td></tr>`; }).join("");
    $("#chart-note").hidden = !cloudNote;
    $("#chart-note").textContent = cloudNote;
  }
  function niceStep(max) {
    const raw = max / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), n = raw / p;
    return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
  }
  $("#chart-table-toggle").addEventListener("click", (e) => {
    const t = $("#chart-table"); t.hidden = !t.hidden; e.target.setAttribute("aria-expanded", String(!t.hidden));
    e.target.textContent = t.hidden ? "Table" : "Hide table";
  });

  /* ---------- list ---------- */
  const EVIDENCE = [
    { key: "strong", title: "Strong evidence", hint: "seen every clear date, at least 5 sightings a date" },
    { key: "moderate", title: "Moderate evidence" },
    { key: "weak", title: "Weak evidence: one cell, under 1 sighting a date", collapsed: true },
  ];
  function renderList() {
    const hs = filteredHotspots();
    const pd = new Set(periodDates());
    $("#list-count").textContent = `${hs.length} of ${hotspots.length}`;
    const shown = new Set(hs.map((h) => h.id));
    $("#list-context").hidden = !["H01", "H02", "H03"].every((id) => shown.has(id));
    if (!hs.length) {
      const noneHere = state.reach !== "all" && !hotspots.some((h) => h.reach === state.reach) && filteredDetections().length;
      $("#list").innerHTML = `<div class="empty">${noneHere ? "No hotspots on this branch. Sightings are still counted above." : "No hotspots match these filters."}</div>`;
      return;
    }
    const row = (h) => {
      const inPeriod = h.dates_seen.filter((d) => pd.has(d)).length;
      const sub = state.period === "all"
        ? `${h.reach} · seen ${h.n_seen} of ${h.n_clear} clear dates`
        : `${h.reach} · seen on ${inPeriod} date${inPeriod === 1 ? "" : "s"} in this period`;
      const sev = h.possible_fixed_structure ? "ring" : (h.persistence >= 0.8 ? "high" : h.persistence >= 0.6 ? "med" : "low");
      return `<li><button class="hs-item${state.selected === h.id ? " active" : ""}" data-id="${h.id}">
        <span class="hs-rank-badge ${sev}">${h.rank}</span>
        <span class="hs-main"><span class="t">${h.id}${h.possible_fixed_structure ? " · possible fixed structure" : ""}${(h.near || []).length ? '<span class="near-tag">Near checkpoint</span>' : ""}</span><span class="s">${esc(sub)}</span></span>
        <span class="hs-right"><span>${periodLabel(h)}</span><span class="pbar" title="Seen on ${pct(h.persistence)} of clear dates"><i style="width:${pct(h.persistence)}"></i></span></span>
      </button></li>`;
    };
    const rows = (items) => `<ol class="hs-list">${items.map(row).join("")}</ol>`;
    const wasOpen = !!$("#list details[open]");
    const graded = EVIDENCE.map((g) => ({ ...g, items: hs.filter((h) => h.evidence === g.key) })).filter((g) => g.items.length);
    const ungraded = hs.filter((h) => !EVIDENCE.some((g) => g.key === h.evidence));
    $("#list").innerHTML = graded.map((g) => {
      const head = `${g.title}${g.hint ? ` <small>${g.hint}</small>` : ""}`;
      if (!g.collapsed) return `<section class="ev-group"><h3 class="ev-head">${head}</h3>${rows(g.items)}</section>`;
      const open = wasOpen || g.items.some((h) => h.id === state.selected);
      return `<details class="ev-group"${open ? " open" : ""}><summary class="ev-head">${head} <small>(${g.items.length})</small></summary>${rows(g.items)}</details>`;
    }).join("") + (ungraded.length ? rows(ungraded) : "");
    $("#list").querySelectorAll(".hs-item").forEach((b) => b.addEventListener("click", () => select(b.dataset.id)));
  }

  /* ---------- detail ---------- */
  // Keep the address bar shareable; replaceState does not fire hashchange
  function setHash(id) {
    try { history.replaceState(null, "", id ? `#${id}` : location.pathname + location.search); } catch (e) { /* not allowed on some file:// pages */ }
  }
  let listScroll = 0;
  function select(id) {
    if (!state.selected) listScroll = $(".side").scrollTop;
    state.selected = id;
    setHash(id);
    renderMap();
    const h = byId[id];
    const m = markers[id];
    map.flyTo([h.lat, h.lon], Math.max(map.getZoom(), 15), { duration: 0.6 });
    if (m) m.openTooltip();
    renderDetail(h);
    renderList();
  }
  function closeDetail() {
    $("#detail").hidden = true; state.selected = null;
    setHash(null);
    $(".side").classList.remove("detail-open");
    renderList(); renderMap();
    $(".side").scrollTop = listScroll;
  }
  function scenarioUrl(h) {
    const single = state.period.startsWith("d:") ? state.period.slice(2) : null;
    const date = h.dates_seen.includes(single) ? single : h.dates_seen.slice().sort().pop();
    return `scenario.html?hotspot=${encodeURIComponent(h.id)}&date=${date}`;
  }
  function forecastCard(h) {
    const f = D.ml && D.ml.hotspots && D.ml.hotspots[h.id];
    if (!f) return "";
    const excluded = D.ml.dates_excluded || {};
    const body = dates.map((d) => {
      const r = (f.by_date || {})[d];
      if (d in excluded) return `<tr><td>${fmtDate(d)}</td><td colspan="3" class="muted">not used (cloud cover)</td></tr>`;
      if (!r) return `<tr><td>${fmtDate(d)}</td><td colspan="3" class="muted">no forecast</td></tr>`;
      return `<tr><td>${fmtDate(d)}</td><td>${r.observed ?? "– (cloud)"}</td><td>${r.expected != null ? r.expected.toFixed(1) : "–"}</td><td>${r.flag ? `<span class="flag ${esc(r.flag)}">${esc(r.flag)}</span>` : ""}</td></tr>`;
    }).join("");
    return `<div class="card"><h3>Seen vs AI forecast</h3>
        <table class="mini-table"><tr><th>Date</th><th>Seen</th><th>Expected</th><th></th></tr>${body}</table>
        <p class="note">Sightings per date. Each forecast uses only the other dates. Rule of thumb, when at least 5 are expected: quiet is under 0.5× the forecast, busy is over 2×. It is not a statistical test.</p></div>`;
  }
  function renderDetail(h) {
    const seen = new Set(h.dates_seen), clear = new Set(h.dates_clear);
    const tl = dates.map((d) => {
      const cls = seen.has(d) ? "seen" : clear.has(d) ? "none" : "cloudy";
      const n = seen.has(d) ? h.boats_per_date[d] : "";
      const label = seen.has(d) ? sightings(n) : clear.has(d) ? "clear, no sightings" : "cloud or no image";
      return `<div class="tl" title="${fmtDate(d)}: ${label}"><span class="dot ${cls}">${n}</span>${fmtShort(d)}</div>`;
    }).join("");
    const gmaps = `https://www.google.com/maps/@${h.lat},${h.lon},500m/data=!3m1!1e3`;
    const cop = `https://browser.dataspace.copernicus.eu/?zoom=15&lat=${h.lat}&lng=${h.lon}`;
    const el = $("#detail");
    el.innerHTML = `
      <button class="btn back" id="back"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>All hotspots</button>
      <div><span class="muted">Rank ${h.rank} of ${hotspots.length} · ${h.reach}</span><h2>${h.id}</h2></div>
      <a class="btn btn-primary" href="${scenarioUrl(h)}">Try a what-if scenario here</a>
      <div class="card"><h3>Why it was flagged</h3><p class="why">${esc(h.why)}</p>
        <div class="badges"><span class="badge">score ${h.score}</span><span class="badge">${h.density_x}× average boat density</span>${(h.near || []).length ? '<span class="badge">near the Vinh Xuong border checkpoint</span>' : ""}${h.possible_fixed_structure ? '<span class="badge">possible fixed structure</span>' : ""}</div></div>
      <div class="card"><h3>Every image date</h3><div class="timeline">${tl}</div>
        <div class="tl-legend"><span><i style="background:var(--p2)"></i>sightings (number)</span><span><i style="border:2px solid var(--line)"></i>clear, no sightings</span><span><i style="background:repeating-linear-gradient(45deg,var(--cloud) 0 3px,transparent 3px 6px);border:1px solid var(--cloud)"></i>cloud / no image</span></div></div>
      ${forecastCard(h)}
      <div class="card"><h3>Facts</h3><dl class="facts">
        <dt>Location</dt><dd>${h.lat.toFixed(5)}, ${h.lon.toFixed(5)}</dd>
        <dt>Seen</dt><dd>${h.n_seen} of ${h.n_clear} clear dates (${pct(h.persistence)})</dd>
        <dt>Sightings per date</dt><dd>${h.mean_boats} on average, up to ${h.max_boats}</dd>
        <dt>Typical object</dt><dd>${h.median_length_m} m long, ${h.median_area_m2.toLocaleString()} m²</dd>
        <dt>Zone size</dt><dd>${h.zone_km2} km² (${h.cells} cell${h.cells === 1 ? "" : "s"} of ${P.cell_m} × ${P.cell_m} m)</dd>
        <dt>Boat density</dt><dd>${h.density_x}× the average for this river</dd></dl></div>
      <div class="card"><h3>Look for yourself</h3><div class="links">
        <a class="btn" href="${gmaps}" target="_blank" rel="noopener">Google Maps satellite</a>
        <a class="btn" href="${cop}" target="_blank" rel="noopener">Copernicus Browser (Sentinel-2)</a></div>
        <p class="note">Our detections come from 3 m PlanetScope images. Those images can't be published under Planet's licence, so the links above open free public imagery of the same spot (taken on other dates).</p></div>
      <p class="note">Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining.</p>`;
    el.hidden = false;
    el.scrollTop = 0;
    $(".side").scrollTop = 0;
    $(".side").classList.add("detail-open");   // on small screens the detail replaces the list
    if (window.matchMedia("(max-width: 860px)").matches) el.scrollIntoView({ block: "start" });
    $("#back").addEventListener("click", closeDetail);
    $("#back").focus({ preventScroll: true });
  }

  /* ---------- data tab ---------- */
  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  const csvCell = (v) => { const s = Array.isArray(v) ? v.join(";") : String(v ?? ""); return /[",\n;]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const hsCols = ["id", "rank", "evidence", "lat", "lon", "reach", "cells", "zone_km2", "n_seen", "n_clear", "persistence", "mean_boats", "max_boats", "density_x", "median_length_m", "median_area_m2", "possible_fixed_structure", "score", "dates_seen", "why"];
  $("#dl-geojson").addEventListener("click", () => download("mekong_sandwatch_hotspots.geojson", JSON.stringify(D.hotspots, null, 1), "application/geo+json"));
  $("#dl-csv").addEventListener("click", () => download("mekong_sandwatch_hotspots.csv",
    [hsCols.join(",")].concat(hotspots.map((h) => hsCols.map((c) => csvCell(h[c])).join(","))).join("\n"), "text/csv"));
  $("#dl-dets").addEventListener("click", () => {
    const cols = ["id", "date", "lat", "lon", "length_m", "area_m2", "river", "hotspot"];
    download("mekong_sandwatch_detections.csv", [cols.join(",")].concat(D.detections.map((d) => cols.map((c) => csvCell(d[c])).join(","))).join("\n"), "text/csv");
  });
  $("#dates-table").innerHTML = `<tr><th>Date</th><th>River clear</th><th>Mid-river sightings</th><th>Per km² of clear river</th><th>At bank (not counted)</th></tr>` +
    dates.map((d) => { const p = D.per_date[d] || {}; return `<tr><td>${fmtDate(d)}${isPartial(d) ? "*" : ""}</td><td>${p.clear_pct ?? "–"}%</td><td>${p.mid_river ?? "–"}</td><td>${perKm2(p)}</td><td>${atBank(p)}</td></tr>`; }).join("");
  if (cloudNote) $("#dates-table").insertAdjacentHTML("afterend", `<p class="note chart-note">${esc(cloudNote)}</p>`);
  $("#hs-table").innerHTML = `<tr><th>Rank</th><th>ID</th><th>Evidence</th><th>River</th><th>Seen</th><th>Sightings/date</th><th>Density</th><th>Zone</th><th>Lat, lon</th><th>Note</th></tr>` +
    hotspots.map((h) => `<tr><td>${h.rank}</td><td>${h.id}</td><td>${h.evidence || "–"}</td><td>${h.reach}</td><td>${h.n_seen}/${h.n_clear}</td><td>${h.mean_boats}</td><td>${h.density_x}×</td><td>${h.zone_km2} km²</td><td>${h.lat.toFixed(4)}, ${h.lon.toFixed(4)}</td><td>${[h.possible_fixed_structure ? "possible fixed structure" : "", (h.near || []).length ? "near border checkpoint" : ""].filter(Boolean).join("; ")}</td></tr>`).join("");

  /* ---------- about tab ---------- */
  const P = D.params;
  const rv = D.review;
  function aiSection() {
    const ml = D.ml, lodo = ml && ml.metrics && ml.metrics.lodo, fwd = ml && ml.metrics && ml.metrics.forward;
    if (!lodo || !fwd) return "";
    const share = (x) => `${(x * 100).toFixed(1)}%`;
    const num = (x) => x.toFixed(3);
    const range = ([lo, hi]) => `95% interval ${lo} to ${hi}%`;
    const rowsFor = (m, name) => [
      ["Error (Poisson deviance, lower is better)", m.deviance, num],
      ["Finding cells with sightings (average precision, higher is better)", m.avg_precision, num],
      ["Share of sightings in its top 100 cells (higher is better)", m.top100_capture, share],
    ].map(([label, v, f], i) => `<tr>${i ? "" : `<th rowspan="3">${name}</th>`}<td>${label}</td><td>${f(v.model)}</td><td>${f(v.own_mean)}</td><td>${f(v.neighbour_mean)}</td></tr>`).join("");
    const gain = (m, name) => `<li><b>${name}:</b> error ${m.gain_vs_own_pct}% lower than the cell's own average (${range(m.gain_vs_own_ci)}) and ${m.gain_vs_neighbour_pct}% lower than the neighbourhood average (${range(m.gain_vs_neighbour_ci)}). It beat the neighbourhood average on ${m.wins_vs_neighbour} of ${m.n_dates} dates.</li>`;
    return `<h3>How AI is used</h3>
    <p>The sightings and hotspots come from fixed rules, not from AI. A separate model forecasts how many sightings to expect in each river cell, so that a date can be compared with what is usual there.</p>
    <p>${esc(ml.summary)}</p>
    <ul>
      <li><b>Model:</b> ${esc(ml.model)}.</li>
      <li><b>Forecasts:</b> ${esc(ml.target)}, for ${ml.n_cells.toLocaleString()} cells and ${ml.dates_used.length} dates.</li>
      ${Object.entries(ml.dates_excluded || {}).map(([d, why]) => `<li><b>Not used:</b> ${fmtDate(d)} (${esc(why)}).</li>`).join("")}
    </ul>
    <details><summary>The ${ml.features.length} inputs</summary><ul>${ml.features.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></details>
    <p>We tested it in two ways against two simple averages: the cell's own average, and the average of its neighbourhood.</p>
    <ul>${gain(lodo, `Leave one date out (${lodo.n_dates} dates)`)}${gain(fwd, `Past to future (last ${fwd.n_dates} dates, from earlier dates only)`)}</ul>
    <div class="table-scroll"><table class="table"><tr><th>Test</th><th>Measure</th><th>AI model</th><th>Own average</th><th>Neighbourhood average</th></tr>${rowsFor(lodo, "Leave one date out")}${rowsFor(fwd, "Past to future")}</table></div>
    <p><b>Weaknesses</b></p>
    <ul>${(ml.limits || []).map((l) => `<li>${esc(l)}</li>`).join("")}</ul>`;
  }
  $("#about").innerHTML = `
    <h2>How this map is made</h2>
    <p>Sand mining in the Mekong is linked to riverbank collapse and a sinking delta, and it is hard to watch from the ground. Boats that keep returning to one place can be a reason to check for it. This map shows where boats gather on the Tien and Hau rivers around Tan Chau (An Giang, Vietnam), from satellite images.</p>
    <h3>Steps</h3>
    <ol>
      <li><b>River area.</b> River outline from OpenStreetMap plus a 75 m margin for boats moored at the bank (${D.channel_km2} km² of channel watched).</li>
      <li><b>Images.</b> ${dates.length} clear dry-season dates (${fmtDate(dates[0])} to ${fmtDate(dates[dates.length - 1])}) of 3 m PlanetScope surface reflectance, harmonized to Sentinel-2.</li>
      <li><b>Clean-up.</b> Cloud, haze and shadow removed with Planet's UDM2 mask; all dates put on one 3 m grid and lined up with each other. An extra check removes small white clouds the mask missed, and the strip where their shadows fall (worked out from the sun's direction).</li>
      <li><b>Water.</b> Water index NDWI = (green − near-infrared) / (green + near-infrared). Pixels that are water on most dates form the river channel.</li>
      <li><b>Boats.</b> Inside the channel, each pixel is compared with the open water around it (within about 150 m, leaving other boats out of that average). A patch of at least 90 m² that is much brighter than that water, or has a much lower water index (NDWI), counts as a detection. The outer 12 m of the river is skipped, and objects within 30 m of the bank are left out of the counts, because there moored boats and bank edges look alike at 3 m.</li>
      <li><b>Hotspots.</b> The river is split into ${P.cell_m} × ${P.cell_m} m cells. A cell is a hotspot cell if boats were in it on at least ${Math.round(P.min_persistence * 100)}% of the dates it was cloud-free (and at least ${P.min_dates} dates), with on average at least ${P.density_x} times as many boats as a typical cell of this river (${P.background_per_cell} boats per date). The density rule keeps busy shipping lanes, where boats only pass through, from counting. Touching hotspot cells form a zone; large zones are split at their busiest points. Zones are ranked by how often boats are there and how many.</li>
    </ol>
    ${rv ? `<h3>How accurate is it?</h3><p>Two AI reviewers checked 120 detections. Leaving out unclear ones, 86–88% were boats. No person has checked them yet, and missed boats were not measured.</p>` : ""}
    ${aiSection()}
    <h3>Limits</h3>
    <ul>
      <li>Satellite images show boats, not what they are doing. This map helps choose places to check; it does not identify sand mining. It also does not measure sand volumes or show that boats caused erosion.</li>
      <li>A sighting is not a unique boat. 1,022 of 3,327 mid-river sightings are longer than 75 m, so they may be several boats side by side or rafts counted as one.</li>
      <li>5,470 of 8,797 raw detections were within 30 m of the bank and were left out.</li>
      <li>The map is not live. Planet images reach us about 30 days after they are taken, and only cloud-free days are usable.</li>
      <li>${dates.length} dates show where boats keep coming back. Any visit between two image dates is missed.</li>
      <li>Ferries, fishing boats and houseboats also count as boats. Places with the same size and position every time are flagged as possible fixed structures.</li>
      <li>Very small boats (under ~15 m) are hard to see at 3 m pixels. Boats moored within 30 m of the bank are not counted, so busy waterfronts and loading berths are under-represented. Dark-hulled boats that look darker than the water are also missed, because at 3 m they look like cloud shadows and current lines.</li>
      <li>20 Feb 2026 was three days after Tết (Lunar New Year), and far fewer boats were out than on the other dates.</li>
      <li>Not every gathering is mining. ${hotspots.filter((h) => (h.near || []).length).length} of the ${hotspots.length} hotspots are within 3.5 km of the Vinh Xuong river border checkpoint (Cambodian border), where cargo boats wait for clearance and a car ferry crosses. Those hotspots carry a note. The Hau River near Chau Doc also has floating fish-farm villages.</li>
      <li>The study area covers the Tien River from the Cambodian border reach down to Tan Chau town, and the Hau River north of Chau Doc. The wide Tien reach east of Tan Chau (towards Hong Ngu) is not included yet.</li>
    </ul>
    <h3>Data and licence</h3>
    <p>Imagery: PlanetScope © Planet Labs PBC, used under the Education and Research programme. Raw images are not published; only derived positions and counts are. River outline: © OpenStreetMap contributors (ODbL). Basemaps: Esri Light Gray Canvas and Esri World Imagery.</p>
    <p class="muted">Data generated ${esc(D.generated)}. Global Software Engineering 2026, Team B.</p>`;

  /* ---------- tabs ---------- */
  function showTab(name) {
    document.querySelectorAll(".tabs button").forEach((x) => x.setAttribute("aria-selected", String(x.dataset.tab === name)));
    document.querySelectorAll(".tab-panel").forEach((p) => { p.hidden = p.id !== "tab-" + name; });
    if (name === "map") map.invalidateSize();
  }
  document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  $("#sdg-open").addEventListener("click", () => showTab("sdgs"));

  function render() { renderSummary(); renderChart(); renderList(); renderMap(); }
  render();

  /* ---------- deep links: index.html#H03 ---------- */
  function openFromHash() {
    const h = byId[location.hash.slice(1).toUpperCase()];
    if (!h) { if (state.selected) closeDetail(); return; }
    showTab("map");
    if (!filteredHotspots().includes(h)) {   // a linked hotspot must be visible
      state.period = periodSel.value = "all";
      state.reach = $("#f-reach").value = "all";
      state.hideFixed = $("#f-fixed").checked = false;
      render();
    }
    select(h.id);
  }
  window.addEventListener("hashchange", openFromHash);
  openFromHash();
})();
