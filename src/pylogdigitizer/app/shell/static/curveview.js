// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// curveview.js - the one curve-editing view of the curve editor and of the app's Trace & fix step.
// A track image (several looks, adjustable opacity) under the traced curve, drawn in track pixels (x) and depth (y):
// the data points as dots, edit dots with their window, void and wrap bands. Everything it shows comes from the page's
// api object; it holds only the picture and the curve of the window on screen. Vanilla JS, no build step, no libraries.
"use strict";
const CurveView = (() => {
  const BASES = [["none", "None", "No picture"], ["original", "Scan", "Original scan"], ["straight", "Straight", "Straightened, grid kept"],
    ["nogrid", "No grid", "Grid removed"], ["nogrid_faint", "Faint grid", "Grid removed, faint grid"]];
  const OTHER = ["#2563eb", "#16a34a", "#b400b4"];
  const TOOLS = [["dot", "●", "Dot", "Click: new dot. Drag a dot or a point to move it"], ["void", "▭", "Void", "Click top, then bottom: set null"],
    ["wrap", "↔", "Wrap", "Click top, then bottom of a wrapped stretch"]];
  const num = (v, d) => (v == null || !isFinite(v)) ? "–" : (+v).toFixed(d == null ? 1 : d);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  function create(o) {
    const host = o.host, api = o.api, q = s => host.querySelector(s), dpr = () => window.devicePixelRatio || 1;
    host.insertAdjacentHTML("afterbegin",
      '<canvas class="cv-plot"></canvas><canvas class="cv-strip" title="Overview: click to jump"></canvas>' +
      '<div class="cv-top"><span class="cv-slot"></span><span class="cv-base"></span><input class="cv-op" type="range" min="0" max="1" step="0.05" value="0.8" title="Picture opacity"></div>' +
      '<div class="cv-foot"><input class="cv-dsl" type="range" step="0.1" title="Depth"><input class="cv-dnum" type="number" step="1" title="Depth (ft)">' +
      '<input class="cv-zsl" type="range" min="1" max="20" step="0.05" title="Zoom"><input class="cv-znum" type="number" min="1" max="20" step="0.25" title="Zoom"></div><div class="cv-hover"></div>');
    const cvP = q(".cv-plot"), cvS = q(".cv-strip");
    let info = null, V = {cx: 0, cd: 0, z: 1}, data = null, layer = null, ov = null, base = o.base || "nogrid_faint", opacity = 0.8, tool = "dot";
    const nextS = {method: "retrace", window: 1, spacing: 1, snap: true};
    let hide = false, showAuto = true, pend = null, grab = null, pan = null, hover = null, spotI = -1, busy = false;
    let seqD = 0, seqL = 0, tD = null, tL = null, lastUrl = null;

    // ---------------------------------------------------------------- geometry
    const geo = () => { const W = cvP.clientWidth, H = cvP.clientHeight; return {W: W, H: H, L: 58, R: Math.max(200, W - 84), T: 58, B: Math.max(120, H - 46)}; };
    const spanX = () => (info.width + 80) / V.z;
    const sc = g => (g.R - g.L) / spanX();
    const spanD = g => spanX() * (g.B - g.T) / (g.R - g.L) / info.ppf;
    const sx = (x, g) => g.L + (x - (V.cx - spanX() / 2)) * sc(g);
    const sy = (d, g) => g.T + (d - (V.cd - spanD(g) / 2)) * info.ppf * sc(g);
    const xAt = (p, g) => V.cx - spanX() / 2 + (p - g.L) / sc(g);
    const dAt = (p, g) => V.cd - spanD(g) / 2 + (p - g.T) / (info.ppf * sc(g));
    const visible = () => { const h = spanD(geo()); return [V.cd - h / 2, V.cd + h / 2]; };
    function valueAt(x) {
      const s = info.scale, l = +s.left, r = +s.right, f = x / info.width;
      return String(s.type).indexOf("log") === 0 ? Math.pow(10, Math.log10(l) + f * (Math.log10(r) - Math.log10(l))) : l + f * (r - l);
    }
    function clampView() {
      V.z = clamp(V.z, 1, 20); const g = geo(), h = spanD(g), r = info.range, sxp = spanX();
      V.cd = clamp(V.cd, r[0] + h / 2 * 0.2, Math.max(r[0] + h / 2 * 0.2, r[1] - h / 2 * 0.2));
      V.cx = sxp >= info.width + 80 ? info.width / 2 : clamp(V.cx, -40 + sxp / 2, info.width + 40 - sxp / 2);
    }
    function setup(cv) {
      const d = dpr(), w = cv.clientWidth, h = cv.clientHeight;
      if (cv.width !== Math.round(w * d) || cv.height !== Math.round(h * d)) { cv.width = Math.round(w * d); cv.height = Math.round(h * d); }
      const c = cv.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0); c.clearRect(0, 0, w, h); return c;
    }

    // ---------------------------------------------------------------- data
    function loadData() {
      if (!info) return Promise.resolve(); const my = ++seqD, g = geo(), [t, b] = visible(), h = b - t;
      return api.view({top: t - h * 0.1, bottom: b + h * 0.1, px: Math.round(g.B - g.T), spacing: nextS.spacing}).then(d => { if (my === seqD) { data = d; draw(); } });
    }
    function layerOk() {
      if (!layer || layer.kind !== base) return false; const g = geo(), [t, b] = visible(), s = sc(g) * dpr();
      return layer.top <= t && layer.bottom >= b && s <= layer.s * 1.5 && s >= layer.s * 0.6;
    }
    function loadLayer(force) {
      if (!info) return Promise.resolve();
      if (base === "none" || !info.layers[base]) { layer = null; draw(); return Promise.resolve(); }
      if (!force && layerOk()) return Promise.resolve();
      const my = ++seqL, g = geo(), [t, b] = visible(), h = b - t, t2 = t - 0.25 * h, b2 = b + 0.25 * h, s = sc(g) * dpr(), rows = (b2 - t2) * info.ppf;
      const w = Math.min(info.width, Math.max(32, Math.round(info.width * s))), hh = Math.min(Math.round(rows), Math.max(32, Math.round(rows * s)));
      return fetch(api.layerUrl(base, t2, b2, w, hh)).then(r => { if (!r.ok) throw new Error("no picture"); const T = +r.headers.get("X-Top"), B = +r.headers.get("X-Bottom"); return r.blob().then(bl => [T, B, bl]); })
        .then(a => new Promise((res, rej) => { const url = URL.createObjectURL(a[2]); const im = new Image(); im.onload = () => res([a[0], a[1], im]); im.onerror = () => { URL.revokeObjectURL(url); rej(new Error("decode")); }; im.src = url; }))
        .then(a => { if (my !== seqL) { URL.revokeObjectURL(a[2].src); return; } if (lastUrl) URL.revokeObjectURL(lastUrl); lastUrl = a[2].src; layer = {img: a[2], top: a[0], bottom: a[1], kind: base, s: s}; draw(); })
        .catch(() => {});
    }
    function loadOverview() {
      if (!info || !api.overview) return Promise.resolve();
      return api.overview(Math.round(cvS.clientHeight)).then(d => { ov = d.cur; drawStrip(); });
    }
    function later() { draw(); clearTimeout(tD); tD = setTimeout(() => { loadData(); loadLayer(false); }, 90); }

    // ---------------------------------------------------------------- drawing
    function line(c, s, g, color, w, dash) {
      if (!s) return; c.beginPath(); let pen = false;
      for (let i = 0; i < s.d.length; i++) {
        if (s.v[i] == null) { pen = false; continue; }
        const x = sx(s.v[i], g), y = sy(s.d[i], g); if (pen) c.lineTo(x, y); else { c.moveTo(x, y); pen = true; }
      }
      c.strokeStyle = color; c.lineWidth = w; c.setLineDash(dash || []); c.lineJoin = "round"; c.stroke(); c.setLineDash([]);
    }
    function previewed(s) {    // the curve with the dot being dragged applied locally (cosine fade over its window); the server redoes it exactly on release
      if (!grab || !grab.moved || !s) return s; const dx = grab.cur.x - grab.x0, w = grab.window || nextS.window, dep = grab.depth;
      const v = s.v.map((x, i) => { if (x == null) return x; const t = Math.abs(s.d[i] - dep) / w; return t >= 1 ? x : x + dx * (0.5 + 0.5 * Math.cos(Math.PI * t)); });
      return {d: s.d, v: v};
    }
    function draw() {
      const cv = cvP, c = setup(cv), g = geo(); if (!info) return;
      c.font = "11.5px -apple-system,system-ui,sans-serif"; c.textBaseline = "middle";
      const y0 = sy(visible()[0], g), x0 = sx(0, g), x1 = sx(info.width, g);
      c.save(); c.beginPath(); c.rect(g.L - 2, g.T, g.R - g.L + 4, g.B - g.T); c.clip();
      if (layer && layer.kind === base && base !== "none") {
        c.globalAlpha = opacity; c.imageSmoothingEnabled = true;
        c.drawImage(layer.img, x0, sy(layer.top, g), x1 - x0, sy(layer.bottom, g) - sy(layer.top, g)); c.globalAlpha = 1;
      }
      const step = niceStep(visible()[1] - visible()[0], Math.max(3, (g.B - g.T) / 70));
      c.strokeStyle = "rgba(148,163,184,.30)"; c.lineWidth = 1;
      for (let d = Math.ceil(visible()[0] / step) * step; d <= visible()[1]; d += step) { const y = Math.round(sy(d, g)) + 0.5; c.beginPath(); c.moveTo(g.L, y); c.lineTo(g.R, y); c.stroke(); }
      for (const t of (data && data.text) || []) {      // text the first trace was joined across
        const xa = sx(t[2], g), ya = sy(t[0], g), w = sx(t[3], g) - xa, h = sy(t[1], g) - ya;
        c.fillStyle = "rgba(14,165,233,.15)"; c.fillRect(xa, ya, w, h); c.strokeStyle = "rgba(2,132,199,.9)"; c.lineWidth = 1.2; c.setLineDash([4, 3]); c.strokeRect(xa + 0.5, ya + 0.5, w, h); c.setLineDash([]);
        c.font = "10px -apple-system,system-ui,sans-serif"; c.fillStyle = "#0369a1"; c.textAlign = "left"; c.fillText("text", xa + 3, ya + 7); c.font = "11.5px -apple-system,system-ui,sans-serif";
      }
      const sp = info.spots && info.spots[spotI];
      if (sp) { c.fillStyle = "rgba(250,204,21,.25)"; c.fillRect(g.L, sy(sp.top, g), g.R - g.L, Math.max(3, sy(sp.base, g) - sy(sp.top, g))); }
      for (const d of info.dots) if (d.kind !== "point") {
        const ya = sy(d.depth, g), yb = sy(d.depth_end, g); c.fillStyle = d.kind === "void" ? "rgba(148,163,184,.40)" : "rgba(147,51,234,.20)";
        c.fillRect(g.L, ya, g.R - g.L, Math.max(2, yb - ya));
      }
      if (data && !hide) {
        (data.others || []).forEach((s, i) => line(c, s, g, OTHER[i % 3], 1.4, null));
        if (showAuto) line(c, data.auto, g, "#6b7280", 1.3, [5, 4]);
        line(c, previewed(data.cur), g, "#d62728", 1.8); line(c, previewed(data.edited), g, "#16a34a", 3);
        c.fillStyle = "#fff"; c.strokeStyle = "#d62728"; c.lineWidth = 1.3;
        for (const h of data.handles || []) { const x = sx(h[1], g), y = sy(h[0], g); c.beginPath(); c.arc(x, y, 3.2, 0, 6.2832); c.fill(); c.stroke(); }
      }
      for (const d of info.dots) if (d.kind === "point") {
        const gd = grab && grab.type === "dot" && grab.id === d.id && grab.moved, X = sx(gd ? grab.cur.x : d.x, g), Y = sy(gd ? grab.cur.depth : d.depth, g);
        if (Y < g.T - 20 || Y > g.B + 20) continue;
        c.strokeStyle = "rgba(250,204,21,.55)"; c.lineWidth = 5; c.beginPath(); c.moveTo(X, sy(d.depth - (d.window || 1), g)); c.lineTo(X, sy(d.depth + (d.window || 1), g)); c.stroke();
        c.fillStyle = d.method === "drag" ? "#fb923c" : "#facc15"; c.strokeStyle = "#111827"; c.lineWidth = 1.3; c.beginPath();
        if (d.method === "drag") { c.moveTo(X, Y - 7); c.lineTo(X + 7, Y); c.lineTo(X, Y + 7); c.lineTo(X - 7, Y); c.closePath(); } else c.arc(X, Y, 6, 0, 6.2832);
        c.fill(); c.stroke();
      }
      if (grab && grab.type === "pt" && grab.moved) { c.fillStyle = "#fb923c"; c.strokeStyle = "#111827"; c.beginPath(); c.arc(sx(grab.cur.x, g), sy(grab.depth, g), 5, 0, 6.2832); c.fill(); c.stroke(); }
      if (pend) { const y = sy(pend.d, g); c.strokeStyle = "#d97706"; c.lineWidth = 1.5; c.setLineDash([6, 4]); c.beginPath(); c.moveTo(g.L, y); c.lineTo(g.R, y); c.stroke(); c.setLineDash([]); }
      if (o.drawExtra) o.drawExtra(c, g, {sx: sx, sy: sy});
      c.restore();
      c.strokeStyle = "#374151"; c.lineWidth = 1.4; for (const x of [x0, x1]) if (x >= g.L - 2 && x <= g.R + 2) { c.beginPath(); c.moveTo(Math.round(x) + 0.5, g.T - 12); c.lineTo(Math.round(x) + 0.5, g.B); c.stroke(); }
      c.fillStyle = "#4b5563"; c.textAlign = "right";
      for (let d = Math.ceil(visible()[0] / step) * step; d <= visible()[1]; d += step) c.fillText(String(Math.round(d * 100) / 100), g.L - 7, sy(d, g));
      c.fillStyle = "#111827"; c.font = "600 12px -apple-system,system-ui,sans-serif";
      c.textAlign = "left"; if (x0 >= g.L - 2) c.fillText(String(info.scale.left), x0 + 4, g.T - 20);
      c.textAlign = "right"; if (x1 <= g.R + 2) c.fillText(String(info.scale.right), x1 - 4, g.T - 20);
      c.textAlign = "center"; c.fillText(info.name + (info.unit ? " (" + info.unit + ")" : ""), (Math.max(x0, g.L) + Math.min(x1, g.R)) / 2, g.T - 20);
      drawStrip();
    }
    function niceStep(span, n) { const raw = span / n, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p; return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p; }
    function drawStrip() {
      const c = setup(cvS), w = cvS.clientWidth, h = cvS.clientHeight; if (!info) return;
      const r0 = info.range[0], r1 = info.range[1], span = Math.max(1e-6, r1 - r0), Y = d => 4 + (d - r0) / span * (h - 8);
      for (const s of info.spots || []) { c.fillStyle = "rgba(220,38,38,.30)"; c.fillRect(0, Y(s.top), w, Math.max(2, Y(s.base) - Y(s.top))); }
      if (ov) {
        c.beginPath(); let pen = false;
        for (let i = 0; i < ov.d.length; i++) { if (ov.v[i] == null) { pen = false; continue; } const x = 3 + clamp(ov.v[i] / info.width, 0, 1) * (w - 6), y = Y(ov.d[i]); if (pen) c.lineTo(x, y); else { c.moveTo(x, y); pen = true; } }
        c.strokeStyle = "#d62728"; c.lineWidth = 0.9; c.stroke();
      }
      const [t, b] = visible(), a = Y(Math.max(r0, t)), e = Y(Math.min(r1, b)); c.fillStyle = "rgba(37,99,235,.18)"; c.strokeStyle = "#2563eb"; c.lineWidth = 1;
      c.fillRect(0, a, w, Math.max(3, e - a)); c.strokeRect(0.5, a, w - 1, Math.max(3, e - a));
    }

    // ---------------------------------------------------------------- controls
    function syncControls() {
      if (!info) return; const sl = q(".cv-dsl"); sl.min = info.range[0]; sl.max = info.range[1]; sl.value = V.cd; q(".cv-dnum").value = num(V.cd, 1);
      q(".cv-zsl").value = V.z; q(".cv-znum").value = num(V.z, 2);
      q(".cv-base").innerHTML = BASES.map(b => '<button data-b="' + b[0] + '" class="' + (b[0] === base ? "on" : "") + '" title="' + b[2] + '"' + (b[0] !== "none" && !info.layers[b[0]] ? " disabled" : "") + ">" + b[1] + "</button>").join("");
      host.querySelectorAll(".cv-base button").forEach(b => b.onclick = () => { base = b.dataset.b; layer = null; syncControls(); loadLayer(true); draw(); });
    }
    function setZoom(z, px, py) {
      const g = geo(), fx = px == null ? 0.5 : (px - g.L) / (g.R - g.L), fy = py == null ? 0.5 : (py - g.T) / (g.B - g.T);
      const ax = xAt(g.L + fx * (g.R - g.L), g), ad = dAt(g.T + fy * (g.B - g.T), g); V.z = clamp(z, 1, 20);
      V.cx = ax - (fx - 0.5) * spanX(); V.cd = ad - (fy - 0.5) * spanD(g); clampView(); syncControls(); later();
    }
    function panBy(dx, dd) { V.cx += dx; V.cd += dd; clampView(); syncControls(); later(); }
    function goto(d) { V.cd = d; clampView(); syncControls(); later(); }
    function nextSpot() {
      const sp = info && info.spots || []; if (!sp.length) return null; spotI = (spotI + 1) % sp.length; const s = sp[spotI]; goto((s.top + s.base) / 2); return s;
    }
    q(".cv-op").oninput = e => { opacity = +e.target.value; draw(); };
    q(".cv-dsl").oninput = e => { V.cd = +e.target.value; clampView(); syncControls(); later(); };
    q(".cv-dnum").onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v)) goto(v); };
    q(".cv-zsl").oninput = e => setZoom(+e.target.value);
    q(".cv-znum").onchange = e => { const v = parseFloat(e.target.value); if (isFinite(v)) setZoom(v); };

    // the side panel: tools and the settings of the next dots
    function buildPanel() {
      const p = o.panel; if (!p) return; const tools = TOOLS.concat(o.tools || []);
      p.innerHTML = '<div class="cv-tools">' + tools.map(t => '<button data-t="' + t[0] + '" class="' + (t[0] === tool ? "on" : "") + '" title="' + t[3] + '"><i>' + t[1] + "</i>" + t[2] + "</button>").join("") + "</div>" +
        '<div class="cv-next"><div class="cv-seg"><button data-m="retrace" title="Re-trace on the ink through the dot">Re-trace</button><button data-m="drag" title="Pull the line to the dot">Drag</button></div>' +
        '<label title="Window: ft each side of a dot">Window<input id="cvWin" type="number" min="0.1" step="0.5" value="1"></label>' +
        '<label title="Spacing of the data dots (ft)">Spacing<input id="cvSp" type="number" min="0.1" step="0.5" value="1"></label>' +
        '<label title="New dots snap to the ink"><input id="cvSnap" type="checkbox" checked> Snap</label>' +
        '<label title="Hide the traced curves"><input id="cvHide" type="checkbox"> Hide</label>' +
        '<label title="Show the automatic trace"><input id="cvAuto" type="checkbox" checked> Auto</label></div>';
      const sync = () => { p.querySelectorAll(".cv-tools button").forEach(b => b.classList.toggle("on", b.dataset.t === tool));
        p.querySelectorAll(".cv-seg button").forEach(b => b.classList.toggle("on", b.dataset.m === nextS.method)); };
      p.querySelectorAll(".cv-tools button").forEach(b => b.onclick = () => { tool = b.dataset.t; pend = null; sync(); draw(); if (o.onTool) o.onTool(tool); });
      p.querySelectorAll(".cv-seg button").forEach(b => b.onclick = () => { nextS.method = b.dataset.m; sync(); });
      p.querySelector("#cvWin").onchange = e => { nextS.window = Math.max(0.1, parseFloat(e.target.value) || 1); e.target.value = nextS.window; };
      p.querySelector("#cvSp").onchange = e => { nextS.spacing = Math.max(0.1, parseFloat(e.target.value) || 1); e.target.value = nextS.spacing; loadData(); };
      p.querySelector("#cvSnap").onchange = e => { nextS.snap = e.target.checked; };
      p.querySelector("#cvHide").onchange = e => { hide = e.target.checked; draw(); };
      p.querySelector("#cvAuto").onchange = e => { showAuto = e.target.checked; draw(); };
      o.syncPanel = sync; sync();
    }
    function setTool(t) { tool = t; pend = null; if (o.syncPanel) o.syncPanel(); draw(); }

    // ---------------------------------------------------------------- pointer
    const pos = ev => { const r = cvP.getBoundingClientRect(); return {x: ev.clientX - r.left, y: ev.clientY - r.top}; };
    const inside = (p, g) => p.x >= g.L - 8 && p.x <= g.R + 8 && p.y >= g.T - 4 && p.y <= g.B + 4;
    function nearDot(p, g) {
      let best = null, bd = 13; for (const d of info.dots) if (d.kind === "point") { const k = Math.hypot(sx(d.x, g) - p.x, sy(d.depth, g) - p.y); if (k <= bd) { bd = k; best = d; } } return best;
    }
    function nearPoint(p, g) {
      if (!data || hide) return null; let best = null, bd = 12;
      for (const h of data.handles || []) { const k = Math.hypot(sx(h[1], g) - p.x, sy(h[0], g) - p.y); if (k <= bd) { bd = k; best = {depth: h[0], x: h[1]}; } }
      if (best) return best; const s = data.cur; bd = 9;
      for (let i = 0; i < s.d.length; i++) { if (s.v[i] == null) continue; const k = Math.hypot(sx(s.v[i], g) - p.x, sy(s.d[i], g) - p.y); if (k <= bd) { bd = k; best = {depth: s.d[i], x: s.v[i]}; } }
      return best;
    }
    function run(pr) { if (busy) return Promise.resolve(); busy = true; cvP.classList.add("busy"); return pr.then(r => { if (r && o.onInfo) o.onInfo(r); return r; }).catch(() => {}).finally(() => { busy = false; cvP.classList.remove("busy"); }); }
    const settings = () => ({method: nextS.method, window: nextS.window, spacing: nextS.spacing, snap: nextS.snap});
    cvP.addEventListener("contextmenu", e => e.preventDefault());
    cvP.addEventListener("pointerdown", ev => {
      if (!info || busy) return; const p = pos(ev), g = geo(); if (!inside(p, g)) return; cvP.setPointerCapture(ev.pointerId);
      if (ev.button === 1 || (ev.button === 0 && ev.shiftKey)) { pan = {x: ev.clientX, y: ev.clientY, cx: V.cx, cd: V.cd}; return; }
      const dep = dAt(p.y, g), x = xAt(p.x, g);
      if (ev.button === 2) { const d = nearDot(p, g); if (d) run(api.remove(d.id)); return; }
      if (ev.button !== 0) return;
      if (o.extraTool && o.extraTool(tool, "down", {depth: dep, x: x, px: p.x, py: p.y, ev: ev})) return;
      if (tool === "void" || tool === "wrap") {
        if (!pend) { pend = {d: dep, x: x}; draw(); return; }
        const a = pend; pend = null; run(api.range(tool, a.d, dep, a.x > info.width / 2 ? "right" : "left")); return;
      }
      const d = nearDot(p, g);
      if (d) { grab = {type: "dot", id: d.id, depth: d.depth, x0: d.x, window: d.window, method: d.method, cur: {x: d.x, depth: d.depth}, moved: false, sx: p.x, sy: p.y}; return; }
      const pt = nearPoint(p, g);
      if (pt) { grab = {type: "pt", depth: pt.depth, x0: pt.x, cur: {x: pt.x, depth: pt.depth}, moved: false, sx: p.x, sy: p.y}; return; }
      run(api.add(Object.assign({depth: dep, x: x}, settings())));
    });
    cvP.addEventListener("pointermove", ev => {
      if (!info) return; const p = pos(ev), g = geo();
      if (pan) { const s = sc(g); V.cx = pan.cx - (ev.clientX - pan.x) / s; V.cd = pan.cd - (ev.clientY - pan.y) / (s * info.ppf); clampView(); syncControls(); later(); return; }
      if (grab) {
        if (!grab.moved && Math.hypot(p.x - grab.sx, p.y - grab.sy) < 3) return;
        grab.moved = true; grab.cur.x = clamp(xAt(p.x, g), 2, info.width - 2);
        if (grab.type === "dot" && grab.method !== "drag") grab.cur.depth = dAt(p.y, g);
        draw(); return;
      }
      if (o.extraTool && o.extraTool(tool, "move", {depth: dAt(p.y, g), x: xAt(p.x, g), px: p.x, py: p.y, ev: ev})) { draw(); return; }
      hover = inside(p, g) ? {d: dAt(p.y, g), x: xAt(p.x, g)} : null;
      const h = q(".cv-hover"), tb = hover && data && (data.text || []).some(t => hover.d >= t[0] && hover.d <= t[1] && hover.x >= t[2] && hover.x <= t[3]);
      h.textContent = hover ? num(hover.d) + " ft · " + num(valueAt(clamp(hover.x, 0, info.width)), 2) + (tb ? " · text" : "") : "";
    });
    cvP.addEventListener("pointerup", ev => {
      if (pan) { pan = null; return; } const p = pos(ev), g = geo();
      if (o.extraTool && o.extraTool(tool, "up", {depth: dAt(p.y, g), x: xAt(p.x, g), px: p.x, py: p.y, ev: ev})) return;
      const G = grab; grab = null; if (!G) return; if (!G.moved) { draw(); return; }
      if (G.type === "dot") run(api.move({id: G.id, depth: G.cur.depth, x: G.cur.x, snap: nextS.snap}));
      else run(api.add({depth: G.depth, x: G.cur.x, method: "drag", window: nextS.window, spacing: nextS.spacing, snap: false}));
    });
    cvP.addEventListener("wheel", ev => {
      if (!info) return; ev.preventDefault(); const p = pos(ev), g = geo(), h = spanD(g);
      if (ev.ctrlKey || ev.metaKey) setZoom(V.z * (ev.deltaY > 0 ? 1 / 1.2 : 1.2), p.x, p.y);
      else if (ev.shiftKey) panBy(Math.sign(ev.deltaY || ev.deltaX) * 0.15 * spanX(), 0); else panBy(Math.sign(ev.deltaX) * 0.0 + (Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? Math.sign(ev.deltaX) * 0.15 * spanX() : 0), Math.abs(ev.deltaX) > Math.abs(ev.deltaY) ? 0 : Math.sign(ev.deltaY) * 0.12 * h);
    }, {passive: false});
    cvS.addEventListener("click", ev => { if (!info) return; const r = cvS.getBoundingClientRect(), span = info.range[1] - info.range[0]; goto(info.range[0] + (ev.clientY - r.top - 4) / (r.height - 8) * span); });
    cvP.addEventListener("pointerleave", () => { hover = null; q(".cv-hover").textContent = ""; });
    function key(ev) {
      if (!info || ev.metaKey || ev.ctrlKey || ev.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target.tagName || "")) return false;
      const k = (ev.key || "").toLowerCase(), g = geo(), sxp = spanX(), h = spanD(g);
      if (o.onKey && o.onKey(k, ev)) return true;
      if (k === "arrowdown") panBy(0, 0.2 * h); else if (k === "arrowup") panBy(0, -0.2 * h); else if (k === "arrowright") panBy(0.2 * sxp, 0); else if (k === "arrowleft") panBy(-0.2 * sxp, 0);
      else if (k === "pagedown") panBy(0, 0.9 * h); else if (k === "pageup") panBy(0, -0.9 * h);
      else if (k === "+" || k === "=") setZoom(V.z * 1.25); else if (k === "-" || k === "_") setZoom(V.z / 1.25);
      else if (k === "escape") { pend = null; grab = null; draw(); } else if (k === "delete" || k === "backspace") { const d = hover && nearDotAt(hover, g); if (d) run(api.remove(d.id)); }
      else return false; ev.preventDefault(); return true;
    }
    function nearDotAt(hv, g) { return nearDot({x: sx(hv.x, g), y: sy(hv.d, g)}, g); }
    document.addEventListener("keydown", key);
    const ro = new ResizeObserver(() => { if (info && host.offsetParent) { clampView(); draw(); loadData(); loadLayer(true); loadOverview(); } }); ro.observe(host);

    // ---------------------------------------------------------------- the page's calls
    function open(i) {              // a new curve: back to the start, zoomed on the curve
      info = i; data = layer = ov = null; spotI = -1; pend = grab = null; V.z = 1; V.cx = info.width / 2; V.cd = (info.start != null ? info.start : info.range[0]) + spanD(geo()) / 2 * 0.9;
      if (base !== "none" && !info.layers[base]) base = ["nogrid_faint", "straight", "nogrid", "original"].find(k => info.layers[k]) || "none";
      clampView(); buildPanel(); syncControls(); draw(); return Promise.all([loadData(), loadLayer(true), loadOverview()]);
    }
    function update(i) {
      const sameCurve = !!(info && i && info.index === i.index && info.name === i.name && info.width === i.width && info.top === i.top && info.base === i.base && info.ppf === i.ppf && JSON.stringify(info.layers) === JSON.stringify(i.layers));
      info = i; syncControls(); draw(); return Promise.all([loadData(), loadLayer(!sameCurve), loadOverview()]);
    }
    return {destroy: () => { document.removeEventListener("keydown", key); ro.disconnect(); if (lastUrl) { URL.revokeObjectURL(lastUrl); lastUrl = null; } }, open: open, update: update, goto: goto, nextSpot: nextSpot, setTool: setTool, key: key, redraw: draw, slot: () => q(".cv-slot"),
      get tool() { return tool; }, get base() { return base; }, get zoom() { return V.z; }, setZoom: setZoom, view: () => V};
  }
  function http(base) {        // the calls the view needs, on a curve editor API at base
    const post = (what, body) => Shell.api("POST", base + what, body || {}), edit = body => post("edit", body);
    return {post: post, edit: edit,
      view: p => Shell.api("GET", base + "view?top=" + p.top + "&bottom=" + p.bottom + "&px=" + p.px + "&spacing=" + p.spacing),
      overview: px => Shell.api("GET", base + "overview?px=" + px),
      layerUrl: (k, t, b, w, h) => base + "layer?kind=" + k + "&top=" + t + "&bottom=" + b + "&w=" + w + "&h=" + h,
      add: b => edit({tool: "dot", depth: b.depth, x: b.x, method: b.method, window: b.window, spacing: b.spacing, snap: b.snap}),
      move: b => edit({tool: "move", id: b.id, depth: b.depth, x: b.x, snap: b.snap}),
      remove: id => edit({tool: "remove", id: id}),
      range: (kind, d0, d1, side) => edit({tool: kind, depth: d0, depth_end: d1, side: side})};
  }
  return {create: create, http: http};
})();
