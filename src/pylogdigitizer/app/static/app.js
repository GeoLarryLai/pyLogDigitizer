// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// the scan is always world item 0; the highlight overlay is item 1 with the same size
const BASE = () => viewer.world.getItemAt(0);
// pyLogDigitizer app: seven tabs (Open / Project · Prepare · Tracks & depth · Curves & scales · Trace · Trace & fix · Check & save).
// Viewer coordinates = sheet pixels. Every curve has its own working image and session on the server;
// the selected curve's session answers the editor API (/core/api/sessions/..). Long tasks are app jobs
// (/app/api/..) with n / N progress. Files are written only in Check and save.
"use strict";
const {$, api, runJob, toast} = Shell;
const TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const STEPS = [{id: "open", title: "Open / Project"}, {id: "prepare", title: "Prepare"}, {id: "tracks", title: "Tracks & depth"},
  {id: "curves", title: "Curves & scales"}, {id: "trace", title: "Trace"}, {id: "fix", title: "Fix"}, {id: "save", title: "Check & save"}];
const SAVE_I = STEPS.length - 1;
let HW = [];
let FXCV = null, FXAPI = null;      // the shared curve view of Trace & fix
let INFO = null, SID = null, ST = null, LAY = null, OV = null, HDR = null, viewer = null, mode = "pan", pts = [], STEP = "open";
let LBL = [], LBLsel = new Set(), CURV = null, TR = null, GRID = null, HLITEM = null, NGITEM = null, USER_VIEW = false;
let SG = null, SGSEL = null, SGDRAG = null, MODELS = null;   // 0.5.0: straighten guides (Open scan), segmenter models
let CVIEW = "curves", HLN = null, LOGS = null, LOGSEL = null, LASSTEP = "0.5";   // Curves view, header lines, Check and save plot, typed LAS step (kept across re-renders)
const GREY = () => ["tracks", "curves", "trace", "fix"].includes(STEP);              // working tabs show the scan in greyscale
const LAYERS = {scan: true, hl: false, grid: true, traces: true, nogrid: false, anchors: false};
const ANCHOR_LABEL = "curve anchors";   // working name for the high-confidence pieces that guide the trace
const fmt = (v, d = 1) => v == null || !isFinite(v) ? "–" : (+v).toFixed(d);
const E = p => `/core/api/sessions/${SID}${p}`, A = p => `/app/api/${SID}${p}`;
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const off = f => f && !f.ok ? `disabled title="${esc(f.short_hint || "Needs onnxruntime + rapidocr")}"` : "";
const active = () => (CURV?.curves || []).find(c => c.id === CURV.active);

// ------------------------------------------------------------------ state + viewer + layers
async function refresh(over = true) {
  ST = await api("GET", A("/state")); $("undoBtn").disabled = !ST.undo.length;
  $("undoBtn").title = ST.undo.length ? `Undo: ${ST.undo[ST.undo.length - 1]} (Z)` : "nothing to undo";
  const rd = ST.redo || []; $("redoBtn").disabled = !rd.length; $("redoBtn").title = rd.length ? `Redo: ${rd[rd.length - 1]} (Y)` : "nothing to redo";
  $("doc").textContent = `${ST.well} · ${ST.scan_name || ST.scan.split("/").pop()} · ${ST.n_curves} curve(s)` + (ST.depth_top_base ? ` · ${fmt(ST.depth_top_base[0], 0)}–${fmt(ST.depth_top_base[1], 0)} ft` : "");
  if (over) { OV = await api("GET", E("/overlay")); TR = await api("GET", A("/traces")); draw(); }
}
async function loadCurves() { CURV = await api("GET", A("/curves")); renderCurvePanel(); }
function openViewer() {
  if (viewer) viewer.destroy(); $("empty").hidden = true; HLITEM = null; NGITEM = null; USER_VIEW = false;
  viewer = OpenSeadragon({id: "viewer", tileSources: E("/image.dzi"), showNavigationControl: false, prefixUrl: "",
    gestureSettingsMouse: {clickToZoom: false, dblClickToZoom: true}, maxZoomPixelRatio: 4, minZoomImageRatio: 0.3, visibilityRatio: 0.2});
  viewer.addHandler("canvas-click", onClick); viewer.addHandler("canvas-press", onPress); viewer.addHandler("canvas-drag", onDrag); viewer.addHandler("canvas-release", onRelease);
  viewer.addHandler("canvas-scroll", () => { USER_VIEW = true; });
  viewer.addHandler("canvas-double-click", () => { USER_VIEW = true; });
  for (const ev of ["update-viewport", "animation", "animation-finish", "resize", "tile-drawn"]) viewer.addHandler(ev, drawSoon);
  $("layers").hidden = false;
  $("logPane").onwheel = ev => { ev.preventDefault(); const b = viewer.viewport.getBounds(); viewer.viewport.panBy(new OpenSeadragon.Point(0, ev.deltaY / $("logPane").clientHeight * b.height)); };
  return new Promise(r => viewer.addOnceHandler("open", () => { applyLayers(); loadHighlight(); focusStep(); r(); }));
}
function loadHighlight() {                 // highlight layer: the selected curve's own ink, as a tiled overlay
  if (!viewer || !CURV) return;
  if (HLITEM) { viewer.world.removeItem(HLITEM); HLITEM = null; }
  viewer.addTiledImage({tileSource: A(`/highlight/${CURV.active}.dzi`), opacity: LAYERS.hl ? 1 : 0, success: ev => { HLITEM = ev.item; applyLayers(); }});
}
function loadNoGrid() {                 // grid-removed layer: the scan after printed-grid removal
  if (!viewer || !ST?.grid_removed_available) return;
  if (NGITEM) { try { viewer.world.removeItem(NGITEM); } catch (e) {} NGITEM = null; }
  viewer.addTiledImage({tileSource: A("/grid_removed.dzi"), opacity: LAYERS.nogrid ? 1 : 0,
    success: ev => { NGITEM = ev.item; applyLayers(); }});
}
function applyLayers() {   // every layer state looks different: scan full, washed under the grid, dimmed under the highlight
  for (const [k, id] of [["scan", "lyScan"], ["hl", "lyHl"], ["grid", "lyGrid"], ["traces", "lyTr"], ["nogrid", "lyNg"], ["anchors", "lyAn"]]) if ($(id)) $(id).checked = LAYERS[k];
  if ($("lyAnTxt")) $("lyAnTxt").textContent = ANCHOR_LABEL;
  if ($("lyNgLab")) $("lyNgLab").hidden = !ST?.grid_removed_available;
  const base = viewer?.world.getItemAt(0), save = STEP === "save";
  if (NGITEM) NGITEM.setOpacity(LAYERS.nogrid && !save ? 1 : 0);
  if (base) base.setOpacity(save ? 1 : LAYERS.nogrid ? 0 : !LAYERS.scan ? 0 : LAYERS.hl ? 0.3 : LAYERS.grid ? 0.8 : 1);
  if (HLITEM) HLITEM.setOpacity(LAYERS.hl && !save ? 1 : 0);
  const m = $("main"); for (const k of Object.keys(LAYERS)) m.classList.toggle("ly-" + k, !!LAYERS[k]);
  const parts = [LAYERS.nogrid && "grid removed + faint grid",
    !LAYERS.nogrid && LAYERS.scan && (LAYERS.hl ? "scan dimmed" : GREY() ? "scan in greyscale" : "scan in its own colours"),
    LAYERS.hl && "selected curve ink (dark)", LAYERS.grid && "tracks and grid (teal)", LAYERS.traces && "traced curves (colour)", LAYERS.anchors && ANCHOR_LABEL + " (yellow bands)"].filter(Boolean);
  draw();
}
for (const [k, id] of [["scan", "lyScan"], ["hl", "lyHl"], ["grid", "lyGrid"], ["traces", "lyTr"], ["anchors", "lyAn"]]) if ($(id)) $(id).onchange = () => { LAYERS[k] = $(id).checked; applyLayers(); };
if ($("lyNg")) $("lyNg").onchange = () => {
  LAYERS.nogrid = $("lyNg").checked;
  applyLayers();
  if (LAYERS.nogrid && !NGITEM) loadNoGrid();
};
function fitRows(r0, r1, x0 = 0, x1 = ST.width) {
  USER_VIEW = true;   // an explicit zoom is kept when the tab changes (do not jump back to the header)
  if (viewer && BASE()) viewer.viewport.fitBounds(BASE().imageToViewportRectangle(x0, r0, x1 - x0, Math.max(50, r1 - r0)), true);
}
function focusStep() {
  if (!viewer || !ST) return;
  const sec = ST.section, w = ST.width;
  if (STEP === "open") viewer.viewport.goHome(true);
  else if (STEP === "tracks" && LAY?.labels?.length) { const r = LAY.labels[0][0]; fitRows(Math.max(0, r - 0.9 * w), r + 0.9 * w); }
  else if (STEP === "curves" && CVIEW === "header" && HLN?.strip?.[1]) fitRows(0, HLN.strip[1] * 2.7);
  else if (STEP === "curves" && sec) fitRows(Math.max(0, sec.rows[0] - 0.25 * w), sec.rows[0] + 0.9 * w);
  else if (STEP === "save" && sec) fitRows(sec.rows[0] - 0.12 * w, sec.rows[0] + 1.6 * w);
  else if (sec) fitRows(sec.rows[0], sec.rows[0] + 1.3 * w);
  else viewer.viewport.goHome(true);
}
let _drawReq = 0;
function drawSoon() { if (!_drawReq) _drawReq = requestAnimationFrame(() => { _drawReq = 0; draw(); }); }
function poly(c, P, pts, vis) { c.beginPath(); let f = true; for (const [r, x] of pts) { if (!vis(r) || x == null || !Number.isFinite(+x)) { f = true; continue; } const p = P(x, r); f ? c.moveTo(p.x, p.y) : c.lineTo(p.x, p.y); f = false; } c.stroke(); }
function drawLines(c, P, t, vis) {         // a traced curve as drawn: its ink path pieces (backup scale dashed), else the row values
  if (!t.path || !t.path.length) { poly(c, P, t.trace, vis); return; }
  for (const ln of t.path) { c.setLineDash(ln.backup ? [6, 4] : []); poly(c, P, ln.pts, vis); }
  c.setLineDash([]);
}
function draw() {
  const cv = $("ov"), c = cv.getContext("2d"); cv.width = cv.clientWidth; cv.height = cv.clientHeight; c.clearRect(0, 0, cv.width, cv.height);
  if (!viewer || !viewer.world.getItemAt(0) || !ST) return;
  const P = (x, y) => BASE().imageToViewerElementCoordinates(new OpenSeadragon.Point(x, y));
  const top = BASE().viewerElementToImageCoordinates(new OpenSeadragon.Point(0, 0)).y;
  const bot = BASE().viewerElementToImageCoordinates(new OpenSeadragon.Point(0, cv.height)).y;
  const vis = r => r > top - 200 && r < bot + 200;
  if (SGSTAGE) { drawStageOverlay(c, P, cv); return; }
  if (STEP === "open" && (ST.depth_sections || []).length > 1) {        // log sections: numbered bands to click
    ST.depth_sections.forEach((d, i) => { const a = P(0, d.row0), b = P(ST.width, d.row1), cur = ST.depth_section === d.index;
      c.fillStyle = cur ? "rgba(37,99,235,.22)" : `${TAB10[i % 10]}33`; c.fillRect(a.x, a.y, b.x - a.x, b.y - a.y);
      c.strokeStyle = cur ? "#2563eb" : TAB10[i % 10]; c.lineWidth = cur ? 3 : 2; c.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y);
      c.font = "bold 16px -apple-system,sans-serif"; c.fillStyle = c.strokeStyle; c.fillText(`Section ${i + 1}: ${fmt(d.top, 0)}–${fmt(d.base, 0)} ft`, a.x + 8, Math.max(a.y, 0) + 20); });
  }
  if (STEP === "prepare" && SG?.nodes && !SG.applied) drawGuides(c, P);
  if (STEP === "save") { drawLogs(); return; }                           // Check and save: the scan as printed, logs on the right
  const hdrView = STEP === "curves" && CVIEW === "header";
  if (hdrView) { drawHeaderView(c, P, cv); return; }
  if (LAYERS.nogrid && !LAYERS.grid && GRID?.available) {               // grid removed + faint grid
    c.strokeStyle = "rgba(13,148,136,.22)"; c.lineWidth = 1;
    for (const xs of Object.values(GRID.v)) for (const x of xs) { const a = P(x, Math.max(top, 0)), b = P(x, bot); c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); }
    GRID.h.forEach(r => { if (!vis(r)) return; const a = P(GRID.tracks[0]?.left ?? 0, r), b = P(GRID.tracks[GRID.tracks.length - 1]?.right ?? ST.width, r);
      c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); });
  }
  if (LAYERS.grid) {                                                     // grid / tracks layer (teal)
    if (GRID?.available) {
      c.strokeStyle = "rgba(13,148,136,.5)"; c.lineWidth = 1;
      for (const xs of Object.values(GRID.v)) for (const x of xs) { const a = P(x, Math.max(top, 0)), b = P(x, bot); c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); }
      const step = Math.max(1, Math.ceil(GRID.h.length / 400 * (bot - top) / ST.height));
      GRID.h.forEach((r, i) => { if (!vis(r) || i % step) return; const a = P(GRID.tracks[0]?.left ?? 0, r), b = P(GRID.tracks[GRID.tracks.length - 1]?.right ?? ST.width, r);
        c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke(); });
    }
    if (LAY?.available) { c.lineWidth = 3; Object.values(LAY.edges).forEach(pl => { c.strokeStyle = "rgba(15,118,110,.95)"; poly(c, P, pl, vis); }); }
    (GRID?.tracks || []).forEach(t => { const a = P((t.left + t.right) / 2, 0), w = 64;   // track names on a teal tab at the top
      c.fillStyle = "rgba(15,118,110,.92)"; c.fillRect(a.x - w / 2, 40, w, 18); c.fillStyle = "#fff"; c.font = "bold 11px -apple-system,sans-serif";
      c.textAlign = "center"; c.fillText(t.name, a.x, 53); c.textAlign = "left"; });
    if (LAY?.available) { c.font = "12px -apple-system,sans-serif";
      LBL.forEach((l, i) => { if (!vis(l.row)) return; const dx = (GRID?.tracks || []).length > 1 ? (GRID.tracks[0].right + GRID.tracks[1].left) / 2 : ST.width / 2;
        const a = P(dx - 60, l.row), b = P(dx + 60, l.row);
        c.strokeStyle = LBLsel.has(i) ? "#2563eb" : "#d62728"; c.lineWidth = 3; c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
        if (STEP === "tracks") { c.fillStyle = l.value == null ? "#d97706" : "#b91c1c"; c.font = "bold 13px -apple-system,sans-serif"; c.fillText(l.value == null ? "?" : l.value + " ft", b.x + 6, b.y + 4); } });
    }
  }
  if (STEP === "curves" && HDR && LAYERS.grid) drawWords(c, P);
  if (LAYERS.anchors && TR) {                                             // curve anchors: rows on the curve's own ink that guide the path
    c.save(); c.lineCap = "round"; c.lineJoin = "round";                  // yellow highlighter bands with a dark rim, under the traces,
    for (const [w, col] of [[18, "rgba(30,41,59,.55)"], [14, "rgba(253,224,71,.92)"]]) {   // readable on any scan and next to any curve colour
      c.lineWidth = w; c.strokeStyle = col; for (const t of TR.traces) for (const a of (t.anchors || [])) poly(c, P, a, vis); }
    c.restore();
  }
  if (LAYERS.traces && TR) {                                              // traced curves layer: every curve in its colour
    const hl = LAYERS.hl;                                                   // with the dark ink highlight on, other traces step back
    for (const t of TR.traces) { const act = t.id === TR.active, lw = act ? (hl ? 1.8 : 3) : 2.2;
      if (!hl) { c.save(); c.strokeStyle = "rgba(255,255,255,.9)"; c.lineWidth = lw + 3; drawLines(c, P, t, vis); c.restore(); }   // halo on the grey scan
      c.strokeStyle = t.color; c.globalAlpha = act ? 1 : (hl ? 0.18 : 0.95); c.lineWidth = lw; drawLines(c, P, t, vis); }
    c.globalAlpha = 1;
  }
  if (STEP === "trace" && OV) drawCandidates(c, P, vis);
  c.strokeStyle = "#2563eb"; c.lineWidth = 2; for (const q of pts) { const p = P(q[1], q[0]); c.strokeRect(p.x - 5, p.y - 5, 10, 10); }
}
function drawHeaderView(c, P, cv) {      // Curves > Header & scales: body covered, header lines boxed, confidence bars
  if (!HLN?.strip?.[1]) return;
  const yb = Math.max(0, P(0, HLN.strip[1] + 6).y);
  c.fillStyle = "rgba(30,41,59,.66)"; c.fillRect(0, yb, cv.width, cv.height - yb);
  for (const L of HLN.lines) { const a = P(L.x0 - 4, L.y0 - 3), b = P(L.x1 + 4, L.y1 + 3), cu = (CURV?.curves || []).find(x => x.id === L.curve);
    if (cu) { c.globalAlpha = 0.14; c.fillStyle = cu.color; c.fillRect(a.x, a.y, b.x - a.x, b.y - a.y); c.globalAlpha = 1; c.strokeStyle = cu.color; c.lineWidth = 2.5; }
    else { c.strokeStyle = "rgba(100,116,139,.8)"; c.lineWidth = 1; c.setLineDash([4, 3]); }
    c.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y); c.setLineDash([]);
    c.fillStyle = L.conf >= 90 ? "#16a34a" : L.conf >= 70 ? "#d97706" : "#dc2626"; c.fillRect(a.x, b.y + 1, (b.x - a.x) * Math.max(0.05, L.conf / 100), 3); }
  drawWords(c, P); placePops(P, yb);
  const m = $("main").getBoundingClientRect();
  document.querySelectorAll("#scalePops .pop").forEach(el => { const L = HLN.lines.find(q => q.curve === el.dataset.id); if (!L) return;
    const a = P((L.x0 + L.x1) / 2, L.y1 + 4), r = el.getBoundingClientRect();
    c.strokeStyle = el.dataset.color; c.lineWidth = 2; c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(r.left - m.left + r.width / 2, r.top - m.top); c.stroke(); });
}
function placePops(P, yb) {               // scale pop-ups under their header lines, spread so they never overlap
  const els = [...document.querySelectorAll("#scalePops .pop")], W = $("main").clientWidth; let right = 8;
  els.map(el => { const L = HLN.lines.find(q => q.curve === el.dataset.id); return [L ? P((L.x0 + L.x1) / 2, 0).x : 0, el]; })
    .sort((a, b) => a[0] - b[0]).forEach(([x, el]) => { const w = el.offsetWidth || 230, l = Math.min(Math.max(right, x - w / 2), W - w - 8);
      el.style.left = l + "px"; el.style.top = Math.min(yb + 26, $("main").clientHeight - el.offsetHeight - 8) + "px"; right = l + w + 12; });
}
function drawLogs() {                     // Check and save: every chosen log in its track, row for row with the scan on the left
  const pane = $("logPane"); if (pane.hidden || !LOGS || !viewer || !BASE()) return;
  const cv = $("logCv"), c = cv.getContext("2d"); cv.width = cv.clientWidth; cv.height = cv.clientHeight; c.clearRect(0, 0, cv.width, cv.height);
  // viewer-element y, shifted by the gap between the two boxes' tops (borders / padding), so rows line up exactly
  const dy = viewer.element.getBoundingClientRect().top - cv.getBoundingClientRect().top;
  const Y = r => BASE().imageToViewerElementCoordinates(new OpenSeadragon.Point(0, r)).y + dy;
  const tr = LOGS.tracks.length ? LOGS.tracks : [{name: null, left: 0, right: LOGS.width}], sel = LOGS.curves.filter(q => LOGSEL.has(q.id));
  const x0 = Math.min(...tr.map(t => t.left)), x1 = Math.max(...tr.map(t => t.right)), ml = 50, mr = 10, X = v => ml + (v - x0) / (x1 - x0) * (cv.width - ml - mr);
  const nmax = Math.max(1, ...tr.map(t => sel.filter(q => q.track === t.name).length)), HD = 8 + 15 * nmax;
  const ln = (a, b, p, q) => { c.beginPath(); c.moveTo(a, b); c.lineTo(p, q); c.stroke(); };
  c.font = "11px -apple-system,sans-serif"; c.textAlign = "right";
  for (const [d, r, major] of LOGS.ticks) { const y = Y(r); if (y < HD || y > cv.height) continue;
    c.strokeStyle = major ? "#94a3b8" : "#e2e8f0"; c.lineWidth = major ? 1 : 0.6; ln(ml, y, cv.width - mr, y);
    if (major) { c.fillStyle = "#334155"; c.fillText(String(d), ml - 6, y + 4); } }
  c.strokeStyle = "#475569"; c.lineWidth = 1; tr.forEach(t => { ln(X(t.left), HD, X(t.left), cv.height); ln(X(t.right), HD, X(t.right), cv.height); });
  for (const q of sel) { const t = tr.find(t => t.name === q.track) || tr[0]; let pen = false;
    c.strokeStyle = q.color; c.lineWidth = 1.4; c.beginPath();
    for (let i = 0; i < q.row.length; i++) { const f = q.frac[i], y = Y(q.row[i]);
      if (f == null || f < -0.01 || f > 1.01 || y < HD || y > cv.height) { pen = false; continue; }
      const x = X(t.left + f * (t.right - t.left)); pen ? c.lineTo(x, y) : c.moveTo(x, y); pen = true; }
    c.stroke(); }
  c.fillStyle = "#fff"; c.fillRect(0, 0, cv.width, HD); c.strokeStyle = "#cbd5e1"; ln(0, HD, cv.width, HD);
  tr.forEach(t => sel.filter(q => q.track === t.name).forEach((q, i) => { const y = 15 + 15 * i, a = X(t.left), b = X(t.right);
    c.fillStyle = q.color; c.font = "bold 11px -apple-system,sans-serif"; c.textAlign = "center"; c.fillText(q.name, (a + b) / 2, y);
    c.font = "10px -apple-system,sans-serif"; c.textAlign = "left"; c.fillText(String(q.left), a + 3, y); c.textAlign = "right"; c.fillText(String(q.right), b - 3, y); }));
  c.textAlign = "left";
}
function drawGuides(c, P) {               // straighten guides: rows follow depth lines, columns follow track lines
  const N = SG.nodes.map((row, i) => row.map(([x, y], j) => SGDRAG && SGDRAG.i === i && SGDRAG.j === j ? P(SGDRAG.x, SGDRAG.y) : P(x, y)));
  c.strokeStyle = "rgba(16,140,230,.9)"; c.lineWidth = 2;
  const line = pts => { c.beginPath(); pts.forEach((p, k) => k ? c.lineTo(p.x, p.y) : c.moveTo(p.x, p.y)); c.stroke(); };
  N.forEach(line); N[0].forEach((_, j) => line(N.map(r => r[j])));
  N.forEach((row, i) => row.forEach((p, j) => { const sel = SGSEL && SGSEL.i === i && SGSEL.j === j;
    c.fillStyle = sel ? "#2563eb" : "#e6501a"; c.beginPath(); c.arc(p.x, p.y, sel ? 8 : 6, 0, 7); c.fill(); c.strokeStyle = "#fff"; c.lineWidth = 2; c.stroke(); }));
}
function sgNear(ev) {                     // nearest guide node to the mouse (within 14 screen px)
  if (!SG?.nodes) return null; const ip = imgPt(ev), z = BASE().viewportToImageZoom(viewer.viewport.getZoom(true)), tol = 14 / z;
  let best = null; SG.nodes.forEach((row, i) => row.forEach(([x, y], j) => { const d = Math.hypot(x - ip.x, y - ip.y); if (d < tol && (!best || d < best.d)) best = {i, j, d}; }));
  return best;
}
function drawWords(c, P) {
  if (mode !== "word") return; c.lineWidth = 1.5;
  HW.forEach(w => { const a = P(w.x0, w.y0), b = P(w.x1, w.y1);
    c.strokeStyle = w.corrected ? "#16a34a" : (w.conf < 60 ? "#d97706" : "rgba(37,99,235,.7)"); c.strokeRect(a.x, a.y, b.x - a.x, b.y - a.y); });
}
const CAND_COL = ["#d62728", "#2563eb", "#16a34a", "#9333ea"];
function drawCandidates(c, P, vis) {         // the other lines the tracer found, dashed
  for (const cd of (OV.candidates || [])) { if (cd.picked) continue;
    c.strokeStyle = CAND_COL[cd.index % CAND_COL.length]; c.globalAlpha = 0.7; c.lineWidth = 2; c.setLineDash([7, 5]); poly(c, P, cd.trace, vis); c.setLineDash([]); c.globalAlpha = 1; }
}
window.addEventListener("resize", draw);

// ------------------------------------------------------------------ clicks + keys
function inlinePrompt(ev, {label, value = "", placeholder = "", type = "text"}) {
  return new Promise(resolve => {
    document.querySelectorAll(".inline-pop").forEach(el => el.remove());
    const pop = document.createElement("div"); pop.className = "inline-pop";
    const oe = ev?.originalEvent || {};
    const px = Math.min(window.innerWidth - 280, Math.max(12, (oe.clientX || 260) + 10));
    const py = Math.min(window.innerHeight - 130, Math.max(52, (oe.clientY || 140) + 10));
    pop.style.left = px + "px"; pop.style.top = py + "px";
    pop.innerHTML = `<label>${esc(label)}</label><input type="${type}" value="${esc(value)}" placeholder="${esc(placeholder)}"><div class="pop-btns"><button type="button" class="p-cancel">Cancel</button><button type="button" class="primary p-ok">OK</button></div>`;
    document.body.appendChild(pop);
    const inp = pop.querySelector("input"); inp.focus(); inp.select();
    const done = val => { pop.remove(); resolve(val); };
    pop.querySelector(".p-ok").onclick = () => done(inp.value);
    pop.querySelector(".p-cancel").onclick = () => done(null);
    inp.onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); done(inp.value); } else if (e.key === "Escape") { e.preventDefault(); done(null); } };
  });
}
async function onClick(ev) {
  if (!ev.quick || mode === "pan") return; ev.preventDefaultAction = true;
  const ip = BASE().viewerElementToImageCoordinates(ev.position), row = ip.y, x = ip.x;
  try {
    if (mode === "word") { const w = HW.find(w => row >= w.y0 - 3 && row <= w.y1 + 3 && x >= w.x0 - 3 && x <= w.x1 + 3); if (!w) return;
      const t = await inlinePrompt(ev, {label: `OCR "${w.ocr_text || w.text}" (${Math.round(w.conf)}%) · empty deletes`, value: w.text}); if (t === null || t === w.text) return;
      HDR = Object.assign(HDR || {}, await api("POST", A("/header/words"), {track: w.track, edits: [{i: w.i, text: t}]}));
      HW = (await api("GET", A("/header/words"))).words; draw(); return; }
    if (mode === "sgnode") { if (Date.now() - (SGDRAG?.t || 0) < 300) return; SGDRAG = null; const oe = ev.originalEvent || {};
      if (oe.shiftKey) await sgEdit({op: "add_row", x, y: row}); else if (oe.altKey) await sgEdit({op: "add_col", x, y: row});
      else { const n = sgNear(ev); SGSEL = n ? {i: n.i, j: n.j} : null; renderSG(); draw(); } return; }
    if (mode === "box") { pts.push([row, x]); draw(); if (pts.length < 2) return; const [a, b] = pts; pts = []; setMode("pan");
      await runJob(A("/section"), {box: [a[1], b[1]], rows: [Math.min(a[0], b[0]), Math.max(a[0], b[0])]}, "section from box"); await refresh(); render(false); return; }
    else if (mode === "dsec") { const d = (ST.depth_sections || []).find(d => row >= d.row0 && row <= d.row1);
      if (d) await chooseSection(d.index); return; }
    else if (mode === "sample") { const r = await api("POST", A("/color/sample"), {row, x});
      const name = await inlinePrompt(ev, {label: `RGB ${r.rgb.join(", ")} · colour name`, value: "custom"}); if (!name) return;
      PAL.palette[name.trim()] = r.rgb; await api("POST", A("/color"), {palette: PAL.palette}); renderPalette(); return; }
    else if (mode === "label") { const v = await inlinePrompt(ev, {label: `Depth (ft) at row ${row.toFixed(0)}`, type: "number", placeholder: "e.g. 4200"});
      if (v === null || v === "" || !isFinite(+v)) return; LBL.push({row, ocr: null, value: +v, added: true}); LBL.sort((a, b) => a.row - b.row); dirty(true); renderLabels(); draw(); return; }
    await refresh();
  } catch (e) { console.warn(e); }
}
const imgPt = ev => BASE().viewerElementToImageCoordinates(ev.position);
function onPress(ev) {
  if (mode === "sgnode") { const n = sgNear(ev); if (n) { const ip = imgPt(ev); SGDRAG = {i: n.i, j: n.j, x: ip.x, y: ip.y, moved: false}; SGSEL = {i: n.i, j: n.j}; viewer.setMouseNavEnabled(false); ev.preventDefaultAction = true; } }
}
function onDrag(ev) {
  if (mode === "pan") USER_VIEW = true;
  if (mode === "sgnode" && SGDRAG) { const ip = imgPt(ev); Object.assign(SGDRAG, {x: ip.x, y: ip.y, moved: true}); ev.preventDefaultAction = true; drawSoon(); }
}
async function onRelease() {
  if (mode === "sgnode" && SGDRAG) { const d = SGDRAG; viewer.setMouseNavEnabled(true);
    if (d.moved) { try { await sgEdit({op: "move", i: d.i, j: d.j, x: d.x, y: d.y}); } catch (e) {} } SGDRAG = d.moved ? {t: Date.now()} : null; if (!d.moved) draw(); }
}
function setMode(m) { mode = m; pts = []; document.querySelectorAll("button.tool").forEach(b => b.classList.toggle("active", b.dataset.mode === m));
  if (viewer) viewer.setMouseNavEnabled(true); draw(); }
document.addEventListener("keydown", e => {
  if (FXCV || ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase(), b = document.querySelector(`button.tool[data-key="${k}"]`);
  if (k === "escape") setMode("pan");
  else if (k === "z" && !e.metaKey && !e.ctrlKey) undo(); else if (k === "y" && !e.metaKey && !e.ctrlKey) redo(); else if (b && !b.disabled) b.click();
  else if ((k === "delete" || k === "backspace") && STEP === "tracks") delLabels();
});
async function undo() { if (FXCV) return fxHist("undo"); if (!SID || !ST?.undo.length) return; const r = await api("POST", A("/undo")); toast("undone: " + r.undone); await afterUndo(); }
async function redo() { if (FXCV) return fxHist("redo"); if (!SID || !(ST?.redo || []).length) return; const r = await api("POST", A("/redo")); toast("redone: " + r.redone); await afterUndo(); }
async function afterUndo() { await loadCurves(); if (STEP === "tracks") await loadLabels(); await refresh(); loadHighlight(); render(false); }
async function clearFixes() { if (FXCV && confirm("Clear all edits on this curve? Undo restores them.")) { await fxHist("clear"); toast("Curve edits cleared · press Z to undo"); } }
async function resetCurve() { if (FXCV && confirm("Reset this curve to its automatic trace? Undo restores edits.")) { await fxHist("clear"); toast("Curve reset · press Z to undo"); } }
$("undoBtn").onclick = undo; $("redoBtn").onclick = redo; $("clearBtn").onclick = clearFixes; if ($("resetCurveBtn")) $("resetCurveBtn").onclick = resetCurve;
const dirty = on => $("dirty").innerHTML = on ? '<span class="warnc">● not applied</span>' : "";
const tool = (m, key, label, dis) => `<button class="tool" data-mode="${m}" data-key="${key}" ${dis || ""}>${label} <span class="kbd">${key.toUpperCase()}</span></button>`;
function bindTools() { document.querySelectorAll("button.tool").forEach(b => b.onclick = () => setMode(mode === b.dataset.mode ? "pan" : b.dataset.mode)); }

// ------------------------------------------------------------------ SVG figures
function chart(o) {   // o: {w,h,title,xlabel,ylabel,invertY,series:[{pts:[[x,y]],color,dots,dash}],xr,yr}
  const W = o.w || 360, H = o.h || 220, m = {l: 46, r: 10, t: 8, b: 30}; const all = o.series.flatMap(s => s.pts).filter(p => isFinite(p[0]) && isFinite(p[1]));
  if (!all.length) return `<p class="note">no data</p>`;
  const ext = i => { let lo = Math.min(...all.map(p => p[i])), hi = Math.max(...all.map(p => p[i])); if (hi === lo) { lo -= 1; hi += 1; } return [lo, hi]; };
  const [x0, x1] = o.xr || ext(0), [y0, y1] = o.yr || ext(1);
  const X = v => m.l + (v - x0) / (x1 - x0) * (W - m.l - m.r), Y = v => o.invertY ? m.t + (v - y0) / (y1 - y0) * (H - m.t - m.b) : H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const tick = (lo, hi) => { const s = Math.pow(10, Math.floor(Math.log10((hi - lo) / 4))), st = [1, 2, 5, 10].map(k => k * s).find(k => (hi - lo) / k <= 6); const r = []; for (let v = Math.ceil(lo / st) * st; v <= hi; v += st) r.push(+v.toPrecision(10)); return r; };
  let g = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><rect x="${m.l}" y="${m.t}" width="${W - m.l - m.r}" height="${H - m.t - m.b}" fill="none" stroke="#bbb"/>`;
  tick(x0, x1).forEach(v => g += `<line x1="${X(v)}" x2="${X(v)}" y1="${H - m.b}" y2="${H - m.b + 4}" stroke="#888"/><text x="${X(v)}" y="${H - m.b + 15}" text-anchor="middle">${v}</text>`);
  tick(y0, y1).forEach(v => g += `<line x1="${m.l - 4}" x2="${m.l}" y1="${Y(v)}" y2="${Y(v)}" stroke="#888"/><text x="${m.l - 6}" y="${Y(v) + 3}" text-anchor="end">${v}</text>`);
  for (const s of o.series) {
    const p = s.pts.filter(q => isFinite(q[0]) && isFinite(q[1]));
    if (s.dots) g += p.map(q => `<circle cx="${X(q[0]).toFixed(1)}" cy="${Y(q[1]).toFixed(1)}" r="${s.r || 1.6}" fill="${s.color}" fill-opacity="${s.alpha || 0.6}"/>`).join("");
    else { let d = "", pen = false; s.pts.forEach(q => { if (!isFinite(q[0]) || !isFinite(q[1])) { pen = false; return; } d += (pen ? "L" : "M") + X(q[0]).toFixed(1) + " " + Y(q[1]).toFixed(1); pen = true; });
      g += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.lw || 0.9}" ${s.dash ? 'stroke-dasharray="5 3"' : ""} opacity="${s.alpha || 1}"/>`; }
  }
  g += `<text x="${(W + m.l) / 2}" y="${H - 2}" text-anchor="middle">${esc(o.xlabel || "")}</text><text transform="translate(11 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">${esc(o.ylabel || "")}</text></svg>`;
  return (o.title ? `<div class="ttl">${esc(o.title)}</div>` : "") + g;
}
function fig(html, small) { $("fig").classList.remove("sg", "sgstage"); $("fig").innerHTML = html; $("fig").hidden = !html; $("fig").classList.toggle("small", !!small); }

// ------------------------------------------------------------------ tabs
const R = {};
async function render(refit = true) { if (FXCV && STEP !== "fix") await leaveFix(); const st = STEPS.findIndex(s => s.id === STEP); setMode("pan"); dirty(false); fig("");
  if (STEP !== "prepare" && (SGSTAGE || window._stageOpen)) await closeStageView();
  if (SID && STEP !== "open" && STEP !== "prepare") api("POST", A("/drop_stage_cache")).catch(() => {});
  $("clearBtn").disabled = true; $("clearBtn").title = "No edits to clear";
  if ($("resetCurveBtn")) { $("resetCurveBtn").disabled = true; $("resetCurveBtn").title = "No curve edits to reset"; }
  $("stepTitle").textContent = `${st + 1} · ${STEPS[st].title}`; $("mainBtn").disabled = false;
  document.body.dataset.step = $("main").dataset.step = STEP; $("tabBadge").textContent = `${st + 1} · ${STEPS[st].title}`;
  const save = STEP === "save" && !!SID;                   // Check and save: scan left, logs right
  $("main").classList.toggle("split", save); $("logPane").hidden = !save; $("layers").hidden = !viewer || save;
  if (viewer) viewer.forceResize?.();
  $("scalePops").innerHTML = ""; $("curvePanel").hidden = !(SID && STEP === "curves" && CVIEW === "curves");
  try { await R[STEP](); } catch (e) { console.warn(e); } bindTools(); applyLayers(); if (refit && !USER_VIEW) focusStep(); draw(); }
Shell.init({steps: STEPS, onStep: (i, s) => { STEP = s.id; render(); }});
const main = (label, fn) => { $("mainBtn").textContent = label; $("mainBtn").onclick = async () => { $("mainBtn").disabled = true; try { await fn(); } catch (e) { console.warn(e); } finally { $("mainBtn").disabled = false; } }; };
const VEC = () => ST?.input?.used === "vector";
const VNOTE = "vector file: tracing not needed";
function applyInputMode() {           // vector files: the tracing steps do not apply, so they are hidden (not greyed out)
  for (const s of STEPS) if (["prepare", "tracks", "curves", "trace", "fix"].includes(s.id)) { s.hidden = VEC(); if (s.hidden) s.note = VNOTE; }
  if (VEC()) { for (let i = 0; i < SAVE_I; i++) Shell.complete(i, false); } else Shell.reset(1);
}
const next = () => { if (VEC() && STEP === "open") { applyInputMode(); Shell.go(SAVE_I); return; } Shell.complete(Shell.cur); };
const on = (id, fn) => { const b = $(id); if (b) b.onclick = async () => { try { await fn(); } catch (e) { console.warn(e); } }; };
async function upload(file) {
  const r = await fetch("/app/api/upload", {method: "POST", headers: {"X-Filename": encodeURIComponent(file.name)}, body: file});
  const j = await r.json(); if (!r.ok) { toast(j.detail || "upload failed", true); throw new Error(j.detail); } return j.path;
}
async function afterLoad(sid) {
  SID = sid; ST = null; Shell.reset(0); await refresh(false); await loadCurves();
  LAY = await api("GET", A("/layout")); GRID = await api("GET", A("/grid_lines")); await loadLabels(); await openViewer(); await refresh();
  await loadProject().catch(() => {});
  const errs = Object.entries(ST.errors || {}).filter(([k]) => !["depth_section", "color"].includes(k)); const bad = errs.filter(([k]) => !k.endsWith("_note")), notes = errs.filter(([k]) => k.endsWith("_note")); if (bad.length) toast(bad.map(([k, v]) => `${k}: ${v}`).join("\n"), true); else if (notes.length) toast(notes.map(([k, v]) => v).join("\n"));
}

// Straighten (optional, 0.5.0) ---------------------------------------
let SGFIG = false, SGSTAGE = null, SGWIN = "log";
const SG_STAGE_LABEL = {original: "original", grid: "grid found", straightened: "straightened",
  evened: "depth spacing evened", grid_removed: "grid removed"};
async function loadSG() { SG = SID && !VEC() ? await api("GET", A("/straighten")) : null; renderSG();
  if (SGFIG && SG?.has && !SG?.applied) sgFig(true);
  if (SG?.applied && SG?.has) prefetchStages();
  draw(); }
async function sgEdit(body) {
  SG = await api("POST", A("/straighten/edit"), body); if (body.op.startsWith("del")) SGSEL = null;
  renderSG(); draw(); if (SGFIG) sgFig(true);
}
function sgSrc(which) { return A(`/straighten/preview.png?which=${which}&window=${SGWIN}&v=${SG.ver}`); }
function sgDzi(which) { return A(`/straighten/preview/${which}.dzi?v=${SG.ver}`); }
function stageBox(which) {
  const w = (SG && SG.windows) || {};
  if (which === "original" || which === "grid") return w.raw;
  if (which === "straightened") return w.warped;
  return w.evened;
}
function markStageButtons() {
  document.querySelectorAll("#sgStages button").forEach(b => b.classList.toggle("on", b.dataset.stage === SGSTAGE));
  document.querySelectorAll("#sgWin button").forEach(b => b.classList.toggle("on", b.dataset.win === SGWIN));
}
function prefetchStages() {
  if (!SG?.applied || !SID) return;
  for (const w of ["grid", "straightened", "evened", "grid_removed"]) {
    fetch(sgDzi(w)).catch(() => {});
  }
  for (const w of ["grid", "straightened", "evened"]) {
    if (SG.found_lines && SG.found_lines[w]) continue;
    api("GET", A(`/straighten/found_lines?which=${w}`)).then(j => {
      SG.found_lines = SG.found_lines || {}; SG.found_lines[w] = j;
    }).catch(() => {});
  }
}
async function closeStageView() {
  if (!SGSTAGE && !window._stageOpen) return;
  SGSTAGE = window.SGSTAGE = null; window._stageOpen = false;
  fig(""); markStageButtons();
  if (SID && ST) await openViewer();
}
function zoomStage(immediate) {
  if (!viewer || !BASE()) return;
  if (SGWIN !== "log") { viewer.viewport.goHome(!!immediate); return; }
  const w = stageBox(SGSTAGE);
  if (!w) { viewer.viewport.goHome(!!immediate); return; }
  const item = BASE();
  const dim = item.getContentSize ? item.getContentSize() : (item.source && item.source.dimensions);
  const sx = dim ? dim.x / w.W : 1, sy = dim ? dim.y / w.H : 1;
  const rect = item.imageToViewportRectangle(w.c0 * sx, w.r0 * sy, Math.max(8, (w.c1 - w.c0) * sx), Math.max(8, (w.r1 - w.r0) * sy));
  viewer.viewport.fitBounds(rect, !!immediate);
}
async function waitViewport() {
  if (!viewer) return;
  await new Promise(r => {
    let done = false;
    const fin = () => { if (done) return; done = true; viewer.removeHandler("animation-finish", fin); r(); };
    viewer.addOnceHandler("animation-finish", fin);
    setTimeout(fin, 2000);
  });
}
function stageVisible() {
  // How much of the stage image is in view: used so the grid overlay can go
  // sparse on the whole sheet and full when zoomed in. General, no per-scan knobs.
  if (!viewer || !BASE()) return {fracH: 1, fracW: 1, nearHome: true};
  const item = BASE();
  const dim = item.getContentSize ? item.getContentSize() : (item.source && item.source.dimensions);
  if (!dim || !dim.x || !dim.y) return {fracH: 1, fracW: 1, nearHome: true};
  const b = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
  const fracH = Math.min(1, (b.height || 0) / dim.y);
  const fracW = Math.min(1, (b.width || 0) / dim.x);
  return {fracH, fracW, nearHome: fracH >= 0.85 && fracW >= 0.85, bounds: b, dim};
}
function pickSparseSegs(segs, n) {
  if (!segs || segs.length <= n) return segs || [];
  const out = [];
  const last = segs.length - 1;
  for (let i = 0; i < n; i++) {
    const k = Math.round(i * last / Math.max(1, n - 1));
    const s = segs[k];
    if (!out.length || out[out.length - 1] !== s) out.push(s);
  }
  return out;
}
async function sgStage(which) {
  if (!SG?.has || !SG.applied) { fig(""); return; }
  const prev = SGSTAGE;
  const sameSrc = (which === "grid" || which === "original") && (prev === "grid" || prev === "original") && window._stageOpen;
  const wasFull = SGWIN === "full" || (window._stageOpen && stageVisible().nearHome);
  SGSTAGE = window.SGSTAGE = which; SGFIG = false; fig("");
  // The original stage first opens on the whole (distorted) sheet; the log
  // interval toggle then zooms in. Other stages, and grid_removed, use the
  // log interval. Switching among already-open stages keeps the current window.
  if (which === "grid_removed") SGWIN = "log";
  else if (!window._stageOpen) SGWIN = (which === "original") ? "full" : "log";
  markStageButtons();
  if ((which === "grid" || which === "straightened" || which === "evened") && !(SG.found_lines && SG.found_lines[which])) {
    try {
      SG.found_lines = SG.found_lines || {};
      SG.found_lines[which] = await api("GET", A(`/straighten/found_lines?which=${which}`));
    } catch (e) { console.warn(e); }
  }
  if (!sameSrc) {
    await new Promise((resolve, reject) => {
      if (!viewer) { reject(new Error("no viewer")); return; }
      const t = setTimeout(() => resolve(), 120000);
      viewer.addOnceHandler("open", () => { clearTimeout(t); resolve(); });
      viewer.open(sgDzi(which));
    });
    window._stageOpen = true;
  }
  if ($("layers")) $("layers").hidden = true;
  // from the whole sheet, zoom smoothly into the grid-removed log interval
  if (which === "grid_removed" && wasFull) {
    zoomStage(true);           // start at home of the new image, then
    draw();
    zoomStage(false);          // animate into the log interval
  } else {
    zoomStage(true);
    draw();
  }
}
function sgFig(show) {
  SGFIG = show; if (show) { /* before/after stays a small side card; stages use the main viewer */ }
  if (!show || !SG?.has) { fig(""); return; }
  const src = w => sgSrc(w);
  fig(`<div class="ttl">Before and after straightening</div><div class="sgfig"><figure><img src="${src("before")}" alt="before"><figcaption>before · guides on the scan</figcaption></figure>
    <figure><img src="${src("after")}" alt="after"><figcaption>after · guides straight</figcaption></figure></div>`); $("fig").classList.add("sg");
}
function drawStageOverlay(c, P, cv) {
  const lines = SG && SG.found_lines && SG.found_lines[SGSTAGE];
  // Whole-sheet / nearly-home: a few thin, faint representative lines so the
  // scan stays visible. Zoomed in: the full grid, with a halo so the lean is clear.
  const sparse = stageVisible().nearHome;
  // Punchier found-grid colours, with a halo so they stay readable at
  // whole-sheet scale and in a 720p video. Still only a sparse subset when
  // zoomed out, so the scan is not covered.
  const COL_DEPTH = "rgba(0,110,255,0.95)";
  const COL_TRACK = "rgba(255,90,0,0.95)";
  const COL_DEPTH_THIN = "rgba(0,110,255,0.82)";
  const COL_TRACK_THIN = "rgba(255,90,0,0.84)";
  const strokeSegs = (segs, color, thin) => {
    c.lineCap = "round";
    c.lineJoin = "round";
    if (thin) {
      c.lineWidth = 3.5; c.strokeStyle = "rgba(255,255,255,0.8)";
      for (const s of segs) {
        const a = P(s[0], s[1]), b = P(s[2], s[3]);
        c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
      }
      c.lineWidth = 2.25; c.strokeStyle = color;
      for (const s of segs) {
        const a = P(s[0], s[1]), b = P(s[2], s[3]);
        c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
      }
      return;
    }
    c.lineWidth = 6; c.strokeStyle = "rgba(255,255,255,0.9)";
    for (const s of segs) {
      const a = P(s[0], s[1]), b = P(s[2], s[3]);
      c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
    }
    c.lineWidth = 3.5; c.strokeStyle = color;
    for (const s of segs) {
      const a = P(s[0], s[1]), b = P(s[2], s[3]);
      c.beginPath(); c.moveTo(a.x, a.y); c.lineTo(b.x, b.y); c.stroke();
    }
  };
  if (lines) {
    const depth = sparse ? pickSparseSegs(lines.depth || [], 14) : (lines.depth || []);
    const tracks = sparse ? pickSparseSegs(lines.tracks || [], 8) : (lines.tracks || []);
    strokeSegs(depth, sparse ? COL_DEPTH_THIN : COL_DEPTH, sparse);
    strokeSegs(tracks, sparse ? COL_TRACK_THIN : COL_TRACK, sparse);
    // small colour legend
    const lx = 12, ly = 12, lw = 168, lh = 48;
    c.fillStyle = "rgba(15,23,42,0.82)";
    c.fillRect(lx, ly, lw, lh);
    c.lineCap = "round";
    c.lineWidth = 4; c.strokeStyle = "rgba(0,110,255,0.95)";
    c.beginPath(); c.moveTo(lx + 10, ly + 16); c.lineTo(lx + 28, ly + 16); c.stroke();
    c.strokeStyle = "rgba(255,90,0,0.95)";
    c.beginPath(); c.moveTo(lx + 10, ly + 34); c.lineTo(lx + 28, ly + 34); c.stroke();
    c.fillStyle = "#fff"; c.font = "600 12px -apple-system,sans-serif";
    c.fillText("depth lines", lx + 36, ly + 20);
    c.fillText("track lines", lx + 36, ly + 38);
  }
  let label = SG_STAGE_LABEL[SGSTAGE] || SGSTAGE || "";
  if (SGSTAGE === "evened" && SG.max_move_px != null) label += ` · max move ${SG.max_move_px} px`;
  if (label) {
    c.font = "600 13px -apple-system,sans-serif";
    const tw = c.measureText(label).width;
    c.fillStyle = "rgba(15,23,42,0.78)";
    c.fillRect(12, cv.height - 34, tw + 16, 22);
    c.fillStyle = "#fff";
    c.fillText(label, 20, cv.height - 18);
  }
}
function renderSG() {
  const el = $("sgBox"); if (!el) return; if (!SG) { el.innerHTML = ""; return; }
  const sm = SG.summary || {}, t = o => o && o.median != null ? `${fmt(o.median, 2)}° median, ${fmt(o.max, 2)}° max` : "–";
  let h = `<h3>Straighten (optional)</h3>`;
  if (SG.applied) {
    const stages = SG.stages || ["original", "grid", "straightened", "evened", "grid_removed"];
    h += `<div class="card"><span class="okc">Straightened</span> with ${SG.rows} × ${SG.cols} guides${SG.even_depth ? "; depth lines evened" : ""}.</div>
    <div class="note">Stage views</div>
    <div class="seg" id="sgStages">${stages.map(s => `<button type="button" data-stage="${s}">${SG_STAGE_LABEL[s] || s}</button>`).join("")}</div>
    <div class="seg" id="sgWin"><button type="button" data-win="log">log interval</button><button type="button" data-win="full">whole sheet</button></div>
    <div class="row"><button id="sgAgain">Edit guides again</button><button id="sgOff" class="danger">Remove straightening</button></div>`;
  }
  else if (!SG.has) h += `
    <div class="row"><button id="sgFind">Find crooked lines</button><button id="sgHand">Place guides by hand</button></div>`;
  else h += `
    <div class="tools">${tool("sgnode", "e", "Edit guides")}<button id="sgFigBtn">Before / after</button></div>
    <div class="row"><button id="sgDelR" ${SGSEL ? "" : "disabled"}>Delete guide row</button><button id="sgDelC" ${SGSEL ? "" : "disabled"}>Delete guide column</button></div>
    <label><input type="checkbox" id="sgEven" ${SG.even_depth === false ? "" : "checked"}> Even depth lines</label>
    <div class="row"><button id="sgApply" class="primary">Straighten and analyse again</button><button id="sgDrop">Discard guides</button></div>
    `;
  h += ``;
  el.innerHTML = h; bindTools(); document.querySelectorAll("button.tool").forEach(b => b.classList.toggle("active", b.dataset.mode === mode));
  on("sgFind", async () => { await runJob(A("/straighten/detect"), {}, "find crooked lines"); await loadSG(); setMode("sgnode"); sgFig(true); });
  on("sgHand", async () => { SG = await api("POST", A("/straighten/manual")); renderSG(); setMode("sgnode"); sgFig(true); });
  on("sgFigBtn", () => sgFig(!SGFIG));
  const stagesEl = $("sgStages");
  if (stagesEl) stagesEl.querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => sgStage(b.dataset.stage));
    b.classList.toggle("on", b.dataset.stage === SGSTAGE);
  });
  const winEl = $("sgWin");
  if (winEl) winEl.querySelectorAll("button").forEach(b => {
    b.addEventListener("click", () => {
      SGWIN = b.dataset.win;
      markStageButtons();
      if (SGSTAGE && window._stageOpen) zoomStage(false);
      else if (SGFIG) sgFig(true);
    });
    b.classList.toggle("on", b.dataset.win === SGWIN);
  });
  on("sgDelR", () => sgEdit({op: "del_row", i: SGSEL.i})); on("sgDelC", () => sgEdit({op: "del_col", j: SGSEL.j}));
  on("sgApply", async () => { const r = await runJob(A("/straighten/apply"), {even_depth: !!$("sgEven")?.checked}, "straighten and analyse again"); fig(""); await afterLoad(r.sid); render(false); });
  on("sgDrop", async () => { SG = await api("POST", A("/straighten/off"), {}); SGSEL = null; fig(""); setMode("pan"); renderSG(); });
  on("sgAgain", async () => { const r = await runJob(A("/straighten/off"), {keep: true}, "back to the scan as loaded"); await afterLoad(r.sid); render(false); });
  on("sgOff", async () => { if (!confirm("Remove the straightening and analyse the scan as loaded?")) return;
    const r = await runJob(A("/straighten/off"), {keep: false}, "remove straightening"); await afterLoad(r.sid); render(false); });
}

R.open = () => {
  const f = INFO.features, multi = ST && (ST.depth_sections || []).length > 1, sk = ST?.skew || [];
  $("stepBody").innerHTML = `<h3>Scan</h3><div class="row"><select id="cat" style="width:100%">${INFO.catalog.map((c, i) => `<option value="${i}">${esc(c.well)} · ${esc(c.scan.split("/").pop())}${c.las ? " · with LAS" : ""}</option>`).join("")}</select></div>
    <div class="row"><label class="filebtn">or choose a file… <input type="file" id="filePick" accept=".tif,.tiff,.png,.jpg,.jpeg,.pdf"></label><span class="note" id="fileName"></span></div>
    <div class="row"><label class="filebtn">reference LAS (optional) <input type="file" id="lasPick" accept=".las"></label><span class="note" id="lasName"></span></div>
    <div id="kindBox" hidden><h3>Input type</h3><div class="card" id="kindCard"><span class="note">checking the file…</span></div>
    <div class="row"><label>method</label><select id="method" style="flex:1"><option value="auto">as detected (recommended)</option>
      <option value="trace">image: clean up and trace the curves</option><option value="vector">vector PDF: read the curve paths</option>
      <option value="mixed">mixed PDF: header from the PDF text, curves traced</option></select></div>
    <div class="row" id="pageRow" hidden><label>PDF page</label><input type="number" id="pdfPage" min="1" value="1" style="width:5em"></div></div>
    <div class="row"><label><input type="checkbox" id="autoLayout" checked> automatic layout</label></div>
    <div class="row"><label><input type="checkbox" id="doStraight" checked> Straighten a crooked scan when opening (you can also do this after it loads)</label></div>
    ${ST && VEC() ? `<div class="card">Loaded: <b>${esc(ST.well)}</b> · PDF page ${(ST.vector?.page ?? 0) + 1} · ${ST.n_curves} curve(s) read from their paths</div>
      <div class="card vnote"><b>${VNOTE}.</b> The curves, depth numbers and scales were read from the PDF itself, so the
      <i>Tracks and depth</i>, <i>Curves</i> and <i>Trace and fix</i> steps are hidden. Continue to <b>Check and save</b>.</div>
      ${(ST.vector?.notes || []).length ? `<div class="note">${ST.vector.notes.map(esc).join("<br>")}</div>` : ""}` : ""}
    ${ST && !VEC() ? `<div class="card">Loaded: <b>${esc(ST.well)}</b> · ${ST.width}×${ST.height} px · ${ST.n_curves} curve(s) found (${ST.kind === "color" ? "by colour" : ST.kind === "style" ? "by line style" : "one curve"})</div>
      ${(ST.multi_notes || []).length ? `<div class="note">${ST.multi_notes.map(esc).join("<br>")}</div>` : ""}
      ${ST.mixed ? `<div class="note">Header from the PDF text: ${(ST.mixed.applied || []).map(esc).join("<br>") || "no matching track"}</div>` : ""}
      ${multi ? `<h3>Depth section</h3>
        ${ST.depth_sections.map((d, i) => `<div class="row"><button id="dsec${d.index}" style="width:100%" ${ST.depth_section === d.index ? 'class="primary"' : ""}>Section ${i + 1}: ${fmt(d.top, 0)}–${fmt(d.base, 0)} ft · ${fmt(d.px_per_ft, 2)} px/ft${(PROJ?.reviewed || []).includes(d.index) ? " ✓" : ""}</button></div>`).join("")}` : ""}
      ${multi ? `<div class="note keep">Sections reviewed: ${(PROJ?.reviewed || []).length} / ${ST.depth_sections.length} (${Math.round(100 * (PROJ?.reviewed || []).length / ST.depth_sections.length)}%)</div>` : ""}
      ${PROJ ? `` : ""}` : ""}
    <details class="more"><summary>Installed features</summary><div class="card">Tracer backend: <b>${esc(f.backend)}</b>
    <div class="${f.ocr.ok ? "" : "disabled-feature"}">OCR (depth labels, header): ${f.ocr.ok ? `<span class="okc">RapidOCR</span>` : "no"}</div>
    <div class="${f.ml.ok ? "" : "disabled-feature"}">ML U-Net cost map: ${f.ml.ok ? '<span class="okc">yes</span>' : "no"}</div>
    <div class="${f.plot.ok ? "" : "disabled-feature"}">QC plot PNG export: ${f.plot.ok ? '<span class="okc">yes</span>' : "no"}</div></div>
    </details>`;
  let UP = null;                     // uploaded file path (uploaded once, when picked, so its type can be shown)
  const KIND = {scan: "image scan", vector: "vector PDF", mixed: "mixed PDF (scan with PDF text)"};
  const showKind = async (path) => {
    const el = $("kindCard"); if (!el) return;
    try { renderKind(await api("GET", "/app/api/detect?scan=" + encodeURIComponent(path)), /\.pdf$/i.test(path)); }
    catch (e) { el.innerHTML = `<span class="note">could not inspect the file</span>`; }
  };
  const renderKind = (d, pdf) => {
    const el = $("kindCard"); if (!el || !d) return; const ev = d.evidence || {};
    { $("pageRow").hidden = !pdf; $("kindBox").hidden = !pdf; if (!pdf) $("method").value = "auto";   // image scans: the Open tab stays as before (always the image workflow)
      if (pdf && ev.curve_pages?.length && d.kind === "vector") $("pdfPage").value = ev.curve_pages[0];
      el.dataset.kind = d.kind;
      el.innerHTML = `Detected: <b>${esc(KIND[d.kind] || d.kind)}</b>` + (pdf ? `<div class="note">page ${d.page + 1} of ${d.n_pages}: ${ev.n_curve_paths} curve path(s), ${ev.text_chars} text characters, pictures cover ${Math.round(100 * (ev.image_coverage || 0))}% of the page${ev.curve_pages?.length ? ` · curves on page ${ev.curve_pages.join(", ")}` : ""}</div>`
        : `<div class="note">${ev.size_px ? `${ev.size_px[0]}×${ev.size_px[1]} px ${esc(ev.format || "")}` : ""}</div>`)
        + `<div>Recommended: ${esc(String(d.method_label || "").replace(/\s*\([a-z_]+\)$/, ""))}</div>` + (d.kind === "vector" ? `<div class="note">${VNOTE}</div>` : "");
      $("method").querySelector('option[value="auto"]').textContent = `as detected: ${KIND[d.kind] || d.kind} (recommended)`;
      for (const v of ["vector", "mixed"]) $("method").querySelector(`option[value="${v}"]`).disabled = !pdf;
    }
  };
  if (ST) { const i = INFO.catalog.findIndex(c => { const name = (c.scan || "").split("/").pop(), stem = name.replace(/\.[^.]+$/, ""), got = String(ST.scan_name || ST.scan || "").replace(/\\/g, "/"); return String(ST.scan || "").replace(/\\/g, "/").endsWith(c.scan) || (stem && got.includes(stem)) || (ST.well && c.well === ST.well); }); if (i >= 0) $("cat").value = String(i); }
  const catPath = () => INFO.catalog[+$("cat").value]?.scan;
  if (ST?.input && !$("filePick").files.length) { $("method").value = ST.input.method || "auto"; }
  if (ST?.input?.kind) { renderKind(ST.input, /\.pdf$/i.test(ST.scan_name || "")); if (VEC()) $("pdfPage").value = (ST.vector?.page ?? 0) + 1; }
  else if (catPath()) showKind(catPath());
  $("filePick").onchange = async () => { const fp = $("filePick").files[0]; $("fileName").textContent = fp?.name || ""; UP = null;
    if (fp) { UP = await upload(fp); await showKind(UP); if (ST) $("mainBtn").textContent = "Open scan"; } };
  $("lasPick").onchange = () => { $("lasName").textContent = $("lasPick").files[0]?.name || ""; };
  if (multi) { ST.depth_sections.forEach(d => on("dsec" + d.index, () => chooseSection(d.index))); setTimeout(() => { mode = "dsec"; }, 0); }
  main(ST ? "Continue" : "Open scan", async () => {
    const fp = $("filePick").files[0], lp = $("lasPick").files[0];
    if (ST && !fp && $("cat").dataset.touched !== "1" && $("method").dataset.touched !== "1") { if (multi && ST.errors?.depth_section) { toast("pick a depth section first", true); return; } next(); return; }
    let body;
    if (fp) body = {scan: UP || await upload(fp), curve: "GR", well: fp.name.replace(/\.[^.]+$/, ""), las: lp ? await upload(lp) : null, settings: {}, auto_layout: $("autoLayout").checked};
    else { const c = INFO.catalog[+$("cat").value]; body = {scan: c.scan, curve: c.curve, well: c.well, las: lp ? await upload(lp) : c.las, settings: c.settings, auto_layout: $("autoLayout").checked}; }
    body.method = $("method").value; body.straighten = $("doStraight") ? $("doStraight").checked : true; if (!$("pageRow").hidden) body.page = Math.max(0, (+$("pdfPage").value || 1) - 1);
    if (SID) body.replace_sid = SID;
    const r = await runJob("/app/api/open", body, "loading");
    await afterLoad(r.sid); applyInputMode(); render(false);
    if (VEC()) { Shell.go(SAVE_I); return; }
    if (!((ST.depth_sections || []).length > 1 && ST.errors?.depth_section)) next();
  });
  $("cat").onchange = () => { $("cat").dataset.touched = "1"; showKind(catPath()); if (ST) $("mainBtn").textContent = "Open scan"; };
  $("method").onchange = () => { $("method").dataset.touched = "1"; if (ST) $("mainBtn").textContent = "Open scan"; };
};
// Prepare: straighten or rotate a crooked sheet (optional) -------------
R.prepare = () => {
  const sk = ST?.skew || [];
  $("stepBody").innerHTML = `<div id="sgBox"></div>
    <h3>Rotate the whole sheet</h3>
    
    <div class="row"><label>rotate</label><input type="number" id="rot" step="0.1" min="-10" max="10" value="${ST?.rotate || 0}" style="width:6em"> °<button id="rotApply">Apply</button></div>`;
  SGFIG = false; SGSEL = null; if (ST && !VEC()) loadSG().catch(() => {});
  on("rotApply", async () => { const r = await runJob(A("/rotate"), {deg: +$("rot").value || 0}, "rotate and analyse again"); await afterLoad(r.sid); render(false); });
  main("Sheet looks straight — continue", async () => { next(); });
};
async function chooseSection(i) { await runJob(A("/depth_section"), {index: i}, "depth section"); LAY = await api("GET", A("/layout")); await loadLabels(); await refresh(); render(false); }

// Tracks and depth ---------------------------------------------------
async function loadLabels() { LAY = await api("GET", A("/layout")); LBL = (LAY.labels || []).map(([row, v, c]) => ({row, ocr: v, auto: c ?? v, value: c ?? v})); LBLsel.clear(); }
function labelDoubt(l) { return !l.added && l.value == null ? "could not be read" : ""; }
function labelNote(l) {        // the depth comes from the label sequence; show a different OCR read as a small note
  if (l.added) return "";
  if (l.ocr == null) return l.auto != null ? "not read; from the sequence" : "";
  return l.auto != null && Math.abs(l.ocr - l.auto) > 0.5 ? `OCR read ${l.ocr}` : "";
}
function renderLabels() {
  if (!$("lblTbl")) return;
  const nd = LBL.filter(l => labelDoubt(l)).length;
  if ($("lblDoubt")) $("lblDoubt").innerHTML = nd ? `<span class="warnc">${nd} number(s) need a look (orange)</span>` : "";
  $("lblTbl").innerHTML = `<tr><th>#</th><th>row (px)</th><th>depth (ft)</th><th></th></tr>` + LBL.map((l, i) =>
    `<tr data-i="${i}" class="${LBLsel.has(i) ? "sel" : ""} ${l.added ? "added" : (l.value !== l.auto ? "edited" : "")}" ${labelDoubt(l) ? `style="background:#fff4e0" title="${esc(labelDoubt(l))}"` : ""}><td>${i + 1}</td><td>${l.row.toFixed(0)}</td>
     <td><input data-i="${i}" value="${l.value ?? ""}" style="width:80px"></td><td class="note">${esc(labelNote(l))}</td></tr>`).join("");
  $("lblTbl").querySelectorAll("tr[data-i]").forEach(tr => { const i = +tr.dataset.i;
    tr.onclick = ev => { if (ev.target.tagName !== "INPUT") { LBLsel.has(i) ? LBLsel.delete(i) : LBLsel.add(i); renderLabels(); draw(); fitRows(LBL[i].row - 300, LBL[i].row + 300); } }; });
  $("lblTbl").querySelectorAll("input").forEach(inp => inp.onchange = () => { const i = +inp.dataset.i; LBL[i].value = inp.value === "" ? null : +inp.value; dirty(true); renderLabels(); draw(); });
}
function delLabels() { if (!LBLsel.size) return; LBL = LBL.filter((_, i) => !LBLsel.has(i)); LBLsel.clear(); dirty(true); renderLabels(); draw(); }
R.tracks = async () => {
  const c = ST.calibration || {}, f = INFO.features.ocr, tr = (GRID?.tracks || []);
  $("stepBody").innerHTML = `<div class="card">${c.px_per_ft ? `<b>${esc(c.depth_source)}</b> · ${c.depth_anchors.length} depth anchors · ${fmt(c.px_per_ft, 3)} px/ft` : '<span class="err">no depth calibration</span>'}
     · ${tr.length} track(s)${ST.errors?.depth ? `<div class="err">${esc(ST.errors.depth)}</div>` : ""}</div>
    <h3>Depth numbers</h3><div class="note" id="lblDoubt"></div><div class="list" style="max-height:210px"><table class="t" id="lblTbl"></table></div>
    <div class="row">${tool("label", "l", "+ Add label")}<button id="lDel" class="danger">Delete selected</button><button id="lReset">Reset to automatic</button></div>
    <details class="more"><summary>Or type one known depth</summary><div class="row"><label>first label</label><input type="number" id="fd" placeholder="ft"><label style="min-width:0">step</label><input type="number" id="li" placeholder="100"></div>
    <div class="row"><button id="lAuto">Re-run automatic</button></div></details>
    <h3>Track borders</h3><div class="row"><label>track</label><select id="trSel">${tr.map(t => `<option value="${t.name}" ${active()?.track === t.name ? "selected" : ""}>${t.name} · x ${fmt(t.left, 0)}–${fmt(t.right, 0)} px</option>`).join("")}</select></div>
    <div class="row"><label>move left</label><input type="number" id="eL" value="0" step="1" style="width:5em"><label style="min-width:0">right</label><input type="number" id="eR" value="0" step="1" style="width:5em"><button id="eApply">Move</button></div>
    <div class="row">${tool("box", "b", "Draw box")}</div>`;
  renderLabels();
  if (ST.residuals?.length) fig(chart({title: "Depth anchors: leave-one-out residuals", series: [{pts: ST.residuals, color: TAB10[0], dots: true, r: 2.5, alpha: 1}], xlabel: "depth (ft)", ylabel: "LOO residual (ft)", w: 350, h: 170}), true);
  on("lDel", delLabels);
  on("lReset", async () => { await runJob(A("/depth"), {mode: "reset"}, "depth"); await loadLabels(); await refresh(); render(false); });
  on("lAuto", async () => { await runJob(A("/depth"), {mode: "auto", first_depth: $("fd").value, label_interval: $("li").value}, "depth"); await loadLabels(); await refresh(); render(false); });
  on("eApply", async () => { const t = $("trSel").value, c0 = CURV.curves.find(c => c.track === t);
    if (c0 && c0.id !== CURV.active) await selectCurve(c0.id, false);
    await runJob(A("/calib/edges"), {left_dx: +$("eL").value || 0, right_dx: +$("eR").value || 0}, "track borders"); GRID = await api("GET", A("/grid_lines")); LAY = await api("GET", A("/layout")); await refresh(); render(false); });
  main("Apply depths — continue", async () => {
    const edited = LBL.some(l => l.added || l.value !== l.auto) || LBL.length !== (LAY.labels || []).length;
    if (edited) { await runJob(A("/depth"), {mode: "labels", labels: LBL.filter(l => l.value != null).map(l => [l.row, l.value])}, "depth from labels"); await refresh(); }
    else if (!c.px_per_ft) { toast("no depth calibration yet: edit/add labels (≥ 2) or type the first label + step", true); return; }
    prefetch("curves"); next();
  });
};

// Curves -------------------------------------------------------------
function identLabel(c) {
  if (c.kind === "single") return "one curve (no tracks found)";
  if (c.kind === "style") return `${c.cls} line`;
  if (c.kind === "color+style") return `${c.cls.split(" ")[0]} ink, ${c.cls.split(" ").slice(1).join(" ")} line`;
  return `${c.cls} ink`;
}
function scaleNote(c) {
  const src = c.scale_source || "", n = c.scale_note || "";
  if (!src && !n) return "";
  const lab = src === "assumed" ? "assumed, not verified" : src === "las" ? "inferred from the reference LAS" : src === "header" ? "from the header" : src;
  return `<div class="cp-note">${n ? esc(n) + (lab ? ` <span class="note">(${esc(lab)})</span>` : "") : esc(lab)}</div>`;
}
function scaleForm(c, k) {               // name / unit / scale / type / backup / columns of one curve
  const bk = c.backup || [null, null];
  const fr = c.scale_frac || [null, null];
  const assumed = c.scale_source === "assumed" && (c.left == null || c.right == null);
  const L = assumed ? "" : (c.left ?? ""), R = assumed ? "" : (c.right ?? "");
  return `<div class="cp-grid"><label>name</label><input id="${k}Name" value="${esc(c.name)}"><label>unit</label><input id="${k}Unit" value="${esc(c.unit || "")}">
      <label>scale</label><span class="pair"><input id="${k}L" type="number" step="any" value="${L}" placeholder="${assumed ? "unverified" : ""}"><input id="${k}R" type="number" step="any" value="${R}" placeholder="${assumed ? "∞" : ""}"></span>
      <label>type</label><select id="${k}T"><option ${c.type === "linear" ? "selected" : ""}>linear</option><option ${c.type === "log" ? "selected" : ""}>log</option></select>
      <label>backup</label><span class="pair"><input id="${k}BL" type="number" step="any" value="${bk[0] ?? ""}" placeholder="–"><input id="${k}BR" type="number" step="any" value="${bk[1] ?? ""}" placeholder="–"></span>
      <label title="Fraction of the track width (0 = left edge, 1 = right). Blank = the whole track. Applied on the next trace.">columns</label><span class="pair"><input id="${k}FL" type="number" step="any" min="0" max="1" value="${fr[0] ?? ""}" placeholder="0"><input id="${k}FR" type="number" step="any" min="0" max="1" value="${fr[1] ?? ""}" placeholder="1"></span></div>
      ${scaleNote(c)}`;
}
function bindScaleForm(c, k) {
  $(k + "Apply").onclick = async () => {
    const bl = $(k + "BL").value, br = $(k + "BR").value;
    const fl = $(k + "FL").value, fr = $(k + "FR").value;
    await api("POST", A(`/curves/${c.id}`), {name: $(k + "Name").value, unit: $(k + "Unit").value, left: +$(k + "L").value, right: +$(k + "R").value, type: $(k + "T").value,
      backup: bl !== "" && br !== "" ? [+bl, +br] : null,
      scale_frac: fl !== "" && fr !== "" ? [+fl, +fr] : null});
    toast(`${$(k + "Name").value}: scale applied`); await loadCurves(); await refresh(); if (STEP === "curves") renderCurvesView(false);
  };
}
function renderCurvePanel() {
  const el = $("curvePanel"); if (!el || !CURV) return; const c = active(); if (!c) return;
  el.innerHTML = `<div class="cp-head"><label for="curveSel">Curve</label><select id="curveSel">${CURV.curves.map(x => `<option value="${x.id}" ${x.id === CURV.active ? "selected" : ""}>${esc(x.name)} · ${esc(x.track)}</option>`).join("")}</select></div>
    <div class="cp-id"><span class="chip" style="background:${c.color}"></span>${esc(identLabel(c))} · ${esc(c.track)}${c.coverage != null ? ` · ${Math.round(100 * c.coverage)} % of depth` : ""}</div>
    ${(c.review || []).length ? `<div class="cp-rev">check: ${esc(c.review.join(", "))}</div>` : ""}
    ${scaleForm(c, "cp")}
    <div class="cp-foot">${c.header ? `<span class="note" title="${esc(c.header)}">header: ${esc(c.header.slice(0, 34))}</span>` : `<span class="note">no header row</span>`}<button id="cpApply">Apply</button></div>`;
  $("curveSel").onchange = () => selectCurve($("curveSel").value);
  bindScaleForm(c, "cp");
}
async function selectCurve(id, highlight = true) {
  await api("POST", A("/curves/select"), {id}); await loadCurves(); await refresh();
  if (highlight) LAYERS.hl = true; loadHighlight(); applyLayers();
  if (STEP === "curves" && CVIEW === "curves") renderCurveList(); if (STEP === "trace" || STEP === "fix") render(false);
}
function renderCurveList() {
  const el = $("curveList"); if (!el || !CURV) return;
  el.innerHTML = CURV.curves.map(c => `<div class="citem ${c.id === CURV.active ? "on" : ""}" data-id="${c.id}"><span class="chip" style="background:${c.color}"></span><b>${esc(c.name)}</b>
    <span class="muted">${esc(c.track)} · ${esc(identLabel(c))} · ${fmt(c.left, c.type === "log" ? 1 : 0)}–${fmt(c.right, c.type === "log" ? 0 : 0)}${c.type === "log" ? " log" : ""}${c.unit ? " " + esc(c.unit) : ""}</span>${(c.review || []).length ? ' <span class="warnc">●</span>' : ""}</div>`).join("");
  el.querySelectorAll(".citem").forEach(d => d.onclick = () => selectCurve(d.dataset.id));
}
let PAL = {palette: {}, curve_color: null};
function renderPalette() {
  if (!$("palTbl")) return;
  const names = Object.keys(PAL.palette || {}), css = rgb => `rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
  $("palTbl").innerHTML = names.map(n => { const rgb = PAL.palette[n], lk = (n === "white" || n === "black");
    return `<tr data-n="${esc(n)}"><td><span class="pal-swatch" style="background:${css(rgb)}"></span></td><td>${lk ? `<b>${esc(n)}</b>` : `<input data-k="name" value="${esc(n)}">`}</td>
      <td><input data-k="rgb" value="${rgb.join(", ")}" ${lk ? "readonly" : ""} style="width:110px"></td><td>${lk ? "" : `<button data-del="${esc(n)}" class="danger">✕</button>`}</td></tr>`; }).join("");
  $("palTbl").querySelectorAll("button[data-del]").forEach(b => b.onclick = async () => { delete PAL.palette[b.dataset.del]; await api("POST", A("/color"), {palette: PAL.palette}); renderPalette(); });
}
function readPalette() {
  const pal = {};
  document.querySelectorAll("#palTbl tr").forEach(tr => { const old = tr.dataset.n, ni = tr.querySelector("input[data-k=name]"), ri = tr.querySelector("input[data-k=rgb]");
    const name = ((ni ? ni.value : old) || "").trim(), rgb = (ri ? ri.value : "").split(/[,\s]+/).filter(Boolean).map(Number);
    if (name && rgb.length === 3 && rgb.every(n => Number.isFinite(n) && n >= 0 && n <= 255)) pal[name] = rgb.map(n => n | 0); });
  pal.white = pal.white || PAL.palette.white || [255, 255, 255]; pal.black = pal.black || PAL.palette.black || [0, 0, 0]; return pal;
}
function popCurves() {                   // up to three scales to show as pop-ups: GR, a resistivity, SP (else the first matched)
  const mt = (CURV?.curves || []).filter(c => (HLN?.lines || []).some(L => L.curve === c.id)), out = [];
  for (const re of [/^(GR|CGR|SGR)/i, /^(ILD|RILD|LLD|RT|RES|ILM|RILM|SFL|RLL)/i, /^SP/i]) { const c = mt.find(c => re.test(c.name) && !out.includes(c)); if (c) out.push(c); }
  for (const c of mt) if (out.length < 3 && !out.includes(c)) out.push(c);
  return out;
}
function hdrSummary() {
  if (!HLN || !HLN.n_words) return `<span class="note">No header words${INFO.features.ocr.ok ? "" : " · OCR off (<code>pip install onnxruntime rapidocr</code>)"}.</span>`;
  const nm = new Set(HLN.lines.map(L => L.curve).filter(Boolean)).size, mc = HLN.mean_conf;
  return `<div class="hdr-meter"><i style="width:${Math.round(mc)}%;background:${mc >= 90 ? "#16a34a" : mc >= 70 ? "#d97706" : "#dc2626"}"></i></div>
    <b>${HLN.n_words}</b> words read · mean confidence <b>${Math.round(mc)} %</b> · ${HLN.n_low ? `<span class="warnc">${HLN.n_low} below 80 %</span>` : "none below 80 %"} · ${nm} of ${CURV.curves.length} curves matched to a header line`;
}
async function loadHeader() {
  try { HDR = await api("GET", A("/header")); HW = (await api("GET", A("/header/words"))).words; HLN = await api("GET", A("/header/lines")); }
  catch (e) { HW = []; HLN = null; }
}
function renderHdrTbl() {
  const el = $("hdrTbl"); if (!el || !HLN) return;
  el.innerHTML = `<tr><th></th><th style="width:58px">curve</th><th>as read (type to correct)</th><th style="width:40px">conf</th></tr>` + HLN.lines.map((L, k) => {
    const cu = CURV.curves.find(c => c.id === L.curve), cl = L.conf >= 90 ? "" : L.conf >= 70 ? "mid" : "low";
    return `<tr><td><span class="chip" style="background:${cu ? cu.color : "#e2e8f0"}"></span></td><td>${cu ? `<b>${esc(cu.name)}</b>` : '<span class="muted">–</span>'}</td>
      <td><input class="ocr ${cl}" data-k="${k}" value="${esc(L.text)}"></td><td class="${cl ? "warnc" : "okc"}">${Math.round(L.conf)} %</td></tr>`; }).join("");
  el.querySelectorAll("input[data-k]").forEach(inp => inp.onchange = async () => {
    const L = HLN.lines[+inp.dataset.k], parts = inp.value.trim().split(/\s+/).filter(Boolean);
    const edits = L.words.map((i, j) => ({i, text: parts.length === L.words.length ? parts[j] : (j === 0 ? inp.value.trim() : "")}));
    await api("POST", A("/header/words"), {track: L.track, edits}); await loadHeader();
    toast("header line corrected: apply the curve's name or scale in its pop-up"); renderCurvesView(false); });
}
function renderPops() {
  const el = $("scalePops"); el.innerHTML = popCurves().map((c, i) => { const L = HLN.lines.find(q => q.curve === c.id);
    return `<div class="pop" data-id="${c.id}" data-color="${c.color}" style="border-top-color:${c.color}"><div class="pop-h"><span class="chip" style="background:${c.color}"></span><b>${esc(c.name)}</b>
      <span class="note">${esc(c.track)} · read ${Math.round(L.conf)} %</span></div>${scaleForm(c, "pp" + i)}<div class="cp-foot"><span class="note" title="${esc(L.text)}">“${esc(L.text.slice(0, 30))}”</span><button id="pp${i}Apply">Apply</button></div></div>`; }).join("");
  popCurves().forEach((c, i) => bindScaleForm(c, "pp" + i));
}
function renderCurvesView(refit = true) {
  const isCol = !!ST.is_color, f = INFO.features.ocr;
  $("curvePanel").hidden = CVIEW !== "curves"; $("scalePops").innerHTML = "";
  document.querySelectorAll(".seg button").forEach(b => b.classList.toggle("on", b.dataset.v === CVIEW));
  if (CVIEW === "curves") {
    $("cvBody").innerHTML = `
      ${(ST.multi_notes || []).length ? `<div class="note">${ST.multi_notes.map(esc).join("<br>")}</div>` : ""}
      <div class="list clist" id="curveList"></div>
      <h3>Header OCR <span class="qhelp" tabindex="0">?<span class="qtip"><ul><li>Click a word on the scan to fix OCR text.</li><li>Edit scale left/right or units directly in the table.</li></ul></span></span></h3><div class="card" id="hdrSum">${hdrSummary()}</div><div class="row"><button id="toHdr">Check the header and scales</button></div>
      ${isCol ? `<details class="more"><summary>Ink colours</summary><table class="t fit" id="palTbl"></table><div class="row">${tool("sample", "c", "Pick colour")}<button id="palApply">Identify again with these colours</button></div></details>` : ""}`;
    renderCurveList(); if (isCol) renderPalette();
    on("toHdr", async () => { CVIEW = "header"; renderCurvesView(); });
    on("palApply", async () => { const pal = readPalette(); await runJob(A("/color"), {palette: pal, curve_color: active()?.cls?.split(" ")[0] in pal ? active().cls.split(" ")[0] : undefined, confirm: true}, "identify curves");
      await loadCurves(); await refresh(); loadHighlight(); render(false); });
  } else {
    $("cvBody").innerHTML = `
      <div class="card" id="hdrSum">${hdrSummary()}</div>
      <div class="list" style="max-height:330px"><table class="t fit hdr" id="hdrTbl"></table></div>
      <div class="row">${tool("word", "e", "Edit one word on the scan")}<button id="hRerun" ${off(f)}>Re-run header OCR</button></div>`;
    renderHdrTbl(); if (HLN) renderPops();
    on("hRerun", async () => { await runJob(A("/header/rerun"), {}, "header OCR"); await loadHeader(); toast("header read again"); renderCurvesView(false); });
  }
  bindTools(); if (CVIEW === "header") setMode("word"); else setMode("pan"); if (refit && !USER_VIEW) focusStep(); draw();
}
R.curves = async () => {
  $("stepBody").innerHTML = `<div class="card" id="cmapCard"></div><div class="seg"><button data-v="curves" id="segCurves">Curves</button><button data-v="header" id="segHeader">Header and scales</button></div><div id="cvBody"></div>`;
  await loadCurves(); await loadHeader();
  document.querySelectorAll(".seg button").forEach(b => b.onclick = () => { CVIEW = b.dataset.v; renderCurvesView(); });
  renderCurvesView(false);
  const cm = PROJ?.curve_map_confirmed;
  $("cmapCard").innerHTML = cm ? `<span class="okc">✓ Curve map</span> ${cm.n} curves` : `<b>Check the curve map</b>`;
  main(cm ? "Curve map confirmed — continue" : "Confirm curve map & continue", async () => { CVIEW = "curves";
    PROJ = await api("POST", A("/project/confirm_map")); toast("curve map confirmed for this well"); prefetch("trace"); next(); });
};

// Trace -------------------------------------------------------------
R.trace = () => {
  const ml = INFO.features.ml;
  $("stepBody").innerHTML = `${(ST.multi_notes || []).length ? `<div class="note">${ST.multi_notes.map(esc).join("<br>")}</div>` : ""}
    <div class="row"><label>curve</label><select id="trCurve" style="flex:1">${CURV.curves.map(x => `<option value="${x.id}" ${x.id === CURV.active ? "selected" : ""}>${esc(x.name)} · ${esc(x.track)}</option>`).join("")}</select></div>
    
    <div class="card" id="trInfo"></div>
    <div class="row"><label>line style</label><select id="tStyle"><option value="">not tagged</option><option value="solid">solid</option><option value="dashed">dashed</option><option value="dotted">dotted</option></select></div>
    
    <div class="row"><label>overlaps</label><span id="tOver" class="note"></span></div>
    <details class="more"><summary>Advanced</summary>
    <h3>Cost map</h3>
    <div class="radio"><label><input type="radio" name="cm" value="conventional" checked> conventional</label>
      <label class="${ml.ok ? "" : "off"}"><input type="radio" name="cm" value="ml" ${ml.ok ? "" : "disabled"}> ML U-Net</label>
      <label class="${ml.ok ? "" : "off"}"><input type="radio" name="cm" value="blend" ${ml.ok ? "" : "disabled"}> blend (conventional + U-Net)</label></div>
    <div class="row"><label><input type="checkbox" id="tMask"> ignore text and stamps</label></div>
    <h3>Lines in this working image</h3>
    <div class="row"><label class="muted">Trace <select id="tNC"><option value="1">1 line</option><option value="2">2 lines</option><option value="3">3 lines</option></select></label></div><div class="list" id="candList"></div>
    <details class="more" id="mdlBox"><summary>Models and training data</summary><div id="mdl"><span class="note">…</span></div></details>
    </details>`;
  const info = () => { const t = TR?.traces || []; $("trInfo").innerHTML = `<b>${t.length}</b> curve(s) traced · selected: <b>${esc(active()?.name || "–")}</b>` + (ST.qc ? `<br>vs reference LAS: r = <b>${fmt(ST.qc.r, 3)}</b>, RMSE ${fmt(ST.qc.rmse, 2)}` : ""); };
  $("trCurve").onchange = async () => { await selectCurve($("trCurve").value, false); renderTags(); info(); };
  renderTags(); loadModels().catch(() => {}); info();
  const retrace = async b => { try { await runJob(A("/trace"), Object.assign({mode: document.querySelector("input[name=cm]:checked")?.value || "conventional", force: true}, b), "trace"); await refresh(); renderCands(); info(); } catch (e) {} };
  document.querySelectorAll("input[name=cm]").forEach(r => r.onchange = () => retrace({}));
  api("GET", A("/trace/options")).then(o => { if ($("tMask")) $("tMask").checked = !!o.mask_other; if ($("tNC")) $("tNC").value = String(o.n_curves || 1); renderCands(); }).catch(() => {});
  $("tNC").onchange = () => retrace({n_curves: +$("tNC").value}); $("tMask").onchange = () => retrace({mask_other: $("tMask").checked});
  main("Traces ready — fix them", async () => { next(); });
  prefetch("fix");
};

// Trace and fix -------------------------------------------------------
let PROJ = null;
async function loadProject() { PROJ = SID ? await api("GET", A("/project")) : null;
  if (PROJ?.imported?.anchors) toast(`converted ${PROJ.imported.anchors} old hand correction(s) from ${PROJ.imported.files} file(s)`);
  return PROJ; }
function prefetch(step) {                 // later tabs open with results already drawn
  if (!SID) return;
  if (step === "curves") { loadCurves().catch(() => {}); loadHeader().catch(() => {}); }
  if (step === "trace") { api("GET", A("/traces")).then(t => { TR = t; }).catch(() => {}); }
}
function fxTabs(s) {
  const sl = FXCV.slot();
  sl.innerHTML = s.curves.map(c => '<button data-i="' + c.i + '" class="' + (c.i === s.current ? "on " : "") + (c.edits ? "ed" : "") + '" title="' + esc(c.name) + '">' + esc(c.name) + "</button>").join("");
  sl.querySelectorAll("button").forEach(b => b.onclick = async () => { const n = await FXAPI.post("curve", {index: +b.dataset.i}); fxTabs(n); await FXCV.open(n); });
  $("undoBtn").disabled = !s.can_undo; $("undoBtn").title = s.can_undo ? "Undo (Z)" : "Nothing to undo";
  $("redoBtn").disabled = !s.can_redo; $("redoBtn").title = s.can_redo ? "Redo (Y)" : "Nothing to redo";
  $("clearBtn").disabled = !s.n_edits; $("clearBtn").title = s.n_edits ? "Clear this curve's edits" : "No edits to clear";
  if ($("resetCurveBtn")) { $("resetCurveBtn").disabled = !s.n_edits; $("resetCurveBtn").title = s.n_edits ? "Reset this curve" : "No curve edits to reset"; }
}
async function fxHist(what) { if (!FXCV) return; const s = await FXAPI.post(what); fxTabs(s); await FXCV.update(s); }
async function leaveFix() {         // the fixes made in the curve view go back onto the curves' sessions
  if (!FXCV) return; FXCV.destroy(); FXCV = null; $("cvHost").hidden = true; $("cvHost").innerHTML = "";
  try { await api("POST", A("/fix/from_project")); await refresh(); } catch (e) { toast(String(e.message || e)); }
}
R.fix = async () => {
  if (!ST?.traced) { $("stepBody").innerHTML = '<p class="note">Trace first</p>'; $("cvHost").hidden = true; return; }
  $("stepBody").innerHTML = '<div id="cvPanel"></div>'; $("cvHost").innerHTML = ""; $("cvHost").hidden = false; if (FXCV) FXCV.destroy(); FXAPI = CurveView.http("/app/cv/editor/api/");
  FXCV = CurveView.create({host: $("cvHost"), panel: $("cvPanel"), api: FXAPI, onInfo: s => { fxTabs(s); FXCV.update(s); },
    onKey: k => { if (k === "z" || k === "u") fxHist("undo"); else if (k === "y") fxHist("redo"); else if (k === "n") FXCV.nextSpot(); else if (k === "d") FXCV.setTool("dot"); else if (k === "v") FXCV.setTool("void"); else if (k === "w") FXCV.setTool("wrap"); else return false; return true; }});
  try {
    const p = await api("POST", A("/fix/to_project"), {});
    const s0 = await FXAPI.post("open", {id: p.id});
    const i = Math.max(0, s0.curves.findIndex(c => c.name === p.curve)), s = i === s0.current ? s0 : await FXAPI.post("curve", {index: i});
    fxTabs(s); await FXCV.open(s);
  } catch (e) { $("cvHost").innerHTML = '<p class="note" style="padding:20px">' + esc(e.message || e) + "</p>"; }
  main("Fixes done — check & save", async () => { try { await saveFixes(false); } catch (e) {} next(); });
};
function renderCands() {
  const el = $("candList"); if (!el) return; const cs = OV?.candidates || [];
  el.innerHTML = cs.length ? cs.map(c => `<div class="item"><span style="color:${CAND_COL[c.index % CAND_COL.length]}">■</span> Line ${c.index + 1}${c.picked ? " <b>(digitized)</b>" : ""} <span class="muted">score ${fmt(c.score, 2)}</span>
    ${c.picked ? "" : `<button data-pick="${c.index}">Use this line</button>`}</div>`).join("") : '<span class="muted">one line traced</span>';
  el.querySelectorAll("[data-pick]").forEach(b => b.onclick = async () => { try { await runJob(A("/trace/pick"), {index: +b.dataset.pick}, "pick line"); await refresh(); renderCands(); } catch (e) {} });
}

// line style / overlap tags of the selected curve (saved with the training data, 0.5.0)
function renderTags() {
  const c = active(); if (!c || !$("tStyle")) return; const tg = c.tags || {line_style: "", overlaps: []};
  $("tStyle").value = tg.line_style || "";
  $("tOver").innerHTML = CURV.curves.filter(x => x.id !== c.id).map(x => `<label style="min-width:0"><input type="checkbox" data-ov="${x.id}" ${tg.overlaps?.includes(x.id) ? "checked" : ""}> ${esc(x.name)}</label>`).join(" ") || "no other curve";
  const save = async () => { const ov = [...document.querySelectorAll("[data-ov]")].filter(b => b.checked).map(b => b.dataset.ov);
    const r = await api("POST", A(`/curves/${c.id}/tags`), {line_style: $("tStyle").value, overlaps: ov}); c.tags = r.tags; };
  $("tStyle").onchange = save; document.querySelectorAll("[data-ov]").forEach(b => b.onchange = save);
}
// segmenter models: pick one, save fixes as training data, train a new model (0.5.0)
async function loadModels() { MODELS = await api("GET", "/app/api/models"); renderModels(); }
async function saveFixes(force) {
  if (!MODELS) MODELS = await api("GET", "/app/api/models");
  if (!MODELS.save_fixes && !force) return;
  const r = await api("POST", A("/training/save"), {force}); if (r.saved) toast(`saved ${r.saved} fixed curve(s) as training data`);
  else if (force) toast("no fixed curves to save yet");
  if (r.data) { MODELS.data = r.data; renderModels(); }
}
function renderModels() {
  const el = $("mdl"); if (!el || !MODELS) return; const d = MODELS.data || {}, tr = MODELS.train || {};
  el.innerHTML = `<div class="row"><label>segmenter</label><select id="mSel" style="flex:1">${MODELS.models.map(m => `<option value="${esc(m.name)}" ${m.name === MODELS.active ? "selected" : ""}>${esc(m.label)}</option>`).join("")}</select></div>
    
    <div class="row"><label style="min-width:0"><input type="checkbox" id="mSave" ${MODELS.save_fixes ? "checked" : ""}> save my fixes as training data</label></div>
    <div class="row"><button id="mSaveNow">Save this scan's fixes now</button></div>
    <h3>Train a new model</h3>
    <div class="row"><label>name</label><input id="mName" placeholder="my_model" style="flex:1"></div>
    <div class="radio"><label><input type="radio" name="mHow" value="fine" checked> fine-tune the selected model</label><label><input type="radio" name="mHow" value="scratch"> from scratch (needs much more data)</label></div>
    <div class="row"><label>steps</label><input id="mSteps" type="number" value="300" min="20" max="20000" step="10" style="width:6em"><button id="mTrain" ${tr.ok && d.samples ? "" : "disabled"}>Train</button></div>
    `;
  $("mSel").onchange = async () => { MODELS = await api("POST", "/app/api/models/select", {name: $("mSel").value}); renderModels(); };
  $("mSave").onchange = async () => { MODELS = await api("POST", "/app/api/models/save_fixes", {on: $("mSave").checked}); renderModels(); };
  on("mSaveNow", () => saveFixes(true));
  document.querySelectorAll("input[name=mHow]").forEach(r => r.onchange = () => { $("mSteps").value = r.value === "scratch" ? 3000 : 300; });
  on("mTrain", async () => { const name = $("mName").value.trim(); if (!name) { toast("give the new model a name", true); return; }
    const scratch = document.querySelector("input[name=mHow]:checked").value === "scratch";
    const r = await runJob("/app/api/models/train", {name, from_scratch: scratch, steps: +$("mSteps").value || null}, "training " + name);
    toast(`model ${r.name} saved (${r.samples} sample(s), ${r.train_s} s)`); await loadModels(); });
}

// Check and save -----------------------------------------------------
R.save = async () => {
  const f = INFO.features, x = ST.export;
  LOGS = await api("GET", A("/logs"));
  const ids = LOGS.curves.map(q => q.id); LOGSEL = LOGSEL ? new Set(ids.filter(i => LOGSEL.has(i))) : new Set(ids); if (!LOGSEL.size) LOGSEL = new Set(ids);
  $("stepBody").innerHTML = (VEC() ? `<div class="card vnote"><b>${VNOTE}:</b> every curve was read from its path in the PDF (page ${(ST.vector?.page ?? 0) + 1}).</div>` : "") + `<h3>Plot</h3>
    <details class="dd" id="logDD"><summary id="logSum"></summary><div class="ddl">${LOGS.curves.map(q => `<label><input type="checkbox" data-log="${q.id}" ${LOGSEL.has(q.id) ? "checked" : ""}><span class="chip" style="background:${q.color}"></span>${esc(q.name)} <span class="muted">${esc(q.track || "")}</span></label>`).join("")}
      <div class="row"><button id="logAll">All</button><button id="logNone">None</button></div></div></details>
    <h3>Compare with the reference LAS</h3><div id="cmp"><span class="note">…</span></div>
    <div class="row"><label class="filebtn">load a reference LAS <input type="file" id="refPick" accept=".las"></label></div>
    <h3>Outputs</h3>
    <div class="og"><div class="og-h">Figures</div><div class="row"><button data-x="figure" ${off(f.plot)}>Image + logs PNG</button><button data-x="qc_png" ${!f.plot.ok ? off(f.plot) : (!ST.las ? 'disabled title="no reference LAS"' : "")}>QC plot PNG (selected curve)</button></div></div>
    <div class="og"><div class="og-h">Log data (optional)</div><div class="row"><button data-x="logs_csv">CSV of the plotted logs</button></div></div>
    <div class="og"><div class="og-h">LAS file</div><div class="row"><label>folder</label><input id="xDir" value="${esc(x.folder)}" style="flex:1"><button id="xSet">Set</button></div>
      <div class="row"><label>depth step</label><input type="number" id="xStep" min="0" step="any" value="${esc(LASSTEP)}" style="width:6em"> ft<span class="note" id="xStepMsg"></span></div>
      </div>
    <details class="more"><summary>More outputs</summary><div class="row"><button data-x="csv">CSV (selected curve)</button><button data-x="session">Session JSON</button><button data-x="training" title="image + corrected trace to training_data/corrections">Training sample</button></div></details>
    <div class="row"><button id="xOpen" ${x.exists ? "" : 'disabled title="created by the first save"'}>Open folder</button></div>
    <h3>Written this session</h3><div class="list" id="xList">${x.written.length ? x.written.map(p => `<div>${esc(p.split(/[\\/]/).pop())}</div>`).join("") : '<span class="note">nothing yet</span>'}</div>`;
  const sum = () => { $("logSum").textContent = `Logs in the plot: ${LOGSEL.size === ids.length ? "all" : LOGSEL.size} of ${ids.length}`; drawLogs(); };
  document.querySelectorAll("input[data-log]").forEach(cb => cb.onchange = () => { cb.checked ? LOGSEL.add(cb.dataset.log) : LOGSEL.delete(cb.dataset.log); sum(); });
  const all = v => { document.querySelectorAll("input[data-log]").forEach(cb => { cb.checked = v; }); LOGSEL = new Set(v ? ids : []); sum(); };
  on("logAll", () => all(true)); on("logNone", () => all(false)); sum();
  const stepOk = () => { const v = +$("xStep").value, ok = Number.isFinite(v) && v > 0;   // any typed step > 0 ft
    if ($("xStepMsg")) $("xStepMsg").textContent = ok ? "" : " enter a step greater than 0";
    if (!ok) { toast("LAS step must be a number of feet greater than 0", true); throw new Error("bad step"); } return v; };
  $("xStep").oninput = () => { LASSTEP = $("xStep").value; const v = +LASSTEP; $("xStepMsg").textContent = Number.isFinite(v) && v > 0 ? "" : " enter a step greater than 0"; };
  const body = () => ({step: stepOk(), ids: [...LOGSEL], image: true});
  const after = async r => { toast("written: " + r.written.map(p => p.split(/[\\/]/).pop()).join(", ")); await refresh(false); render(false); };
  // the box shows the short folder label; only a typed change is posted (the label is never sent back as a path)
  on("xSet", async () => { if ($("xDir").value === x.folder) return; await api("POST", A("/export/folder"), {path: $("xDir").value}); await refresh(false); render(false); });
  document.querySelectorAll("button[data-x]").forEach(b => b.onclick = async () => { try { await after(await api("POST", A("/export/" + b.dataset.x), body())); } catch (e) {} });
  on("xOpen", async () => api("POST", "/shell/api/open_folder", {path: ST.export.folder_abs}));
  $("refPick").onchange = async () => { const fp = $("refPick").files[0]; if (!fp) return; await api("POST", A("/reference"), {las: await upload(fp)}); await refresh(false); render(false); };
  main("Save LAS", async () => { if ($("xDir").value !== x.folder) await api("POST", A("/export/folder"), {path: $("xDir").value});
    await after(await api("POST", A("/export/las"), {step: stepOk()})); Shell.complete(SAVE_I, false); });
  const q = await api("GET", A("/compare"));
  if (!q.available) { $("cmp").innerHTML = `<div class="card">No reference LAS loaded: you can still save.</div>`; return; }
  $("cmp").innerHTML = `<div class="note">${esc(q.las)}</div><table class="t fit cmp"><tr><th></th><th>curve</th><th>LAS</th><th>r</th><th>RMSE</th><th>n</th></tr>` + q.rows.map(r =>
    `<tr data-id="${r.id}" class="${r.id === q.active ? "sel" : ""}"><td><span class="chip" style="background:${r.color}"></span></td><td>${esc(r.name)}</td><td>${esc(r.ref || "–")}</td><td><b>${fmt(r.r, 3)}</b></td><td>${r.r == null ? "–" : fmt(r.rmse, r.log ? 3 : 2) + (r.log ? " log" : "")}</td><td>${r.n ?? "–"}</td></tr>`).join("") + "</table>";
  $("cmp").querySelectorAll("tr[data-id]").forEach(tr => tr.onclick = async () => { await selectCurve(tr.dataset.id, false); render(false); });
};

(async () => { INFO = await api("GET", "/app/api/info"); Shell.go(0); })();
