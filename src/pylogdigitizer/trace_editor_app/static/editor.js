// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// editor.js - the curve editor page: the well list, the curve tabs and the buttons around the shared curve view (curveview.js).
"use strict";
(function () {
  const $ = Shell.$, API = "/editor/api/";
  let wells = [], filter = "", st = null, cv = null, busy = false;
  const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;"}[c]));
  const pctText = (n, N) => n + " / " + N + " (" + (N ? Math.round(100 * n / N) : 0) + "%)";
  const post = (what, body) => Shell.api("POST", API + what, body || {});

  const api = CurveView.http(API);

  function applyState(s) {
    st = s; renderTabs(); renderHeader();
    const w = wells.find(x => x.id === s.well.id);
    if (w) { w.curves = s.n_curves; w.reviewed = s.reviewed; w.pct = s.pct; w.edits = s.edits_total; renderRail(); }
  }
  function renderTabs() {
    cv.slot().innerHTML = st.curves.map(c => '<button data-i="' + c.i + '" class="' + (c.i === st.current ? "on " : "") + (c.reviewed ? "rev " : "") + (c.edits ? "ed" : "") +
      '" title="' + esc(c.name) + (c.edits ? " · " + c.edits + " dots" : "") + '">' + esc(c.name) + "</button>").join("");
    cv.slot().querySelectorAll("button").forEach(b => b.onclick = () => pickCurve(+b.dataset.i));
  }
  function renderHeader() {
    $("doc").textContent = st ? st.well.name : "";
    $("undoBtn").disabled = !st || !st.can_undo; $("undoBtn").title = (st && st.can_undo) ? "Undo (Z)" : "Nothing to undo";
    $("redoBtn").disabled = !st || !st.can_redo; $("redoBtn").title = (st && st.can_redo) ? "Redo (Y)" : "Nothing to redo";
    $("clearBtn").disabled = !st || !st.n_edits; $("clearBtn").title = (st && st.n_edits) ? "Reset this curve" : "No curve edits to reset";
    $("revertBtn").disabled = !st || !st.edits_total; $("revertBtn").title = (st && st.edits_total) ? "Clear all well edits" : "No well edits to revert";
    $("mainBtn").disabled = !st || busy; $("empty").hidden = !!st;
    $("dirty").className = st && !st.las_current ? "on" : ""; $("dirty").title = st && !st.las_current ? "Edits not in the LAS yet" : "";
    $("revBtn").className = st && st.is_reviewed ? "reviewed" : ""; $("revBtn").textContent = st && st.is_reviewed ? "✓ Reviewed" : "✓ Review";
    $("spotBtn").disabled = !st || !st.spots.length;
  }

  // ---------------------------------------------------------------- the well list
  function renderRail() {
    const q = filter.toLowerCase(), rows = wells.filter(w => !q || w.name.toLowerCase().indexOf(q) >= 0 || w.rel.toLowerCase().indexOf(q) >= 0);
    $("rail").innerHTML = '<div class="tools"><input class="search" id="wellSearch" type="search" placeholder="Find" value="' + esc(filter) + '" title="Part of a well name"><button id="reloadBtn" title="Look for new projects">⟳</button></div>' +
      rows.map(w => '<a class="well' + (st && st.well.id === w.id ? " on" : "") + (w.curves ? "" : " off") + (w.curves && w.reviewed === w.curves ? " done" : "") + '" data-id="' + esc(w.id) + '" title="' + esc(w.rel) + '"><b>' + esc(w.name) + '</b><span class="sub">' +
        (w.error ? "⚠ unreadable" : w.curves ? (pctText(w.reviewed, w.curves) + (w.min_score != null ? " · QC " + (w.qc_grade || "") + " " + w.min_score : "")) : "○ no trace") + '</span><span class="bar"><i style="width:' + (w.pct || 0) + '%"></i></span></a>').join("");
    $("rail").querySelectorAll(".well").forEach(a => a.onclick = () => openWell(a.dataset.id));
    const s = $("wellSearch"); s.oninput = () => { filter = s.value; const p = s.selectionStart; renderRail(); const n = $("wellSearch"); n.focus(); n.setSelectionRange(p, p); };
    $("reloadBtn").onclick = () => loadWells(false);
  }
  async function loadWells(auto) {
    const r = await Shell.api("GET", API + "wells"); wells = r.wells; renderRail();
    if (auto && !st) { const first = wells.find(w => w.curves && w.reviewed < w.curves) || wells.find(w => w.curves); if (first) await openWell(first.id); else $("emptyMsg").textContent = wells.length ? "No stored trace" : "No .pld files"; }
  }

  // ---------------------------------------------------------------- actions
  async function guard(fn) { if (busy) return; busy = true; renderHeader(); try { return await fn(); } finally { busy = false; if (st) renderHeader(); } }
  const openWell = id => guard(async () => { applyState(await post("open", {id: id})); await cv.open(st); });
  const pickCurve = i => guard(async () => { applyState(await post("curve", {index: i})); await cv.open(st); });
  const toggleReviewed = () => guard(async () => { applyState(await post("review", {done: !st.is_reviewed})); });
  function nextSpot() {
    if (st && st.spots && st.spots.length) { const s = cv.nextSpot(); if (s) { Shell.toast(s.why); return; } }
    const nextWell = wells.find(w => (!st || w.id !== st.well.id) && w.curves && w.reviewed < w.curves);
    if (nextWell) { openWell(nextWell.id); Shell.toast("Jumped to next worst well: " + nextWell.name); }
  }
  function history(what) {
    return guard(async () => { const r = await post(what); applyState(r); await cv.update(r); });
  }
  async function saveLas() {
    if (!st || busy) return; busy = true; const btn = $("mainBtn"), label = btn.textContent; btn.disabled = true; btn.classList.add("saving");
    try {
      let j = (await post("save")).job, wait = 40;
      while (j.state === "running") {
        Shell.progress(j.n, j.N, j.message || ""); btn.textContent = "Updating… " + pctText(j.n, j.N);
        await new Promise(r => setTimeout(r, wait)); wait = Math.min(250, wait * 2); j = await Shell.api("GET", "/shell/api/jobs/" + j.id);
      }
      if (j.state === "error") { Shell.progress(j.n, j.N, "✗ " + j.error); throw new Error(j.error); }
      Shell.progress(j.N, j.N, "LAS updated"); setTimeout(() => Shell.progress(), 2500);
      applyState(j.result.state); Shell.toast(j.result.failed ? "LAS updated, " + j.result.failed + " step(s) failed" : "LAS updated", !!j.result.failed);
    } catch (e) { /* shown by the bar */ } finally { busy = false; btn.classList.remove("saving"); btn.textContent = label; renderHeader(); }
  }
  async function done() {              // next unreviewed curve of this well, else the next unreviewed well
    if (!st || busy) return;
    if (!st.is_reviewed) await toggleReviewed();
    if (!st.las_current) await saveLas();
    const c = st.curves.find(x => !x.reviewed && x.i !== st.current);
    if (c) return pickCurve(c.i);
    const i = wells.findIndex(w => w.id === st.well.id);
    for (let k = 1; k <= wells.length; k++) { const w = wells[(i + k) % wells.length]; if (w.id !== st.well.id && w.curves && w.reviewed < w.curves) return openWell(w.id); }
    Shell.toast("Everything is reviewed");
  }

  cv = CurveView.create({host: $("main"), panel: $("cvPanel"), api: api, onInfo: r => { if (r.note) Shell.toast(r.note); applyState(r); cv.update(r); },
    onKey: (k, ev) => {
      if (k === "z" || k === "u") { if (st.can_undo) history("undo"); } else if (k === "y") { if (st.can_redo) history("redo"); } else if (k === "s") saveLas();
      else if (k === "n") nextSpot(); else if (k === "enter") done(); else if (k === "d") cv.setTool("dot"); else if (k === "v") cv.setTool("void"); else if (k === "w") cv.setTool("wrap");
      else if (k === "?") $("keys").hidden = !$("keys").hidden; else return false; return true; }});
  Shell.init({steps: [], onStep: () => {}});
  $("undoBtn").onclick = () => history("undo"); $("redoBtn").onclick = () => history("redo");
  $("clearBtn").onclick = () => { if (st && confirm("Remove every dot of " + st.name + "? Undo brings them back.")) history("clear"); };
  $("revertBtn").onclick = () => { if (st && confirm("Back to the automatic trace for every curve of " + st.well.name + "? Undo brings them back.")) history("revert"); };
  $("mainBtn").onclick = saveLas; $("spotBtn").onclick = nextSpot; $("revBtn").onclick = toggleReviewed; $("doneBtn").onclick = done;
  $("keysBtn").onclick = () => { $("keys").hidden = !$("keys").hidden; };
  loadWells(true);
})();
