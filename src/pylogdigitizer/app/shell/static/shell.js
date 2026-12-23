// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Larry Syu-Heng Lai
// shell.js - step rail, progress + Cancel, jobs, toasts, api(). Project independent.
"use strict";
const Shell = (() => {
  const $ = id => document.getElementById(id);
  let steps = [], cur = 0, done = new Set(), unlocked = 1, onStep = () => {};
  let activeJobId = null;

  function toast(msg, err) {
    const d = document.createElement("div"); d.textContent = msg; if (err) d.className = "e";
    $("toast").appendChild(d); setTimeout(() => d.remove(), err ? 7000 : 3500);
  }
  async function api(method, url, body) {
    const r = await fetch(url, {method, headers: {"Content-Type": "application/json"}, body: body === undefined ? undefined : JSON.stringify(body)});
    const j = (r.headers.get("content-type") || "").includes("json") ? await r.json() : null;
    if (!r.ok) { const m = (j && j.detail) || ("HTTP " + r.status); toast(m, true); throw new Error(m); }
    return j;
  }
  function formatProgress(n, N, msg, stage, stages) {
    const pct = Math.round(100 * Math.min(n, N) / Math.max(1, N));
    const st = (stages && stages > 1) ? `Stage ${stage || 1}/${stages} · ` : (stage ? `Stage ${stage}/${stages || 1} · ` : "");
    return `${st}${n} / ${N} (${pct}%)` + (msg ? " · " + msg : "");
  }
  function progress(n, N, msg, opts = {}) {
    const on = N != null;
    const state = opts.state || "";
    const pct = on ? Math.round(100 * Math.min(n, N) / Math.max(1, N)) : 0;
    const txt = on ? formatProgress(n, N, msg, opts.stage, opts.stages) : "";
    if ($("prog")) {
      $("prog").classList.toggle("on", on);
      $("prog").classList.toggle("err", state === "error");
      $("prog").firstElementChild.style.width = pct + "%";
    }
    if ($("progtxt")) {
      $("progtxt").classList.toggle("err", state === "error");
      $("progtxt").textContent = txt;
    }
    const jb = $("jobBox");
    if (jb) {
      jb.classList.toggle("on", on);
      jb.classList.toggle("err", state === "error");
      jb.classList.toggle("cancelled", state === "cancelled");
      const jp = $("jobProg");
      if (jp) jp.firstElementChild.style.width = pct + "%";
      if ($("jobTxt")) $("jobTxt").textContent = txt;
      if ($("cancelBtn")) $("cancelBtn").hidden = !(on && state === "running" && activeJobId);
    }
  }
  async function cancelActiveJob() {
    if (!activeJobId) return;
    const jid = activeJobId;
    if ($("cancelBtn")) $("cancelBtn").disabled = true;
    try { await api("POST", "/shell/api/jobs/" + jid + "/cancel"); } catch (e) {}
  }
  // POST url -> {job:{id}}; poll until done, cancelled, or error.
  async function runJob(url, body, label) {
    busy(true);
    try {
      let j = (await api("POST", url, body)).job, wait = 40;
      activeJobId = j.id;
      if ($("cancelBtn")) $("cancelBtn").disabled = false;
      while (j.state === "running") {
        progress(j.n, j.N, j.message || label, {stage: j.stage, stages: j.stages, state: "running"});
        await new Promise(r => setTimeout(r, wait)); wait = Math.min(250, wait * 2);
        j = await api("GET", "/shell/api/jobs/" + j.id);
      }
      activeJobId = null;
      if (j.state === "cancelled") {
        progress(j.n, j.N, "○ Cancelled", {stage: j.stage, stages: j.stages, state: "cancelled"});
        toast("Cancelled");
        const err = new Error("Cancelled"); err.cancelled = true; throw err;
      }
      if (j.state === "error") {
        const msg = String(j.error || "").replace(/^(UserError|ValueError|RuntimeError): /, "");
        progress(j.n, j.N, "⚠ Stopped: " + msg, {stage: j.stage, stages: j.stages, state: "error"});
        toast(msg, true); throw new Error(msg);
      }
      progress(j.N, j.N, "✓ " + (label || j.title) + ` · ${j.seconds} s`, {stage: j.stage, stages: j.stages, state: "done"});
      setTimeout(() => { if (!activeJobId) progress(); }, 2500);
      return j.result;
    } finally {
      activeJobId = null;
      busy(false);
    }
  }
  function busy(b) {
    document.body.style.cursor = b ? "progress" : "";
    document.querySelectorAll("button.main, button.primary").forEach(x => {
      if (b) {
        x.dataset.wasDisabled = x.disabled ? "1" : "0";
        x.dataset.busy = "1";
        x.disabled = true;
      } else {
        x.dataset.busy = "";
        if (x.dataset.wasDisabled === "0") x.disabled = false;
        delete x.dataset.wasDisabled;
      }
    });
  }
  function renderRail() {
    $("rail").innerHTML = "<ol>" + steps.map((s, i) => {
      const cls = [i === cur ? "cur" : "", done.has(i) ? "done" : "", i >= unlocked ? "locked" : ""].filter(Boolean).join(" ");
      return `<li data-i="${i}" ${s.hidden ? "hidden" : ""} class="${cls}">${s.title}</li>`;
    }).join("") + "</ol>";
    $("rail").querySelectorAll("li").forEach(li => li.onclick = () => { const i = +li.dataset.i; if (i < unlocked) go(i); });
  }
  function go(i) { cur = i; renderRail(); onStep(i, steps[i]); }
  function complete(i, next = true) { done.add(i); unlocked = Math.max(unlocked, i + 2); if (next && i + 1 < steps.length) go(i + 1); else renderRail(); }
  function reset(fromStep) { [...done].forEach(i => { if (i >= fromStep) done.delete(i); }); unlocked = Math.min(unlocked, fromStep + 1); renderRail(); }
  function help(html) { if ($("help")) $("help").innerHTML = html; }
  function init(o) {
    steps = o.steps; onStep = o.onStep; renderRail();
    if ($("cancelBtn")) $("cancelBtn").onclick = cancelActiveJob;
    if ($("quitBtn")) $("quitBtn").onclick = async () => {
      if (!confirm("Quit the app? Unexported work is lost.")) return;
      try { await api("POST", "/shell/api/quit"); } catch (e) {}
      document.body.innerHTML = "<p style='padding:40px'>Stopped. You can close this tab.</p>";
    };
  }
  return {init, go, complete, reset, api, runJob, cancelActiveJob, toast, progress, help, $, get cur() { return cur; }, get unlocked() { return unlocked; }};
})();
