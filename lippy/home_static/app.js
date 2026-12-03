/* Lippy Home window UI. Talks to Python only through window.lippyBridge (docs/HOME_API.md). */
(function () {
  "use strict";

  const B = window.lippyBridge;
  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));

  /* ---------- Icons (inline SVG, 16px grid, stroke) ---------- */
  const P = (d) => `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${d}</svg>`;
  const ICONS = {
    home: P('<path d="M2.5 7.2 8 2.8l5.5 4.4V13a.8.8 0 0 1-.8.8H10V10H6v3.8H3.3a.8.8 0 0 1-.8-.8z"/>'),
    history: P('<circle cx="8" cy="8" r="5.6"/><path d="M8 4.8V8l2.2 1.4"/>'),
    book: P('<path d="M3 3.2c0-.6.4-1 1-1h8.5v10.3H4a1 1 0 0 0-1 1z"/><path d="M3 13.5a1 1 0 0 0 1 1h8.5v-2"/><path d="M6 5.2h4"/>'),
    snippet: P('<path d="M5 4.5 1.8 8 5 11.5M11 4.5 14.2 8 11 11.5M9.2 3 6.8 13"/>'),
    style: P('<path d="M3 13l1-3.4L10.9 2.7a1.3 1.3 0 0 1 1.9 0l.5.5a1.3 1.3 0 0 1 0 1.9L6.4 12z"/><path d="M9.6 4l2.4 2.4"/>'),
    heart: P('<path d="M8 13.3S2.3 10 2.3 6.1A2.9 2.9 0 0 1 8 4.8a2.9 2.9 0 0 1 5.7 1.3C13.7 10 8 13.3 8 13.3z"/>'),
    gear: P('<path d="M6.96 3.36L7.11 1.76L8.89 1.76L9.04 3.36A4.75 4.75 0 0 1 10.55 3.99L11.78 2.96L13.04 4.22L12.01 5.45A4.75 4.75 0 0 1 12.64 6.96L14.24 7.11L14.24 8.89L12.64 9.04A4.75 4.75 0 0 1 12.01 10.55L13.04 11.78L11.78 13.04L10.55 12.01A4.75 4.75 0 0 1 9.04 12.64L8.89 14.24L7.11 14.24L6.96 12.64A4.75 4.75 0 0 1 5.45 12.01L4.22 13.04L2.96 11.78L3.99 10.55A4.75 4.75 0 0 1 3.36 9.04L1.76 8.89L1.76 7.11L3.36 6.96A4.75 4.75 0 0 1 3.99 5.45L2.96 4.22L4.22 2.96L5.45 3.99A4.75 4.75 0 0 1 6.96 3.36Z"/><circle cx="8" cy="8" r="2"/>'),
    help: P('<circle cx="8" cy="8" r="5.8"/><path d="M6.3 6.3a1.8 1.8 0 0 1 3.5.5c0 1.2-1.8 1.5-1.8 2.6"/><circle cx="8" cy="11.4" r=".3" fill="currentColor"/>'),
    copy: P('<rect x="5.2" y="5.2" width="8" height="8.6" rx="1.6"/><path d="M10.8 5.2V3.6A1.4 1.4 0 0 0 9.4 2.2H4A1.6 1.6 0 0 0 2.4 3.8v5.4a1.4 1.4 0 0 0 1.4 1.4h1.4"/>'),
    paste: P('<path d="M5.5 3H4.2A1.2 1.2 0 0 0 3 4.2v8.6A1.2 1.2 0 0 0 4.2 14h7.6a1.2 1.2 0 0 0 1.2-1.2V4.2A1.2 1.2 0 0 0 11.8 3h-1.3"/><rect x="5.5" y="1.8" width="5" height="2.6" rx=".8"/><path d="M8 7v4.4M6.2 9.6 8 11.4l1.8-1.8"/>'),
    trash: P('<path d="M2.8 4.3h10.4M6.2 4.3V2.8h3.6v1.5M4.2 4.3l.6 8.6a1.2 1.2 0 0 0 1.2 1.1h4a1.2 1.2 0 0 0 1.2-1.1l.6-8.6"/>'),
    flag: P('<path d="M3.5 14V2.5M3.5 3h8l-1.6 3 1.6 3h-8"/>'),
    doc: P('<path d="M9.2 1.8H4.4a1.2 1.2 0 0 0-1.2 1.2v10a1.2 1.2 0 0 0 1.2 1.2h7.2a1.2 1.2 0 0 0 1.2-1.2V5.4z"/><path d="M9.2 1.8v3.6h3.6M5.6 8.6h4.8M5.6 11h3.2"/>'),
    x: P('<path d="M4 4l8 8M12 4l-8 8"/>'),
    check: '<svg viewBox="0 0 10 10" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.2 5.2 4.2 7.2 7.8 3"/></svg>',
    search: P('<circle cx="7" cy="7" r="4.6"/><path d="M10.4 10.4 14 14"/>'),
    plus: P('<path d="M8 3v10M3 8h10"/>'),
    mic: P('<rect x="2.5" y="4" width="11" height="8" rx="2"/><circle cx="8" cy="8" r="2.2"/><circle cx="12" cy="5.6" r=".3" fill="currentColor"/>'),
    spark: P('<path d="M8 2v3M8 11v3M2 8h3M11 8h3M4 4l1.8 1.8M10.2 10.2 12 12M12 4l-1.8 1.8M5.8 10.2 4 12"/>'),
    alert: P('<path d="M8 2.2 14.2 13H1.8z"/><path d="M8 6.5v3"/><circle cx="8" cy="11.3" r=".3" fill="currentColor"/>'),
    done: P('<circle cx="8" cy="8" r="5.8"/><path d="M5.5 8.2 7.2 9.8 10.6 6.3"/>'),
    lips: '<svg viewBox="0 0 40 40" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true"><path d="M5 20.5c3-5.4 6.9-8 9.8-7.5 1.6.3 3.1 1.2 5.2 1.2s3.6-.9 5.2-1.2c2.9-.5 6.8 2.1 9.8 7.5-3 5-7.9 7.8-15 7.8S8 25.5 5 20.5z"/><path d="M6.6 20.7c4.4 1.1 8.8 1.6 13.4 1.6s9-.5 13.4-1.6"/></svg>',
    // 24 px glyphs for the live status (SF Symbols-like: mouth, checkmark, exclamation, pause)
    mouth: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M2.6 11.9C4.5 8.6 6.9 6.9 8.8 7.2c1 .2 2 .8 3.2.8s2.2-.6 3.2-.8c1.9-.3 4.3 1.4 6.2 4.7-3-.4-6.2-.6-9.4-.6s-6.4.2-9.4.6z"/><path d="M2.6 12.9c3-.4 6.2-.4 9.4-.4s6.4 0 9.4.4c-2 3.1-5.4 4.7-9.4 4.7s-7.4-1.6-9.4-4.7z"/></svg>',
    tick: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6.5 12.4 10.3 16 17.5 8.4"/></svg>',
    bang: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true"><path d="M12 6.5v7"/><circle cx="12" cy="17.4" r=".4" fill="currentColor"/></svg>',
    pause: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="7" y="6" width="3.4" height="12" rx="1.2"/><rect x="13.6" y="6" width="3.4" height="12" rx="1.2"/></svg>',
    dots: '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><circle cx="7" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="17" cy="12" r="1.6"/></svg>',
    chev: P('<path d="M6 3.5 10.5 8 6 12.5"/>'),
  };
  const icon = (name) => `<span class="ico">${ICONS[name] || ""}</span>`;
  function hydrateIcons(root) { $$("[data-icon]", root).forEach((n) => { n.innerHTML = ICONS[n.dataset.icon] || ""; }); }

  /* ---------- Helpers ---------- */
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  /* Learning from use (tune.status .learn = lippy/learn.py home_summary): the last improvement and
     each kept re-tune's held-out error rate before -> after (each measured on its own held-out set). */
  const learnLines = (L) => {
    if (!L) return "";
    const pct = (x) => Math.round((x || 0) * 100) + "%";
    const kept = (L.trend || []).filter((r) => r.kept && r.new != null).slice(-3).reverse();
    const runs = kept.map((r) => `${esc((r.date || "").slice(5, 10))}: ${pct(r.prev != null ? r.prev : r.base)} → ${pct(r.new)}`).join(" · ");
    const saved = `${L.count} dictation${L.count === 1 ? "" : "s"} saved for learning (${esc(L.size || "")})`;
    return `<p>${esc(L.improvement_line || "")}${L.improvement_line ? " " : ""}${saved}.</p>` +
      (runs ? `<p>Error rate per tune-up: ${runs}</p>` : "");
  };
  const nf = new Intl.NumberFormat();
  const fmtNum = (n) => (n == null ? "–" : nf.format(Math.round(n)));
  function fmtCompact(n) {
    if (n == null) return "–";
    if (n >= 100000) return Math.round(n / 1000) + "k";
    if (n >= 10000) return (n / 1000).toFixed(1).replace(/\.0$/, "") + "k";
    return nf.format(Math.round(n));
  }
  function fmtMinutes(min) {
    if (min == null) return { v: "–", u: "" };
    min = Math.round(min);
    if (min < 60) return { v: String(min), u: "min" };
    const h = Math.floor(min / 60), m = min % 60;
    return { v: String(h), u: m ? `h ${m}m` : "h" };
  }
  const timeFmt = new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" });
  const dayFmt = new Intl.DateTimeFormat(undefined, { weekday: "long", month: "long", day: "numeric" });
  const fmtTime = (t) => timeFmt.format(new Date(t * 1000));
  function startOfDay(d) { const x = new Date(d); x.setHours(0, 0, 0, 0); return x; }
  function dayLabel(t) {
    const d = startOfDay(t * 1000).getTime();
    const today = startOfDay(Date.now()).getTime();
    if (d === today) return "Today";
    if (d === today - 86400000) return "Yesterday";
    return dayFmt.format(new Date(t * 1000));
  }
  const isToday = (t) => startOfDay(t * 1000).getTime() === startOfDay(Date.now()).getTime();
  function partOfDay(t) {
    const h = new Date(t * 1000).getHours();
    return h < 12 ? "Morning" : h < 17 ? "Afternoon" : "Evening";
  }
  function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
  const store = {
    get(k) { try { return localStorage.getItem("lippy." + k); } catch (e) { return null; } },
    set(k, v) { try { localStorage.setItem("lippy." + k, v); } catch (e) {} },
  };

  // App avatar: a stable colour per app name.
  const APP_COLORS = { Terminal: "#2b2b30", Cursor: "#3b3f8f", Slack: "#5b2a5e", Chrome: "#2f6fd1", Mail: "#2b7de9", Notes: "#c79a18", Safari: "#1f8ce6", Xcode: "#2d6be0" };
  function appColor(name) {
    if (APP_COLORS[name]) return APP_COLORS[name];
    let h = 0; for (const c of String(name)) h = (h * 31 + c.charCodeAt(0)) % 360;
    return `hsl(${h} 38% 42%)`;
  }
  const appBadge = (name) => `<i style="background:${appColor(name)}" aria-hidden="true">${esc((name || "?").slice(0, 1).toUpperCase())}</i>`;

  /* ---------- Toasts + bridge wrapper ---------- */
  function toast(msg, kind) {
    const host = $("#toasts");
    const n = document.createElement("div");
    n.className = "toast" + (kind === "error" ? " error" : "");
    n.innerHTML = (kind === "error" ? icon("alert") : icon("done")) + `<span>${esc(msg)}</span>`;
    if (kind === "error") n.setAttribute("role", "alert");
    host.appendChild(n);
    while (host.children.length > 3) host.firstChild.remove();
    setTimeout(() => { n.classList.add("out"); setTimeout(() => n.remove(), 220); }, kind === "error" ? 5200 : 2400);
  }

  async function api(method, params, opts) {
    try {
      return await B.call(method, params || {});
    } catch (err) {
      const msg = (err && err.message) || "Something went wrong.";
      if (!(opts && opts.quiet)) toast(msg, "error");
      console.warn("[lippy]", method, err);
      throw err;
    }
  }
  const run = (action) => api("actions.run", { action });

  function confirmDialog({ title, body, ok }) {
    const d = $("#confirm");
    $("#confirm-title").textContent = title;
    $("#confirm-body").textContent = body;
    $("#confirm-ok").textContent = ok;
    return new Promise((resolve) => {
      const onClose = () => { d.removeEventListener("close", onClose); resolve(d.returnValue === "ok"); };
      d.addEventListener("close", onClose);
      d.returnValue = "";
      if (d.showModal) d.showModal(); else resolve(window.confirm(title));
      setTimeout(() => $(".btn-quiet", d).focus(), 0);
    });
  }

  /* ---------- Global state ---------- */
  const S = {
    info: null,
    page: null,
    pill: { state: "idle", text: "" },
    model: null,
    cleanup: [],
  };

  /* ---------- Live status (mirrors the pill) ----------
     Pill states (app.AppState) -> what the card shows:
       idle -> idle, listening -> listening (or no_face when the payload says the face is lost),
       thinking -> thinking, preview / confirm -> waiting, sent -> done (green check), error -> error.
     Model download and paused dictation take precedence. */
  const GLYPH = { idle: "mouth", listening: "mouth", no_face: "mouth", thinking: "none", waiting: "dots", done: "tick", error: "bang", loading: "none", paused: "pause" };
  let doneTimer = null;
  function liveState() {
    const info = S.info || {};
    const sym = esc(info.hotkey_symbol || "⌥");
    const name = esc(info.hotkey_label || "");
    const p = S.pill || {};
    const raw = p.state || "idle";
    const faceLost = !!(p.face_lost || p.no_face || p.detail === "no_face");
    const text = p.text ? esc(p.text) : "";
    if (S.model && S.model.progress != null && S.model.progress < 1) {
      const pct = Math.round(S.model.progress * 100);
      return { state: "loading", title: "Getting ready", sub: `Downloading the lip-reading model, ${pct}%`, progress: S.model.progress };
    }
    if (info.model_ready === false) return { state: "loading", title: "Getting ready", sub: "Loading the lip-reading model. This takes a few seconds." };
    if (info.enabled === false) return { state: "paused", title: "Dictation is paused", sub: "Turn it back on from the menu bar when you're ready." };
    switch (raw) {
      case "listening":
        return faceLost
          ? { state: "no_face", title: "Can't see your mouth", sub: "Face the camera and keep your mouth in view." }
          : { state: "listening", title: "Reading your lips", sub: text && text !== "Listening…" ? text : "Mouth your sentence, then let go.", key: sym };
      case "thinking": return { state: "thinking", title: "Writing it up", sub: text || "Turning what you mouthed into text." };
      case "preview": case "confirm": return { state: "waiting", title: raw === "confirm" ? "Did you mean this?" : "Check the preview", sub: text ? `“${text}”` : "Nod to paste, shake to discard." };
      case "sent": return { state: "done", title: "Pasted", sub: text ? `“${text}”` : "It's in your app." };
      case "error": return { state: "error", title: text || "That didn't work", sub: p.detail && p.detail !== "no_face" ? esc(p.detail) : "Try again, or check Help for details." };
      default: return { state: "idle", title: "Ready when you are", sub: "Mouth a sentence at your camera and let go. Lippy types it where your cursor is.", key: sym, keyName: name };
    }
  }
  function liveHTML() {
    return `
      <section class="live" id="live" data-state="idle" aria-label="Lippy status">
        <div class="live-halo" aria-hidden="true"></div>
        <div class="live-ring" aria-hidden="true"></div>
        <div class="live-card">
          <div class="live-shimmer" aria-hidden="true"></div>
          <div class="live-icon" aria-hidden="true"><span class="live-spin"></span>${Object.keys(ICONS).filter((k) => Object.values(GLYPH).includes(k)).map((k) => `<span class="live-glyph" data-g="${k}">${ICONS[k]}</span>`).join("")}</div>
          <div class="live-body" role="status" aria-live="polite">
            <h2 class="live-title"></h2>
            <p class="live-sub"></p>
            <div class="live-progress" hidden><span></span></div>
          </div>
          <div class="live-key" hidden><span>Hold</span><kbd></kbd></div>
        </div>
      </section>`;
  }
  function paintStatus() {
    const n = $("#live");
    if (!n) return;
    const L = liveState();
    if (n.dataset.state !== L.state) {
      n.dataset.state = L.state;
      const g = GLYPH[L.state] || "mouth";
      $$(".live-glyph", n).forEach((x) => x.classList.toggle("on", x.dataset.g === g));
    } else if (!$(".live-glyph.on", n)) {
      $$(".live-glyph", n).forEach((x) => x.classList.toggle("on", x.dataset.g === (GLYPH[L.state] || "mouth")));
    }
    $(".live-title", n).innerHTML = L.title;   // already escaped
    $(".live-sub", n).innerHTML = L.sub;
    const prog = $(".live-progress", n);
    prog.hidden = L.progress == null;
    if (L.progress != null) prog.firstElementChild.style.transform = `scaleX(${Math.max(0.02, L.progress)})`;
    const key = $(".live-key", n);
    key.hidden = !(L.key && (L.state === "idle" || L.state === "listening"));
    if (L.key) $("kbd", key).innerHTML = L.key;
    // "Pasted" is a moment, not a state: fall back to idle if the app doesn't say so first.
    clearTimeout(doneTimer);
    if (L.state === "done") doneTimer = setTimeout(() => { if ((S.pill || {}).state === "sent") { S.pill = { state: "idle", text: "" }; paintStatus(); } }, 2400);
  }

  /* ---------- Setup checklist (sidebar) ---------- */
  async function loadChecklist() {
    let res;
    try { res = await api("setup.checklist", {}, { quiet: true }); } catch (e) { return; }
    const items = res.items || [];
    const done = items.filter((i) => i.done).length;
    const card = $("#setup");
    if (!items.length || done === items.length) { card.hidden = true; return; }
    card.hidden = false;
    $("#setup-count").textContent = `${done} of ${items.length}`;
    const pct = Math.round((done / items.length) * 100);
    // transform only: the bar springs to its new length
    requestAnimationFrame(() => { $("#setup-bar span").style.transform = `scaleX(${done / items.length})`; });
    $("#setup-bar").setAttribute("aria-valuenow", pct);
    const next = items.find((i) => !i.done);
    const list = $("#setup-list");
    const prev = new Map($$(".setup-item", list).map((b) => [b.dataset.id, b.dataset.done]));
    list.innerHTML = items.map((i) => `
      <li><button class="setup-item" type="button" data-id="${esc(i.id)}" data-action="${esc(i.action)}" data-done="${prev.get(i.id) === "false" && i.done ? "false" : i.done}" data-next="${i === next}" ${i.done ? 'aria-label="' + esc(i.label) + ', done"' : ""}>
        <span class="check">${ICONS.check}</span><span class="setup-label">${esc(i.label)}</span>${i.done ? "" : `<span class="chev">${ICONS.chev}</span>`}
      </button></li>`).join("");
    // a step that just finished: let its check pop in
    requestAnimationFrame(() => items.forEach((i) => { if (i.done) { const b = list.querySelector(`[data-id="${CSS.escape(i.id)}"]`); if (b) b.dataset.done = "true"; } }));
  }

  /* ---------- Shared: history rows ---------- */
  function rowHTML(h) {
    const chip = h.status ? `<span class="chip" data-s="${esc(h.status)}">${esc(h.status[0].toUpperCase() + h.status.slice(1))}</span>` : "";
    return `
      <li class="row" data-id="${esc(h.id)}" data-status="${esc(h.status)}">
        <time class="row-time" datetime="${new Date(h.t * 1000).toISOString()}">${esc(fmtTime(h.t))}</time>
        <div class="row-body">
          <div class="row-text">${esc(h.text || h.raw || "")}</div>
          <div class="row-meta">
            ${h.app ? `<span class="app-tag">${appBadge(h.app)}${esc(h.app)}</span>` : ""}
            ${chip}
            ${h.edited ? '<span class="edited">Edited</span>' : ""}
          </div>
        </div>
        <div class="row-actions">
          <button class="icon-btn" type="button" data-row="copy" aria-label="Copy" title="Copy">${icon("copy")}</button>
          <button class="icon-btn" type="button" data-row="repaste" aria-label="Paste again" title="Paste again">${icon("paste")}</button>
          <button class="icon-btn" type="button" data-row="delete" aria-label="Delete" title="Delete">${icon("trash")}</button>
        </div>
      </li>`;
  }

  function skeletonRows(n) {
    let s = '<ul class="rows" aria-hidden="true">';
    for (let i = 0; i < n; i++) s += `<li class="skel-row"><span class="skel" style="height:12px;width:44px;margin-top:4px"></span><span><span class="skel" style="display:block;height:12px;width:${60 + ((i * 17) % 35)}%"></span><span class="skel" style="display:block;height:10px;width:90px;margin-top:10px"></span></span></li>`;
    return s + "</ul>";
  }

  // Delegated row actions; onDeleted(id) lets pages update their state.
  function bindRowActions(root, onDeleted) {
    root.addEventListener("click", async (e) => {
      const btn = e.target.closest("[data-row]");
      if (!btn) return;
      const row = btn.closest(".row");
      const id = row.dataset.id;
      const act = btn.dataset.row;
      try {
        if (act === "copy") { await api("history.copy", { id }); toast("Copied to clipboard"); }
        else if (act === "repaste") { await api("history.repaste", { id }); toast("Pasted again"); }
        else if (act === "delete") {
          await api("history.delete", { id });
          row.classList.add("leaving");
          setTimeout(() => { const ul = row.parentElement; row.remove(); if (onDeleted) onDeleted(id, ul); }, 200);
        }
      } catch (err) { /* toast already shown */ }
    });
  }

  function emptyHTML({ ico, title, body, action, extra }) {
    return `<div class="empty"><div class="empty-ico">${ICONS[ico] || ICONS.mouth}</div><h3>${esc(title)}</h3><p>${body}</p>${extra || ""}${action || ""}</div>`;
  }
  function greeting() {
    const h = new Date().getHours();
    return h < 5 ? "Working late" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
  }

  /* ---------- Pages ---------- */
  const pages = {};

  /* Home */
  pages.home = {
    title: "Home",
    async mount(view) {
      view.innerHTML = `
        <header class="page-head">
          <div>
            <h1 class="page-title">${greeting()}</h1>
          </div>
        </header>
        <div class="home-grid">
          <div class="home-main">
            <div class="home-top">
              ${liveHTML()}
              <div id="hero-slot"></div>
            </div>
            <section aria-labelledby="today-title">
              <div class="list-head">
                <h2 class="label" id="today-title">Today</h2>
                <button class="btn btn-quiet" type="button" data-go="history">See all history</button>
              </div>
              <div id="today">${skeletonRows(4)}</div>
            </section>
          </div>
          <aside class="card stats" id="stats" aria-label="Your stats">${statsSkeleton()}</aside>
        </div>`;
      paintStatus();
      view.querySelector("[data-go]").addEventListener("click", () => go("history"));
      bindRowActions($("#today"), () => { this.items = this.items.filter((h) => $$(".row", $("#today")).some((r) => r.dataset.id === h.id)); if (!this.items.length) this.paintToday(); });
      this.items = [];
      await Promise.all([this.loadHero(), this.loadStats(), this.loadToday()]);
    },

    /* Hero card: tune status */
    tune: null,
    async loadHero() {
      try { this.tune = await api("tune.status", {}, { quiet: true }); } catch (e) { this.tune = null; }
      this.paintHero();
    },
    paintHero() {
      const slot = $("#hero-slot");
      if (!slot) return;
      const t = this.tune || {};
      const key = t.exists ? "tuned" : "untuned";
      if (!t.training && store.get("hero.dismissed") === key) { slot.innerHTML = ""; return; }
      let body;
      if (t.training) {
        const pct = Math.round((t.progress || 0) * 100);
        body = `
          <span class="tune-ico">${icon("spark")}</span>
          <h2>Learning how you mouth words</h2>
          <p>Keep using your Mac. Lippy tunes in the background and switches over when it's ready.</p>
          <div class="tune-progress">
            <div class="tune-bar" role="progressbar" aria-label="Tuning progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><span style="transform:scaleX(${(t.progress || 0).toFixed(3)})"></span></div>
            <div class="tune-meta"><span id="tune-msg">${esc(t.message || "Working…")}</span><b id="tune-pct">${pct}%</b></div>
          </div>`;
      } else if (t.exists) {
        body = `
          <button class="icon-btn tune-close" type="button" data-hero="dismiss" aria-label="Dismiss">${icon("x")}</button>
          <span class="tune-ico">${icon("done")}</span>
          <h2>${t.enabled === false ? "Your tuned model is switched off" : "Lippy is tuned to your lips"}</h2>
          <p>${esc(t.message && t.message !== "Tuned to you" ? t.message : "Each set of sentences you record makes it a little sharper. Tune again after recording more.")}</p>
          ${learnLines(t.learn)}
          <div class="tune-actions">
            <button class="btn" type="button" data-hero="record">${icon("mic")}Record sentences</button>
            ${t.learn ? `<button class="btn" type="button" data-hero="practice">Practice my words</button>` : ""}
            <button class="btn btn-quiet" type="button" data-hero="tune">Tune again</button>
          </div>`;
      } else {
        body = `
          <button class="icon-btn tune-close" type="button" data-hero="dismiss" aria-label="Dismiss">${icon("x")}</button>
          <span class="tune-ico">${icon("spark")}</span>
          <h2>Tune Lippy to your lips</h2>
          <p>Record a few sentences, then tune. Lippy learns how your mouth moves, on this Mac, in about five minutes.</p>
          <div class="tune-actions">
            <button class="btn btn-primary" type="button" data-hero="tune">Tune now</button>
            <button class="btn" type="button" data-hero="record">${icon("mic")}Record sentences</button>
          </div>`;
      }
      slot.innerHTML = `<section class="card tune${t.exists && !t.training ? " tuned" : ""}" aria-label="Personal tune-up">${body}</section>`;
      slot.onclick = async (e) => {
        const b = e.target.closest("[data-hero]");
        if (!b) return;
        const a = b.dataset.hero;
        if (a === "dismiss") { store.set("hero.dismissed", key); const c = slot.firstElementChild; c.style.transition = "opacity .18s, transform .18s"; c.style.opacity = "0"; c.style.transform = "scale(.98)"; setTimeout(() => this.paintHero(), 180); return; }
        if (a === "record") { try { await run("open_recorder"); } catch (err) {} return; }
        if (a === "practice") { try { await run("practice_words"); } catch (err) {} return; }
        if (a === "tune") {
          b.disabled = true;
          try {
            await run("tune_now");
            this.tune = { ...(this.tune || {}), training: true, progress: 0, message: "Starting…" };
            this.paintHero();
          } catch (err) { b.disabled = false; }
        }
      };
    },
    onTune(ev) {
      if (!this.tune) this.tune = {};
      if (ev.done) {
        this.loadHero();
        if (ev.auto && !ev.improved) return;   // a background re-tune that kept the current model: no toast
        toast(ev.improved === false ? "Tune-up finished. Your current model was already the better one." : "Tune-up finished. Lippy is tuned to you.");
        return;
      }
      const was = this.tune.training;
      Object.assign(this.tune, { training: true, progress: ev.progress, message: ev.message });
      const bar = $("#hero-slot .tune-bar");
      if (!was || !bar) { this.paintHero(); return; }
      const pct = Math.round((ev.progress || 0) * 100);
      bar.firstElementChild.style.transform = `scaleX(${(ev.progress || 0).toFixed(3)})`;
      bar.setAttribute("aria-valuenow", pct);
      $("#tune-pct").textContent = pct + "%";
      if (ev.message) $("#tune-msg").textContent = ev.message;
    },

    /* Stats */
    async loadStats() {
      let s;
      try { s = await api("stats.summary", {}, { quiet: true }); }
      catch (e) { const n = $("#stats"); if (n) n.innerHTML = `<div class="stat"><div class="stat-name">Stats aren't available right now.</div></div>`; return; }
      const n = $("#stats");
      if (!n) return;
      const saved = fmtMinutes(s.time_saved_min);
      const ftr = s.first_time_right;
      n.innerHTML = `
        <div class="stat">
          <div class="stat-num">${fmtNum(s.total_words)}</div>
          <div class="stat-name">words read off your lips</div>
        </div>
        <div class="stat stat-row">
          <div>
            <div class="stat-num">${esc(saved.v)}<small>${esc(saved.u)}</small></div>
            <div class="stat-name">time saved</div>
          </div>
          <div>
            <div class="stat-num">${fmtNum(s.streak_days)}<small>${s.streak_days === 1 ? "day" : "days"}</small></div>
            <div class="stat-name">streak</div>
          </div>
        </div>
        <div class="stat">
          <div class="ftr">
            <span class="stat-name" style="margin:0">Read right first time</span>
            <span class="ftr-num">${ftr == null ? "–" : Math.round(ftr * 100) + "%"}</span>
          </div>
          ${ftr == null ? '<div class="stat-name" style="margin-top:4px">Shows after 10 dictations</div>' : `<div class="meter" role="meter" aria-label="Read right first time" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(ftr * 100)}"><span style="transform:scaleX(${ftr.toFixed(3)})"></span></div>`}
        </div>
        <div class="stat chart">
          <div class="chart-head"><h2 class="label">This week</h2><span>${s.avg_wpm ? Math.round(s.avg_wpm) + " wpm avg" : ""}</span></div>
          ${(s.last_7_days || []).some((d) => d.words) ? barChart(s.last_7_days) + `<div class="chart-tip" id="chart-tip" aria-live="polite">${fmtNum(s.words_today)} ${s.words_today === 1 ? "word" : "words"} today</div>` : '<p class="stat-name">Your week fills in as you dictate.</p>'}
        </div>`;
      const tip = $("#chart-tip");
      if (!tip) return;
      const base = tip.textContent;
      $$(".bar-hit", n).forEach((r) => {
        const show = () => { tip.textContent = r.getAttribute("aria-label"); };
        r.addEventListener("mouseenter", show); r.addEventListener("focus", show);
        r.addEventListener("mouseleave", () => { tip.textContent = base; });
        r.addEventListener("blur", () => { tip.textContent = base; });
      });
    },

    /* Today's dictations */
    async loadToday() {
      try {
        const res = await api("history.list", { limit: 100 }, { quiet: true });
        this.items = (res.items || []).filter((h) => isToday(h.t));
      } catch (e) {
        const n = $("#today");
        if (n) n.innerHTML = emptyHTML({ ico: "alert", title: "Couldn't load today's dictations", body: "Lippy didn't answer. Try again in a moment.", action: '<button class="btn btn-sm" type="button" id="retry-today">Try again</button>' });
        const r = $("#retry-today"); if (r) r.onclick = () => this.loadToday();
        return;
      }
      this.paintToday();
    },
    paintToday(freshId) {
      const n = $("#today");
      if (!n) return;
      if (!this.items.length) {
        const sym = esc((S.info && S.info.hotkey_symbol) || "⌥");
        n.innerHTML = emptyHTML({ ico: "mouth", title: "Nothing dictated yet today", body: "Your dictations from today show up here, so you can copy or paste one again.",
          extra: `<div class="empty-steps" aria-label="How to dictate"><span><b>1</b>Hold <kbd>${sym}</kbd></span><span><b>2</b>Mouth a sentence</span><span><b>3</b>Let go</span></div>` });
        return;
      }
      const groups = [];
      this.items.forEach((h) => {
        const g = partOfDay(h.t);
        if (!groups.length || groups[groups.length - 1].name !== g) groups.push({ name: g, items: [] });
        groups[groups.length - 1].items.push(h);
      });
      n.innerHTML = groups.map((g) => `<div class="group"><h3 class="group-title">${g.name}</h3><ul class="rows">${g.items.map(rowHTML).join("")}</ul></div>`).join("");
      if (freshId) { const r = n.querySelector(`.row[data-id="${CSS.escape(freshId)}"]`); if (r) r.classList.add("fresh"); }
    },
    onHistory(item) {
      if (!item || !isToday(item.t)) return;
      this.items = [item, ...this.items.filter((h) => h.id !== item.id)];
      this.paintToday(item.id);
    },
    onStats() { this.loadStats(); },
  };

  function statsSkeleton() {
    return `<div class="stat"><span class="skel" style="display:block;height:34px;width:60%"></span><span class="skel" style="display:block;height:10px;width:70%;margin-top:12px"></span></div>
      <div class="stat"><span class="skel" style="display:block;height:28px;width:80%"></span></div>
      <div class="stat"><span class="skel" style="display:block;height:12px;width:90%"></span></div>
      <div class="stat"><span class="skel" style="display:block;height:80px;width:100%"></span></div>`;
  }

  function barChart(days) {
    const W = 232, H = 92, top = 6, bottom = 20, gap = 8;
    const n = Math.max(days.length, 1);
    const bw = (W - gap * (n - 1)) / n;
    const max = Math.max(1, ...days.map((d) => d.words || 0));
    const todayKey = (() => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; })();
    const wd = new Intl.DateTimeFormat(undefined, { weekday: "narrow" });
    const wdLong = new Intl.DateTimeFormat(undefined, { weekday: "long" });
    let s = `<svg viewBox="0 0 ${W} ${H}" role="group" aria-label="Words per day, last 7 days" preserveAspectRatio="none">
      <defs><linearGradient id="chrome-bar" x1="0" y1="1" x2="0" y2="0">
        <stop offset="0" style="stop-color:var(--c2)"/><stop offset=".5" style="stop-color:var(--c3)"/><stop offset="1" style="stop-color:var(--c4)"/>
      </linearGradient></defs>`;
    s += `<line class="zero" x1="0" x2="${W}" y1="${H - bottom + 0.5}" y2="${H - bottom + 0.5}"/>`;
    days.forEach((d, i) => {
      const x = i * (bw + gap);
      const h = d.words ? Math.max(3, ((H - top - bottom) * d.words) / max) : 2;
      const y = H - bottom - h;
      const [yy, mm, dd] = d.date.split("-").map(Number);
      const date = new Date(yy, mm - 1, dd);
      const today = d.date === todayKey;
      const label = `${today ? "Today" : wdLong.format(date)}: ${fmtNum(d.words)} words, ${fmtNum(d.dictations)} dictations`;
      s += `<rect class="bar-hit" x="${x}" y="0" width="${bw}" height="${H - bottom}" tabindex="0" aria-label="${esc(label)}"><title>${esc(label)}</title></rect>`;
      s += `<rect class="bar${today && d.words ? " today" : ""}${d.words ? " has" : ""}" x="${x}" y="${y}" width="${bw}" height="${h}" rx="3"/>`;
      s += `<text x="${x + bw / 2}" y="${H - 4}" class="${today ? "today" : ""}">${esc(wd.format(date))}</text>`;
    });
    return s + "</svg>";
  }

  /* History */
  pages.history = {
    title: "History",
    async mount(view) {
      this.q = { query: "", app: "", status: "" };
      this.items = [];
      this.more = false;
      view.innerHTML = `
        <header class="page-head">
          <div>
            <h1 class="page-title">History</h1>
            <p class="page-sub">Everything Lippy has read off your lips. It stays on this Mac.</p>
          </div>
          <button class="btn" type="button" id="clear-all">${icon("trash")}Clear all</button>
        </header>
        <div class="toolbar" role="search">
          <label class="search"><span class="ico">${ICONS.search}</span><input class="input" id="h-q" type="search" placeholder="Search your dictations" aria-label="Search your dictations" autocomplete="off" spellcheck="false"></label>
          <select class="select" id="h-app" aria-label="Filter by app"><option value="">All apps</option></select>
          <select class="select" id="h-status" aria-label="Filter by result">
            <option value="">Any result</option>
            <option value="pasted">Pasted</option><option value="copied">Copied</option>
            <option value="discarded">Discarded</option><option value="timed out">Timed out</option><option value="failed">Failed</option>
          </select>
        </div>
        <div id="h-list">${skeletonRows(6)}</div>
        <div class="load-more" id="h-more" hidden><button class="btn" type="button">Load more</button></div>`;
      const reload = () => this.load(false);
      $("#h-q").addEventListener("input", debounce((e) => { this.q.query = e.target.value.trim(); reload(); }, 220));
      $("#h-app").addEventListener("change", (e) => { this.q.app = e.target.value; reload(); });
      $("#h-status").addEventListener("change", (e) => { this.q.status = e.target.value; reload(); });
      $("#h-more button").addEventListener("click", () => this.load(true));
      $("#clear-all").addEventListener("click", () => this.clearAll());
      bindRowActions($("#h-list"), (id, ul) => {
        this.items = this.items.filter((h) => h.id !== id);
        if (ul && !ul.children.length) ul.closest(".group").remove();
        if (!this.items.length) this.paint();
      });
      this.loadApps();
      await this.load(false);
    },
    apps: new Set(),
    async loadApps() {
      // No dedicated "apps in history" method: combine the per-app style list with apps seen in results.
      try { const r = await api("styles.list", {}, { quiet: true }); (r.apps || []).forEach((a) => a.name && this.apps.add(a.name)); } catch (e) {}
      this.paintApps();
    },
    paintApps() {
      const sel = $("#h-app");
      if (!sel) return;
      const cur = sel.value;
      sel.innerHTML = '<option value="">All apps</option>' + Array.from(this.apps).sort().map((a) => `<option ${a === cur ? "selected" : ""}>${esc(a)}</option>`).join("");
    },
    async load(append) {
      const params = { limit: 50 };
      if (this.q.query) params.query = this.q.query;
      if (this.q.app) params.app = this.q.app;
      if (this.q.status) params.status = this.q.status;
      if (append && this.items.length) params.before = this.items[this.items.length - 1].t;
      const token = (this.token = {});
      const btn = $("#h-more button");
      if (append && btn) { btn.disabled = true; btn.textContent = "Loading…"; }
      let res;
      try { res = await api("history.list", params); }
      catch (e) {
        if (btn) { btn.disabled = false; btn.textContent = "Load more"; }
        if (!append) $("#h-list").innerHTML = emptyHTML({ ico: "alert", title: "Couldn't load your history", body: "Lippy didn't answer. Try again in a moment." });
        return;
      }
      if (token !== this.token || !$("#h-list")) return;
      const items = res.items || [];
      this.items = append ? this.items.concat(items) : items;
      this.more = !!res.more;
      const before = this.apps.size;
      items.forEach((h) => h.app && this.apps.add(h.app));
      if (this.apps.size !== before) this.paintApps();
      this.paint();
      if (btn) { btn.disabled = false; btn.textContent = "Load more"; }
    },
    filtered() { return !!(this.q.query || this.q.app || this.q.status); },
    paint() {
      const n = $("#h-list");
      $("#h-more").hidden = !this.more;
      $("#clear-all").disabled = !this.items.length && !this.filtered();
      if (!this.items.length) {
        n.innerHTML = this.filtered()
          ? emptyHTML({ ico: "search", title: "No dictations match", body: "Try a different word, or clear the filters." })
          : emptyHTML({ ico: "history", title: "No history yet", body: "Your dictations show up here, newest first, so you can copy or paste one again later." });
        return;
      }
      const groups = [];
      this.items.forEach((h) => {
        const g = dayLabel(h.t);
        if (!groups.length || groups[groups.length - 1].name !== g) groups.push({ name: g, items: [] });
        groups[groups.length - 1].items.push(h);
      });
      n.innerHTML = groups.map((g) => `<div class="group"><h3 class="group-title">${esc(g.name)}</h3><ul class="rows">${g.items.map(rowHTML).join("")}</ul></div>`).join("");
    },
    async clearAll() {
      const ok = await confirmDialog({ title: "Clear all history?", body: "This deletes every dictation Lippy has saved on this Mac. Your stats reset too. This can't be undone.", ok: "Clear history" });
      if (!ok) return;
      try { await api("history.clear"); this.items = []; this.more = false; this.paint(); toast("History cleared"); } catch (e) {}
    },
    onHistory(item) {
      if (this.filtered()) return;
      this.items = [item, ...this.items.filter((h) => h.id !== item.id)];
      if (item.app && !this.apps.has(item.app)) { this.apps.add(item.app); this.paintApps(); }
      this.paint();
      const r = $(`#h-list .row[data-id="${CSS.escape(item.id)}"]`); if (r) r.classList.add("fresh");
    },
  };

  /* Dictionary */
  pages.dictionary = {
    title: "Dictionary",
    async mount(view) {
      view.innerHTML = `
        <header class="page-head"><div>
          <h1 class="page-title">Dictionary</h1>
          <p class="page-sub">Names, jargon and project words Lippy should expect. Lips look alike for many words, so a short list here goes a long way.</p>
        </div></header>
        <section class="section" aria-labelledby="w-title">
          <div class="section-head"><h2 class="label" id="w-title">Your words</h2></div>
          <div class="card chips-box">
            <div class="chips" id="words"><span class="skel" style="height:30px;width:90px;border-radius:999px"></span><span class="skel" style="height:30px;width:120px;border-radius:999px"></span><span class="skel" style="height:30px;width:70px;border-radius:999px"></span></div>
            <form class="add-word" id="add-word">
              <input class="input" id="new-word" placeholder="Add a word, like a teammate's name" aria-label="New word" autocomplete="off" spellcheck="false">
              <button class="btn" type="submit">${icon("plus")}Add</button>
            </form>
          </div>
        </section>
        <section class="section" aria-labelledby="l-title">
          <div class="section-head"><div>
            <h2 class="label" id="l-title">Learned corrections</h2>
            <p class="section-note">When you fix a dictation, Lippy remembers the fix and applies it next time.</p>
          </div></div>
          <div id="learned">${skeletonRows(3)}</div>
        </section>`;
      $("#add-word").addEventListener("submit", (e) => { e.preventDefault(); this.add(); });
      $("#words").addEventListener("click", async (e) => {
        const b = e.target.closest("[data-word]");
        if (!b) return;
        const w = b.dataset.word;
        try { await api("dictionary.remove", { word: w }); this.data.words = this.data.words.filter((x) => x !== w); this.paintWords(); toast(`Removed “${w}”`); } catch (err) {}
      });
      $("#learned").addEventListener("click", async (e) => {
        const b = e.target.closest("[data-forget]");
        if (!b) return;
        const from = b.dataset.forget;
        try { await api("learned.forget", { from }); this.data.learned = this.data.learned.filter((l) => l.from !== from); this.paintLearned(); toast("Correction forgotten"); } catch (err) {}
      });
      try { this.data = await api("dictionary.list"); } catch (e) { this.data = { words: [], learned: [] }; }
      this.data.words = this.data.words || []; this.data.learned = this.data.learned || [];
      this.paintWords(); this.paintLearned();
    },
    async add() {
      const inp = $("#new-word");
      const w = inp.value.trim();
      if (!w) { inp.focus(); return; }
      if (this.data.words.includes(w)) { toast(`“${w}” is already in your words`); inp.select(); return; }
      try { await api("dictionary.add", { word: w }); this.data.words.push(w); inp.value = ""; this.paintWords(w); inp.focus(); } catch (e) {}
    },
    paintWords(fresh) {
      const n = $("#words");
      if (!n) return;
      n.innerHTML = this.data.words.length
        ? this.data.words.map((w) => `<span class="word${w === fresh ? "" : " settled"}">${esc(w)}<button class="icon-btn" type="button" data-word="${esc(w)}" aria-label="Remove ${esc(w)}">${icon("x")}</button></span>`).join("")
        : '<span class="section-note" style="margin:0">No words yet. Add names and terms you use often.</span>';
    },
    paintLearned() {
      const n = $("#learned");
      if (!n) return;
      if (!this.data.learned.length) {
        n.innerHTML = emptyHTML({ ico: "book", title: "No corrections yet", body: "Edit a dictation after it's pasted and Lippy learns from the change. Learned fixes show up here." });
        return;
      }
      n.innerHTML = `<div class="card" style="overflow:hidden"><table class="table">
        <thead><tr><th scope="col">Lippy heard → you meant</th><th scope="col" class="num">Used</th><th scope="col" class="act"><span class="visually-hidden">Actions</span></th></tr></thead>
        <tbody>${this.data.learned.map((l) => `<tr>
          <td><span class="from">${esc(l.from)}</span><span class="arrow" aria-label="becomes">→</span><span class="to">${esc(l.to)}</span></td>
          <td class="num">${fmtNum(l.count)}×</td>
          <td class="act"><button class="btn btn-sm btn-quiet" type="button" data-forget="${esc(l.from)}">Forget</button></td>
        </tr>`).join("")}</tbody></table></div>`;
    },
  };

  /* Snippets */
  pages.snippets = {
    title: "Snippets",
    async mount(view) {
      this.items = []; this.sel = null; this.draft = null;
      view.innerHTML = `
        <header class="page-head">
          <div>
            <h1 class="page-title">Snippets</h1>
            <p class="page-sub">Mouth a short trigger like “my standup” and Lippy pastes the full text.</p>
          </div>
          <button class="btn" type="button" id="snip-new">${icon("plus")}New snippet</button>
        </header>
        <div id="snip-body"><div class="snip-grid"><div class="card">${skeletonRows(3)}</div><div class="card editor"><span class="skel" style="display:block;height:180px"></span></div></div></div>`;
      $("#snip-new").addEventListener("click", () => { this.editingNew = true; this.edit(null); });
      try { const r = await api("snippets.list"); this.items = r.items || []; } catch (e) { this.items = []; }
      if (this.items.length) this.sel = this.items[0].id;
      this.paint();
    },
    edit(id) {
      this.sel = id;
      this.paint();
      const t = $("#snip-trigger"); if (t) t.focus();
    },
    paint() {
      const n = $("#snip-body");
      if (!n) return;
      if (!this.items.length && this.sel !== null && this.sel !== "new" && this.sel !== undefined) this.sel = null;
      if (!this.items.length && this.sel !== "new" && !this.editingNew) {
        n.innerHTML = emptyHTML({
          ico: "snippet",
          title: "No snippets yet",
          body: "Mouth a short trigger like “my standup” and Lippy pastes the full text. Good for addresses, sign-offs, and the update you write every morning.",
          action: '<button class="btn btn-primary" type="button" id="snip-first">' + icon("plus") + "Create a snippet</button>",
        });
        $("#snip-first").onclick = () => { this.editingNew = true; this.edit(null); };
        return;
      }
      const cur = this.items.find((s) => s.id === this.sel) || null;
      const isNew = !cur;
      n.innerHTML = `<div class="snip-grid">
        <div class="card">
          <ul class="snip-list" aria-label="Snippets">
            ${this.items.map((s) => `<li><button class="snip-item" type="button" data-sid="${esc(s.id)}" aria-current="${s.id === this.sel}"><span class="snip-trigger">${esc(s.trigger)}</span><span class="snip-preview">${esc(s.text.split("\n")[0])}</span></button></li>`).join("")}
            ${isNew ? '<li><button class="snip-item" type="button" aria-current="true"><span class="snip-trigger">New snippet</span><span class="snip-preview">Not saved yet</span></button></li>' : ""}
          </ul>
        </div>
        <form class="card editor" id="snip-form" aria-label="${isNew ? "New snippet" : "Edit snippet"}">
          <div class="field">
            <label for="snip-trigger">Trigger phrase</label>
            <input class="input" id="snip-trigger" value="${esc(cur ? cur.trigger : "")}" placeholder="my standup" autocomplete="off" spellcheck="false" maxlength="60">
            <p class="hint">Two or three words you can mouth clearly. Distinct shapes work best.</p>
          </div>
          <div class="field">
            <label for="snip-text">Text Lippy pastes</label>
            <textarea class="textarea" id="snip-text" placeholder="The full text, exactly as you want it pasted">${esc(cur ? cur.text : "")}</textarea>
          </div>
          <div class="editor-actions">
            <div>${isNew ? "" : `<button class="btn btn-quiet" type="button" id="snip-del">${icon("trash")}Delete</button>`}</div>
            <div class="right">
              ${isNew && this.items.length ? '<button class="btn btn-quiet" type="button" id="snip-cancel">Cancel</button>' : ""}
              <button class="btn btn-primary" type="submit" id="snip-save">${isNew ? "Save snippet" : "Save changes"}</button>
            </div>
          </div>
        </form>
      </div>`;
      $$("[data-sid]", n).forEach((b) => b.addEventListener("click", () => { this.editingNew = false; this.edit(b.dataset.sid); }));
      $("#snip-form").addEventListener("submit", (e) => { e.preventDefault(); this.save(cur); });
      const del = $("#snip-del"); if (del) del.addEventListener("click", () => this.remove(cur));
      const cancel = $("#snip-cancel"); if (cancel) cancel.addEventListener("click", () => { this.editingNew = false; this.edit(this.items[0].id); });
    },
    async save(cur) {
      const trigger = $("#snip-trigger").value.trim();
      const text = $("#snip-text").value;
      if (!trigger) { toast("Add a trigger phrase first", "error"); $("#snip-trigger").focus(); return; }
      if (!text.trim()) { toast("Add the text Lippy should paste", "error"); $("#snip-text").focus(); return; }
      const params = { trigger, text };
      if (cur) params.id = cur.id;
      try {
        const saved = await api("snippets.save", params);
        const i = this.items.findIndex((s) => s.id === saved.id);
        if (i >= 0) this.items[i] = saved; else this.items.push(saved);
        this.editingNew = false; this.sel = saved.id; this.paint();
        toast(cur ? "Snippet saved" : `Snippet saved. Mouth “${saved.trigger}” to use it.`);
      } catch (e) {}
    },
    async remove(cur) {
      if (!cur) return;
      const ok = await confirmDialog({ title: `Delete “${cur.trigger}”?`, body: "Mouthing this trigger will no longer paste the snippet.", ok: "Delete snippet" });
      if (!ok) return;
      try {
        await api("snippets.delete", { id: cur.id });
        this.items = this.items.filter((s) => s.id !== cur.id);
        this.sel = this.items.length ? this.items[0].id : null;
        this.paint(); toast("Snippet deleted");
      } catch (e) {}
    },
  };

  /* Style */
  pages.style = {
    title: "Style",
    async mount(view) {
      view.innerHTML = `
        <header class="page-head"><div>
          <h1 class="page-title">Style</h1>
          <p class="page-sub">Lippy shapes what you mouth to fit the app you're in: terse for AI prompts, casual for chat, full sentences for email and documents.</p>
        </div></header>
        <div id="styles">${skeletonRows(5)}</div>
        <div class="style-key" aria-label="What each style does">
          <div><b>Prompt</b><span>Clear instructions, no pleasantries.</span><q>Add a lock around the history write</q></div>
          <div><b>Chat</b><span>Casual, lower-case friendly, short.</span><q>running late, start without me</q></div>
          <div><b>Email</b><span>Greeting-ready, full punctuation.</span><q>Thanks for sending this over.</q></div>
          <div><b>Document</b><span>Complete sentences and paragraphs.</span><q>The release ships on Friday.</q></div>
        </div>`;
      let r;
      try { r = await api("styles.list"); } catch (e) { $("#styles").innerHTML = emptyHTML({ ico: "alert", title: "Couldn't load styles", body: "Lippy didn't answer. Try again in a moment." }); return; }
      this.r = r;
      this.paint();
    },
    paint() {
      const r = this.r;
      const opts = r.options || [];
      const label = (v) => (opts.find((o) => o.value === v) || {}).label || v;
      const n = $("#styles");
      if (!(r.apps || []).length) {
        n.innerHTML = emptyHTML({ ico: "style", title: "No apps yet", body: `Apps you dictate into show up here. Until then every app uses ${esc(label(r.default || "default"))}.` });
        return;
      }
      n.innerHTML = `<div class="card" style="overflow:hidden"><table class="table">
        <thead><tr><th scope="col">App</th><th scope="col" class="act">Style</th></tr></thead>
        <tbody>${r.apps.map((a) => `<tr>
          <td><span class="app-name">${appBadge(a.name)}<span>${esc(a.name)}<br><span class="bundle">${esc(a.bundle)}</span></span></span></td>
          <td class="act"><select class="select style-select" data-bundle="${esc(a.bundle)}" aria-label="Style for ${esc(a.name)}">
            ${opts.map((o) => `<option value="${esc(o.value)}" ${o.value === (a.style || "default") ? "selected" : ""}>${esc(o.label)}</option>`).join("")}
          </select></td></tr>`).join("")}</tbody></table></div>
        <p class="section-note" style="margin-top:12px">Apps not listed use ${esc(label(r.default || "default"))}.</p>`;
      $$(".style-select", n).forEach((s) => s.addEventListener("change", async () => {
        const bundle = s.dataset.bundle, style = s.value;
        const app = r.apps.find((a) => a.bundle === bundle);
        const prev = app.style;
        try { await api("styles.set", { bundle, style }); app.style = style; toast(`${app.name} now uses ${label(style)}`); }
        catch (e) { s.value = prev || "default"; }
      }));
    },
  };

  /* ---------- Router ---------- */
  async function go(page, opts) {
    if (!pages[page]) page = "home";
    if (S.page === page && !(opts && opts.force)) return;
    S.page = page;
    $$(".nav-item[data-page]").forEach((b) => { if (b.dataset.page === page) b.setAttribute("aria-current", "page"); else b.removeAttribute("aria-current"); });
    moveIndicator();
    document.title = page === "home" ? "Lippy" : `${pages[page].title} – Lippy`;
    if (location.hash !== "#" + page) history.replaceState(null, "", "#" + page);
    const view = $("#view");
    view.classList.remove("entering"); void view.offsetWidth; view.classList.add("entering");
    // WebKit pauses animations in a hidden / occluded window; never leave the page stuck at opacity 0.
    clearTimeout(go.settle);
    go.settle = setTimeout(() => view.classList.remove("entering"), 700);
    $("#main").scrollTop = 0;
    await pages[page].mount(view);
  }
  const cur = () => pages[S.page] || {};

  // The chrome marker springs to the current page's nav item (transform only).
  let indicatorPlaced = false;
  function moveIndicator() {
    const ind = $(".nav-indicator"), b = $('.nav-item[aria-current="page"]');
    if (!ind || !b) return;
    const y = b.offsetTop + (b.offsetHeight - 16) / 2;
    if (!indicatorPlaced) { ind.classList.add("instant"); void ind.offsetWidth; }
    ind.style.transform = `translate(-1px, ${y}px)`;
    ind.classList.add("on");
    if (!indicatorPlaced) { void ind.offsetWidth; ind.classList.toggle("instant", false); indicatorPlaced = true; }
  }

  /* ---------- Wiring ---------- */
  function wireSidebar() {
    hydrateIcons(document);
    $$(".nav-item[data-page]").forEach((b) => b.addEventListener("click", () => go(b.dataset.page)));
    // Arrow keys move between sidebar items.
    $(".sidebar").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
      if ($("#help-menu").contains(e.target)) return;
      const items = $$(".sidebar .nav-item, .sidebar .setup-item").filter((b) => b.offsetParent);
      const i = items.indexOf(document.activeElement);
      if (i < 0) return;
      e.preventDefault();
      items[(i + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length].focus();
    });
    $("#btn-settings").addEventListener("click", () => run("open_settings").catch(() => {}));
    $("#btn-improve").addEventListener("click", () => run("open_recorder").catch(() => {}));
    $("#setup-list").addEventListener("click", async (e) => {
      const b = e.target.closest("[data-action]");
      if (!b) return;
      try { await run(b.dataset.action); setTimeout(loadChecklist, 600); } catch (err) {}
    });

    const helpBtn = $("#btn-help"), menu = $("#help-menu");
    const openMenu = (focusFirst) => { menu.hidden = false; helpBtn.setAttribute("aria-expanded", "true"); if (focusFirst) $("button", menu).focus(); };
    const closeMenu = (refocus) => { if (menu.hidden) return; menu.hidden = true; helpBtn.setAttribute("aria-expanded", "false"); if (refocus) helpBtn.focus(); };
    helpBtn.addEventListener("click", (e) => { e.stopPropagation(); if (menu.hidden) openMenu(e.detail === 0); else closeMenu(); });
    helpBtn.addEventListener("keydown", (e) => { if (e.key === "ArrowUp" || e.key === "ArrowDown") { e.preventDefault(); e.stopPropagation(); openMenu(true); } });
    menu.addEventListener("keydown", (e) => {
      const items = $$("button", menu);
      const i = items.indexOf(document.activeElement);
      if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length].focus(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
      else if (e.key === "Escape") { e.preventDefault(); closeMenu(true); }
      else if (e.key === "Tab") closeMenu();
    });
    menu.addEventListener("click", async (e) => {
      const b = e.target.closest("[data-action]");
      if (!b) return;
      closeMenu(true);
      const a = b.dataset.action;
      try { await run(a); if (a === "copy_diagnostics") toast("Diagnostics copied to clipboard"); } catch (err) {}
    });
    document.addEventListener("click", (e) => { if (!menu.contains(e.target)) closeMenu(); });
  }

  function wireEvents() {
    B.on("state", (p) => { S.pill = p || { state: "idle" }; S.pillLive = true; paintStatus(); });
    B.on("history", (item) => { if (cur().onHistory) cur().onHistory(item); });
    B.on("stats", () => { if (cur().onStats) cur().onStats(); });
    B.on("model", (p) => { S.model = p; if (p && p.progress != null && p.progress >= 1) S.model = null; paintStatus(); if (p && p.phase === "ready") refreshInfo(); });
    B.on("settings", (p) => {
      if (p && typeof p === "object" && !Array.isArray(p) && typeof p.appearance === "string") setAppearance(null, p.appearance);
      refreshInfo();
    });
    // Lippy's Appearance setting changed, or the window's effective appearance did: re-theme now.
    // Payload: {appearance: "light" | "dark" (effective), appearance_setting?: "system" | "light" | "dark"}.
    // It also carries the glow ({glow, glow_setting, glow_style}): with "auto" the style flips too.
    B.on("appearance", (p) => { if (p) { setAppearance(p.appearance, p.appearance_setting); setGlow(p); } });
    if (window.matchMedia) {
      const mq = window.matchMedia("(prefers-color-scheme: dark)");
      const onScheme = () => { if (B.native) refreshInfo(); else applyAppearance(); };
      if (mq.addEventListener) mq.addEventListener("change", onScheme); else if (mq.addListener) mq.addListener(onScheme);
    }
    B.on("tune", (p) => {
      if (S.page === "home") pages.home.onTune(p || {});
      else if (p && p.done && !(p.auto && !p.improved)) toast("Tune-up finished. Lippy is tuned to you.");
      if (p && p.done) loadChecklist();
    });
    // Re-check setup when the window regains focus (the user may have finished a step elsewhere).
    window.addEventListener("focus", () => { loadChecklist(); });
    window.addEventListener("hashchange", () => go(location.hash.slice(1)));
  }

  async function refreshInfo() {
    try { S.info = await api("app.info", {}, { quiet: true }); } catch (e) { return; }
    if (S.info.state && !S.pillLive) S.pill = { state: S.info.state, text: "" };   // a live event beats the snapshot
    if (S.info.model_progress != null && S.info.model_progress < 1) S.model = { progress: S.info.model_progress };
    $("#version").textContent = S.info.version ? `Lippy ${S.info.version}` : "";
    if (B.native) setAppearance(S.info.appearance, S.info.appearance_setting);
    setGlow(S.info);
    const improve = $("#btn-improve");
    if (improve) improve.hidden = !S.info.contrib_enabled;
    paintStatus();
  }

  /* ---------- Appearance ----------
     html[data-appearance] = the requested mode (system / light / dark); html[data-theme] = what
     the page shows. A forced light / dark always wins over prefers-color-scheme. In the app the
     bridge's effective appearance (light / dark, which already follows Lippy's Appearance
     setting) decides "system"; in a browser ?appearance= or ?theme= forces it. */
  const root = document.documentElement;
  const still = new URLSearchParams(location.search).has("still");
  let effective = null;        // "light" / "dark" from the bridge, or null (follow the media query)
  function setAppearance(eff, setting) {
    if (setting === "system" || setting === "light" || setting === "dark") root.dataset.appearance = setting;
    if (eff === "light" || eff === "dark") effective = eff;
    applyAppearance();
  }
  function applyAppearance() {
    const mode = root.dataset.appearance || "system";
    const mqDark = !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);
    const theme = mode === "light" || mode === "dark" ? mode : effective || (mqDark ? "dark" : "light");
    if (root.dataset.theme === theme) return;
    root.classList.add("still");             // switch every colour at once, no transitions
    root.dataset.theme = theme;
    applyGlow();
    requestAnimationFrame(() => requestAnimationFrame(() => { if (!still) root.classList.toggle("still", false); }));
  }

  /* ---------- Glow style ----------
     html[data-glow] = the pill's glow as drawn (chromatic / metallic / soft), html[data-glow-on]
     = whether the pill glows at all. From app.info / the appearance event: glow_style is already
     resolved for the window's appearance; with glow_setting "auto" the page re-resolves it from
     data-theme too, so a theme flip never shows the wrong accent for a frame. */
  const GLOW_STYLES = ["chromatic", "metallic", "soft"];
  const glow = { on: root.dataset.glowOn !== "false", setting: null, style: root.dataset.glow || null };
  function setGlow(info) {
    if (!info || typeof info !== "object") return;
    if (typeof info.glow === "boolean") glow.on = info.glow;
    if (typeof info.glow_setting === "string") glow.setting = info.glow_setting;
    if (typeof info.glow_style === "string") glow.style = info.glow_style;
    applyGlow();
  }
  function applyGlow() {
    let style = glow.setting === "auto" ? (root.dataset.theme === "dark" ? "metallic" : "chromatic") : glow.style;
    if (!GLOW_STYLES.includes(style)) style = "chromatic";
    if (root.dataset.glow !== style) root.dataset.glow = style;
    root.dataset.glowOn = glow.on ? "true" : "false";
  }

  async function boot() {
    // ?appearance= / ?theme= and ?still (design screenshots) are applied by index.html's inline script.
    wireSidebar();
    window.addEventListener("resize", debounce(moveIndicator, 100));
    wireEvents();
    await refreshInfo();
    loadChecklist();
    await go((location.hash || "#home").slice(1), { force: true });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
