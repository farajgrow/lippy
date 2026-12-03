/* Lippy Home: in-page mock of the bridge (docs/HOME_API.md).
   Used only when window.webkit is absent, i.e. the page is opened in a normal browser
   for design work. Everything here is fake data. */
(function () {
  "use strict";

  const now = () => Date.now() / 1000;
  const DAY = 86400;

  const PHRASES = [
    ["Cursor", "Refactor this function so it takes the config object instead of five positional arguments"],
    ["Terminal", "git commit -m \"fix race in the camera warm-up path\""],
    ["Slack", "Running ten minutes late to standup, start without me"],
    ["Chrome", "how to cancel an asyncio task cleanly python"],
    ["Cursor", "Write a unit test that covers the empty history case"],
    ["Slack", "Looks good to me, ship it"],
    ["Terminal", "pytest -k history -x"],
    ["Cursor", "Explain why this regex fails on unicode input"],
    ["Chrome", "WKWebView evaluateJavaScript main thread"],
    ["Slack", "Can you review my PR when you get a sec"],
    ["Cursor", "Add a docstring explaining the retry behaviour"],
    ["Terminal", "brew upgrade ffmpeg"],
    ["Slack", "Thanks, that fixed it"],
    ["Cursor", "Rename user id to account id everywhere in this file"],
    ["Chrome", "sparkle appcast ed25519 signature"],
    ["Cursor", "Move the polling loop into a background thread and post results back on the main queue"],
    ["Slack", "I'll pick up the onboarding ticket after lunch"],
    ["Terminal", "npm run build"],
    ["Cursor", "Make this component handle the loading state"],
    ["Chrome", "macos accessibility permission prompt reset tccutil"],
    ["Slack", "Heading out, back online tomorrow morning"],
    ["Cursor", "Why is this list comprehension slower than the loop"],
    ["Terminal", "git rebase main"],
    ["Cursor", "Add type hints to the public functions in this module"],
    ["Slack", "Sounds good, let's pair on it at three"],
    ["Chrome", "css prefers reduced motion media query"],
    ["Cursor", "Extract the parsing logic into its own function and keep the old name as an alias"],
    ["Terminal", "python -m lippy --check"],
    ["Slack", "Just merged, deploy whenever you're ready"],
    ["Cursor", "Find where we write to the history file and add a lock"],
    ["Chrome", "lip reading model accuracy benchmark"],
    ["Slack", "Nice work on the demo"],
    ["Cursor", "Summarise what this diff changes in two sentences"],
    ["Terminal", "ls -la ~/Library/Logs"],
    ["Cursor", "Return early if the camera isn't authorised"],
    ["Slack", "Can we push the retro to Friday"],
    ["Chrome", "pyobjc NSWindow titlebar transparent"],
    ["Cursor", "Delete the unused imports"],
    ["Slack", "On it"],
    ["Terminal", "make test"],
  ];
  const STATUSES = ["pasted", "pasted", "pasted", "pasted", "pasted", "pasted", "copied", "discarded", "pasted", "timed out", "pasted", "failed"];

  let nextId = 1000;
  const history = [];
  (function seed() {
    // Spread 40 entries over the last 10 days, ~5 today, newest first.
    const today0 = new Date(); today0.setHours(0, 0, 0, 0);
    const base = today0.getTime() / 1000;
    const perDay = [6, 4, 5, 3, 0, 6, 4, 3, 5, 4]; // index 0 = today
    let k = 0;
    perDay.forEach((count, d) => {
      for (let i = 0; i < count && k < PHRASES.length; i++, k++) {
        const [app, text] = PHRASES[k];
        let t;
        if (d === 0) t = now() - (i * 2400 + 300 + Math.random() * 600);
        else t = base - d * DAY + 9 * 3600 + i * 5400 + Math.random() * 1800;
        if (d === 0 && t < base) t = base + 60 * (count - i);
        const words = text.split(/\s+/).length;
        const status = STATUSES[(k * 7) % STATUSES.length];
        history.push({
          id: String(nextId++), t, text, raw: text.toLowerCase().replace(/[^a-z0-9 ]/g, ""),
          status, app, words, duration_s: Math.max(1.2, words * 0.42), edited: k % 9 === 4,
        });
      }
    });
    history.sort((a, b) => b.t - a.t);
  })();

  const dictionary = {
    words: ["Lippy", "WKWebView", "asyncio", "pytest", "Sparkle", "Tanda", "PyObjC"],
    learned: [
      { from: "lip e", to: "Lippy", count: 14 },
      { from: "get commit", to: "git commit", count: 9 },
      { from: "pie test", to: "pytest", count: 6 },
      { from: "a sink", to: "async", count: 4 },
      { from: "cursor rule", to: ".cursorrules", count: 2 },
    ],
  };

  let snippets = [
    { id: "s1", trigger: "my standup", text: "Yesterday: finished the camera warm-up fix and reviewed two PRs.\nToday: Home window polish.\nBlockers: none." },
    { id: "s2", trigger: "my email", text: "alex@example.com" },
    { id: "s3", trigger: "review request", text: "Hey, could you take a look at this PR when you have a moment? It's small and covered by tests. Thanks!" },
  ];

  const styleOptions = [
    { value: "default", label: "Default" },
    { value: "prompt", label: "Prompt" },
    { value: "chat", label: "Chat" },
    { value: "email", label: "Email" },
    { value: "document", label: "Document" },
  ];
  const styles = [
    { bundle: "com.todesktop.230313mzl4w4u92", name: "Cursor", style: "prompt" },
    { bundle: "com.apple.Terminal", name: "Terminal", style: "default" },
    { bundle: "com.tinyspeck.slackmacgap", name: "Slack", style: "chat" },
    { bundle: "com.google.Chrome", name: "Chrome", style: "default" },
    { bundle: "com.apple.mail", name: "Mail", style: "email" },
    { bundle: "com.apple.Notes", name: "Notes", style: "document" },
  ];

  const checklist = [
    { id: "key", label: "Choose your hotkey", done: true, action: "open_setup:key" },
    { id: "permissions", label: "Allow accessibility", done: true, action: "open_setup:permissions" },
    { id: "camera", label: "Check your camera", done: true, action: "open_setup:camera" },
    { id: "practice", label: "Do a practice run", done: false, action: "open_setup:practice" },
    { id: "tune", label: "Tune Lippy to you", done: false, action: "tune_now" },
    { id: "contribute", label: "Record sample sentences", done: false, action: "open_recorder" },
  ];

  let tune = { exists: false, enabled: false, training: false, progress: 0, message: "Not tuned yet", meta: { sentences: 18, needed: 30 } };
  const settings = { hotkey: "alt", enabled: true, sound: true, style_default: "default" };

  let listeners = null; // set by bridge: (name, payload) => void
  const emit = (name, payload) => { if (listeners) setTimeout(() => listeners(name, payload), 0); };

  function dayKey(t) {
    const d = new Date(t * 1000);
    return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  }

  function stats() {
    const counted = history.filter((h) => h.status === "pasted" || h.status === "copied");
    const total_words = counted.reduce((s, h) => s + h.words, 0);
    const todayK = dayKey(now());
    const todays = counted.filter((h) => dayKey(h.t) === todayK);
    const last_7_days = [];
    for (let i = 6; i >= 0; i--) {
      const k = dayKey(now() - i * DAY);
      const items = counted.filter((h) => dayKey(h.t) === k);
      last_7_days.push({ date: k, words: items.reduce((s, h) => s + h.words, 0), dictations: items.length });
    }
    let streak = 0;
    for (let i = 0; i < 30; i++) {
      const k = dayKey(now() - i * DAY);
      if (history.some((h) => h.status === "pasted" && dayKey(h.t) === k)) streak++;
      else if (i > 0) break;
    }
    const durs = counted.filter((h) => h.duration_s);
    const wpm = durs.length ? (durs.reduce((s, h) => s + h.words, 0) / durs.reduce((s, h) => s + h.duration_s, 0)) * 60 : null;
    const typed = total_words / 40 - durs.reduce((s, h) => s + h.duration_s, 0) / 60;
    if (!history.length) return { total_words: 0, total_dictations: 0, words_today: 0, dictations_today: 0, streak_days: 0, time_saved_min: 0, first_time_right: null, avg_wpm: null, last_7_days };
    // Scale to look like a few weeks of use rather than 40 entries.
    return {
      total_words: total_words * 31 + 1287,
      total_dictations: history.length * 23,
      words_today: todays.reduce((s, h) => s + h.words, 0),
      dictations_today: todays.length,
      streak_days: streak,
      time_saved_min: Math.max(0, typed) * 31 + 94,
      first_time_right: 0.82,
      avg_wpm: wpm ? Math.round(wpm) : null,
      last_7_days,
    };
  }

  // "Help improve Lippy" is off unless the app enables it (lippy.contrib.enabled); ?contrib shows it.
  const contribOn = () => new URLSearchParams(location.search).has("contrib");
  // ?state=listening|no_face|thinking|preview|sent|error|loading|paused pins the live status (screenshots).
  const forced = new URLSearchParams(location.search).get("state");

  // ?glow=auto|chromatic|metallic|soft|off: the pill glow app.info reports (default auto, which
  // resolves like lippy.appearance.resolve_glow_style: chromatic in light, metallic in dark).
  function mockGlow() {
    const q = new URLSearchParams(location.search);
    const g = (q.get("glow") || "auto").toLowerCase();
    const setting = ["chromatic", "metallic", "soft"].includes(g) ? g : "auto";
    const theme = q.get("appearance") || q.get("theme");
    const dark = theme === "dark" || (theme !== "light" && !!(window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches));
    return { glow: g !== "off", glow_setting: setting, glow_style: setting === "auto" ? (dark ? "metallic" : "chromatic") : setting };
  }

  const ok = { ok: true };
  const delay = (ms) => new Promise((r) => setTimeout(r, ms));

  const methods = {
    "app.info": () => ({
      version: "1.0.0", state: "idle", enabled: forced !== "paused", hotkey_label: "Option", hotkey_symbol: "⌥",
      model_ready: forced !== "loading", model_progress: forced === "loading" ? 0.42 : null, onboarding_done: true,
      appearance: window.matchMedia && matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light",
      appearance_setting: "system", contrib_enabled: contribOn(), ...mockGlow(),
    }),
    "stats.summary": stats,
    "history.list": (p) => {
      const limit = p.limit || 100;
      const q = (p.query || "").toLowerCase();
      let items = history.filter((h) =>
        (!q || h.text.toLowerCase().includes(q)) &&
        (!p.app || h.app === p.app) &&
        (!p.status || h.status === p.status) &&
        (p.before == null || h.t < p.before));
      const more = items.length > limit;
      return { items: items.slice(0, limit), more };
    },
    "history.copy": (p) => { const h = history.find((x) => x.id === p.id); if (!h) throw { code: "not_found", message: "That dictation no longer exists." }; try { navigator.clipboard && navigator.clipboard.writeText(h.text); } catch (e) {} return ok; },
    "history.repaste": () => ok,
    "history.delete": (p) => { const i = history.findIndex((x) => x.id === p.id); if (i >= 0) history.splice(i, 1); emit("stats", {}); return ok; },
    "history.clear": () => { history.length = 0; emit("stats", {}); return ok; },
    "dictionary.list": () => JSON.parse(JSON.stringify(dictionary)),
    "dictionary.add": (p) => { const w = String(p.word || "").trim(); if (!w) throw { code: "bad_params", message: "Type a word first." }; if (!dictionary.words.includes(w)) dictionary.words.push(w); return ok; },
    "dictionary.remove": (p) => { dictionary.words = dictionary.words.filter((w) => w !== p.word); return ok; },
    "learned.forget": (p) => { dictionary.learned = dictionary.learned.filter((l) => l.from !== p.from); return ok; },
    "snippets.list": () => ({ items: snippets.map((s) => ({ ...s })) }),
    "snippets.save": (p) => {
      if (!p.trigger || !p.trigger.trim()) throw { code: "bad_params", message: "A snippet needs a trigger phrase." };
      if (p.id) { const s = snippets.find((x) => x.id === p.id); if (s) { s.trigger = p.trigger; s.text = p.text; return { ...s }; } }
      const s = { id: "s" + nextId++, trigger: p.trigger, text: p.text || "" }; snippets.push(s); return { ...s };
    },
    "snippets.delete": (p) => { snippets = snippets.filter((s) => s.id !== p.id); return ok; },
    "styles.list": () => ({ apps: styles.map((s) => ({ ...s })), default: settings.style_default, options: styleOptions }),
    "styles.set": (p) => { const s = styles.find((x) => x.bundle === p.bundle); if (s) s.style = p.style; return ok; },
    "setup.checklist": () => ({ items: checklist.filter((c) => c.id !== "contribute" || contribOn()).map((c) => ({ ...c })) }),
    "settings.get": () => ({ ...settings }),
    "settings.set": (p) => { settings[p.key] = p.value; emit("settings", [p.key]); return ok; },
    "tune.status": () => ({ ...tune }),
    "actions.run": (p) => {
      const a = p.action || "";
      if (a === "tune_now") { runTune(); return ok; }
      if (a === "open_recorder") { const c = checklist.find((x) => x.id === "contribute"); if (c) c.done = true; }
      if (a.startsWith("open_setup:practice")) { const c = checklist.find((x) => x.id === "practice"); if (c) c.done = true; }
      console.info("[mock] actions.run", a);
      return ok;
    },
  };

  function runTune() {
    if (tune.training) return;
    tune = { ...tune, training: true, progress: 0, message: "Preparing your sentences" };
    const steps = ["Preparing your sentences", "Reading your recordings", "Tuning to your lips", "Checking accuracy"];
    let p = 0;
    const iv = setInterval(() => {
      p = Math.min(1, p + 0.04 + Math.random() * 0.04);
      const msg = steps[Math.min(steps.length - 1, Math.floor(p * steps.length))];
      tune.progress = p; tune.message = msg;
      if (p >= 1) {
        clearInterval(iv);
        tune = { exists: true, enabled: true, training: false, progress: 1, message: "Tuned to you", meta: { ...tune.meta, tuned_at: now(), accuracy_before: 0.74, accuracy_after: 0.82 } };
        const c = checklist.find((x) => x.id === "tune"); if (c) c.done = true;
        emit("tune", { progress: 1, message: "Tuned to you", done: true, improved: true });
      } else emit("tune", { progress: p, message: msg });
    }, 400);
  }

  // A new dictation every ~20 s, with pill states before it lands.
  let liveK = 0;
  function simulateDictation() {
    const [app, text] = PHRASES[(liveK++ * 11 + 3) % PHRASES.length];
    emit("state", { state: "listening", text: "Listening…" });
    setTimeout(() => emit("state", { state: "listening", text: "", face_lost: true }), 900);
    setTimeout(() => emit("state", { state: "listening", text: "" }), 1500);
    setTimeout(() => emit("state", { state: "thinking", text: "" }), 2200);
    setTimeout(() => {
      const words = text.split(/\s+/).length;
      const item = { id: String(nextId++), t: now(), text, raw: text.toLowerCase(), status: "pasted", app, words, duration_s: words * 0.4, edited: false };
      history.unshift(item);
      emit("history", item);
      emit("stats", {});
      emit("state", { state: "sent", text });
    }, 3400);
    setTimeout(() => emit("state", { state: "idle", text: "" }), 5200);
  }

  window.LippyMock = {
    attach(fn) {
      listeners = fn;
      const params = new URLSearchParams(location.search);
      if (params.has("empty")) { history.length = 0; snippets = []; dictionary.words = []; dictionary.learned = []; styles.length = 0; checklist.forEach((c) => (c.done = false)); }
      if (forced) {
        const pin = {
          listening: { state: "listening", text: "" }, no_face: { state: "listening", text: "", face_lost: true },
          thinking: { state: "thinking", text: "" }, preview: { state: "preview", text: "Running ten minutes late to standup, start without me" },
          sent: { state: "sent", text: "Running ten minutes late to standup, start without me" },
          error: { state: "error", text: "Couldn't reach Claude", detail: "Check your internet connection and try again." },
        }[forced];
        if (pin) setTimeout(() => emit("state", pin), 50);
        if (forced === "loading") setTimeout(() => emit("model", { phase: "download", progress: 0.42 }), 50);
      } else if (!params.has("still")) setInterval(simulateDictation, 20000);
    },
    async call(method, params) {
      await delay(120 + Math.random() * 180);
      if (new URLSearchParams(location.search).has("fail") && method !== "app.info") throw { code: "mock_failure", message: `Couldn't reach Lippy (${method}).` };
      const fn = methods[method];
      if (!fn) throw { code: "unknown_method", message: `Unknown method ${method}` };
      try { return fn(params || {}); }
      catch (e) { throw e && e.code ? e : { code: "error", message: String(e) }; }
    },
  };
})();
