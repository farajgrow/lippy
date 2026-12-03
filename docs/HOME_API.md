# Lippy Home window: bridge contract

The Home window (`lippy/home.py`) is a native `NSWindow` hosting a `WKWebView` that loads
`lippy/home_static/index.html` from disk (no network, no CDN). The page and Python talk over one
small JSON bridge. This file is the contract: the UI (`lippy/home_static/`) and the Python side
(`lippy/home.py`, `lippy/home_api.py`) are built against it independently.

## Transport

- **JS → Python:** `window.webkit.messageHandlers.lippy.postMessage({id, method, params})`.
  `id` is a string chosen by JS; `params` is an object (may be `{}`).
- **Python → JS (reply):** Python evaluates `window.lippyBridge._resolve(id, result, error)`
  on the main thread. Exactly one of `result` / `error` is non-null; `error` is
  `{code, message}`.
- **Python → JS (events):** `window.lippyBridge._event(name, payload)`.
- The page ships a tiny client, `lippyBridge.call(method, params) -> Promise`, and
  `lippyBridge.on(name, fn)`. When `window.webkit` is missing (opened in a normal browser for
  design work) the client uses an in-page **mock** with realistic fake data, so the UI can be
  developed and screenshotted without the app.
- All handlers run off the main thread unless they touch AppKit; they never raise into the page
  (errors become `{code, message}`). Unknown method → `{code: "unknown_method"}`.
- Dates are Unix seconds (float). Text is UTF-8. Nothing in this bridge ever leaves the Mac.

## Methods

| Method | Params | Result |
|---|---|---|
| `app.info` | – | `{version, state, enabled, hotkey_label, hotkey_symbol, model_ready, model_progress (0..1 or null), onboarding_done, appearance ("light"/"dark"), appearance_setting ("system"/"light"/"dark"), contrib_enabled (bool), learn_from_use (bool), glow (bool), glow_setting ("auto"/"chromatic"/"metallic"/"soft"), glow_style ("chromatic"/"metallic"/"soft")}` |
| `stats.summary` | – | `{total_words, total_dictations, words_today, dictations_today, streak_days, time_saved_min, first_time_right (0..1 or null), avg_wpm (number or null), last_7_days: [{date "YYYY-MM-DD", words, dictations}]}` |
| `history.list` | `{query?, app?, status?, limit=100, before? (t)}` | `{items: [HistoryItem], more: bool}` newest first |
| `history.copy` | `{id}` | `{ok}` puts the text on the clipboard |
| `history.repaste` | `{id}` | `{ok}` pastes into the app that was frontmost before the Home window |
| `history.delete` | `{id}` | `{ok}` (also drops that dictation's learned clip, lippy/learn.py) |
| `history.clear` | – | `{ok}` (also drops every learned clip that came from History) |
| `dictionary.list` | – | `{words: [str], learned: [{from, to, count}]}` personal words + learned corrections |
| `dictionary.add` / `dictionary.remove` | `{word}` | `{ok}` |
| `learned.forget` | `{from}` | `{ok}` |
| `snippets.list` | – | `{items: [Snippet]}` |
| `snippets.save` | `{id?, trigger, text}` | `Snippet` (new id when absent) |
| `snippets.delete` | `{id}` | `{ok}` |
| `styles.list` | – | `{apps: [{bundle, name, style}], default, options: [{value, label}]}` |
| `styles.set` | `{bundle, style}` (`style: "default"` removes the override) | `{ok}` |
| `setup.checklist` | – | `{items: [{id, label, done, action}]}` ids: `key`, `permissions`, `camera`, `practice`, `tune`, `contribute` (only when `contrib_enabled`) |
| `actions.run` | `{action}` | `{ok}` |
| `settings.get` | – | the full `lippy.settings.all()` dict |
| `settings.set` | `{key, value}` | `{ok}` |
| `tune.status` | – | `lippy.adapter.status()` (`{exists, enabled, training, progress, message, meta, auto, can_rollback}`) + `learn`: `lippy.learn.home_summary()` (`{learn_from_use, count, size, practice_clips, new_since_tune, auto_min_new, improvement_line, last_improved, trend}`, or null) |
| `learn.status` | – | `lippy.learn.summary()`: the above plus `bytes, by_source, max, last_run, auto, disclosure` |

`HistoryItem` = `{id, t, text, raw, status ("pasted"|"discarded"|"timed out"|"failed"|"copied"),
app, words, duration_s (mouthing time, or null for old entries), edited (bool)}`.

`Snippet` = `{id, trigger, text}`: mouth `trigger` (a short phrase), Lippy pastes `text`.

`actions.run` actions: `open_settings`, `open_settings:<tab>` (general, camera, writing,
vocabulary, account, advanced), `open_setup`, `open_setup:<step>`, `open_recorder`, `tune_now`,
`practice_words` (build a practice pack and open the recorder on it), `tune_rollback` (back to the
previous tune-up; `unavailable` if there is none),
`toggle_dictation`, `open_log`, `copy_diagnostics`, `report_problem`, `check_updates`.

## Events

| Event | Payload | When |
|---|---|---|
| `state` | `{state, text}` | pill state changes (idle, listening, thinking, preview, …) |
| `history` | `HistoryItem` | a new history entry is written |
| `stats` | `{}` | stats changed; the page re-fetches `stats.summary` |
| `model` | `{phase, progress}` | model download/load progress |
| `settings` | changed keys | after any settings change |
| `appearance` | `{appearance: "light"/"dark", glow, glow_setting, glow_style}` | Lippy's Appearance setting was applied (the window's effective appearance; the glow fields as in `app.info`, re-resolved for it) |
| `tune` | `{progress, message, done?, improved?, auto?, cancelled?, rollback?}` | personal tune-up progress; `auto: true` for a background re-tune (done with `improved: false` = the current model was kept, or `cancelled: true` = paused because a dictation started: no toast) |
| `learn` | `learn.summary()` minus `disclosure` | after a background re-tune finishes |

## Stats definitions

- `words`: whitespace-split words of the final text. Totals count `pasted` and `copied` only.
- `streak_days`: consecutive local calendar days up to today (or yesterday) with ≥1 pasted dictation.
- `time_saved_min`: Σ words / 40 wpm (typing) − Σ duration_s / 60, floored at 0. Entries without
  duration count only the typing side minus an assumed 1 s per 3 words.
- `first_time_right`: pasted without edits / (pasted + edited + discarded), over the last 30 days;
  null with fewer than 10 entries.
- `avg_wpm`: Σ words / Σ duration_s × 60 over pasted entries that have a duration; null if none.

## Implementation notes (additive; Python side)

These pin down details the tables leave open. Nothing above changed.

- **Error codes:** `unknown_method`, `bad_request` (message isn't `{id, method, params}`),
  `bad_params` (missing / wrong-typed param, unknown action / tab / step / style / setting key),
  `not_found` (history id gone), `unavailable` (snippets module missing, updates outside release
  builds, re-paste without the window), `no_accessibility` / `paste_failed` (`history.repaste`;
  the text is left on the clipboard), `busy` (`tune_now` while a tune-up runs), `internal`.
- **`history.list`:** `query` matches the text or raw lip reading, case-insensitive; `app` is the
  app *name* (as in `HistoryItem.app`), case-insensitive; `status` exact; `limit` is clamped to
  1..500; page with `before = last item's t`. Old entries get a stable id derived from their line.
- **`history.delete` / `history.clear`** publish a `stats` event (no `history` event).
- **`dictionary.add`** ignores a case-insensitive duplicate; `remove` is exact.
- **`styles.list`:** `apps` is the shipped table merged with the user's overrides, sorted by name;
  `name` falls back to the bundle id when the app isn't installed. `styles.set` with the shipped
  style (or `"default"`) drops the override; for a non-shipped bundle `"default"` removes it.
- **`setup.checklist` done when:** `key` Claude access (key or team sign-in); `permissions`
  Accessibility granted and Input Monitoring not denied; `camera` permission granted and the
  camera has no current problem; `practice` setting `practice_done` or a pasted/copied entry in
  recent history; `tune` a saved tune-up exists; `contribute` at least one recorded clip.
  `contribute` is left out unless `lippy.contrib.enabled()` (setting `contrib_enabled` or
  `LIPPY_CONTRIB=1`); the page also hides its "Help improve Lippy" sidebar button when
  `app.info.contrib_enabled` is false. `open_recorder` keeps working either way (the personal
  tune-up uses it).
  Actions: `open_setup:key`, `open_setup:permissions`, `open_setup:camera`,
  `open_setup:practice`, `tune_now`, `open_recorder`.
- **`settings.set`:** only keys in `lippy.settings.DEFAULTS`; the value must match the default's
  type (ints are accepted for float settings).
- **`actions.run`:** `open_settings:vocabulary` opens the Vocabulary tab (`vocab` also works);
  `open_setup:<step>` takes an onboarding step (`welcome`, `permissions`, `key`, `camera`,
  `team`, `practice`, `done`).
- **Appearance:** `app.info.appearance` is the Home window's *effective* appearance, which follows
  Lippy's Appearance setting (`appearance`: `system` / `light` / `dark`, applied to NSApp by
  `lippy/appearance.py`) before macOS's. The page sets `<html data-theme>` from it, re-asks
  `app.info` on any `settings` event or when `prefers-color-scheme` flips, and re-themes on the
  `appearance` event. The page has no Appearance control of its own: change it with
  `settings.set {key: "appearance", value}` or in Settings > General.
- **Glow style:** `app.info.glow` / `glow_setting` mirror the settings `pill_glow` and
  `pill_glow_style` (an unknown saved style reads as `"auto"`). `glow_style` is what the pill
  draws in the window's effective appearance: `"auto"` resolves to `"chromatic"` in light and
  `"metallic"` in dark (`lippy.appearance.resolve_glow_style`); the others are themselves. The
  page sets `<html data-glow>` from it (and re-resolves `"auto"` from `data-theme` itself, so a
  theme flip never shows the wrong accent) and `<html data-glow-on>` from `glow` (off hides the
  status card's ring). It stays live: a glow setting change arrives as a `settings` event (the
  page re-asks `app.info`), an appearance change as the `appearance` event, which carries the
  re-resolved glow fields. In the browser mock, `?glow=auto|chromatic|metallic|soft|off` picks it.
- **Events:** `settings` payload is `{key: new_value}` for the keys that changed in
  settings.json. `state` may carry extra fields (`raw`, `detail`, `options`, ...). `model` also
  has `text` (the progress note); `progress` is null when unknown. `tune` comes from `tune_now`, the setup's Tune step, and background re-tunes (`auto: true`).
- **Learning numbers** (`learn.trend`, `improvement_line`) are measured word error rates on each
  run's held-out sentences (never trained on). Each run has its own held-out set, so show each
  run's before → after; don't chain them into one curve.
- **Window:** 1100×720 (min 880×560), transparent full-size titlebar, frame remembered. The
  traffic lights sit over the page's top-left corner (about 70×28 px from the corner): keep the
  sidebar's first item below ~52 px. The top 28 px of the page is a native drag strip (drag
  moves the window, double-click zooms), so put no clickable controls there. Links to
  http(s)/mailto open in the default browser. Dock icon while open; clicking it reopens Home.
- **Developing:** `python -m lippy.app --home` opens Home at launch; `LIPPY_HOME_DEVTOOLS=1`
  enables the Web Inspector (right-click > Inspect Element); `LIPPY_HOME_LOG=1` logs every call.
