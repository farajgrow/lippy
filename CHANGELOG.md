# Changelog

All notable changes to Lippy are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and Lippy uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The version number lives in one place, `lippy/__init__.py` (`__version__`). `tools/release.sh`
uses the section for that version below as the GitHub release notes and the in-app update notes,
so write entries for users: what changed for them, in plain language. Add new entries under
**Unreleased**; when cutting a release, rename it to the version and date.

## [Unreleased]

### Added
- **Works without a Claude key.** Lippy can now use a free offline model (2.3 GB, downloaded once)
  to turn lip readings into text, so you can try it without an Anthropic account. Nothing you mouth
  leaves your Mac. It's less accurate than Claude, so Claude stays the default when you've added a
  key. Choose in the menu bar: **Offline Model…**

### Changed
- **Long dictations.** Paragraph-length messages (up to 2 minutes, was 30 s) are no longer cut off.
  Past 10 s Lippy splits what you mouth at your natural pauses and reads each piece while you are
  still mouthing, so on release only the last piece is left; Claude then gets the pieces in order
  and stitches them into one message. The pill shows how long you've been going and warns 10 s
  before the limit. Long messages open as a normal preview (no "Did you mean…?" picker).

## [1.0.0] - Unreleased

First public release: free and open source.

### Added
- **Lippy window.** A main window (Open Lippy, or click the Dock icon) with Home (live status, stats:
  words, time saved, streak, read-right-first-time rate, last 7 days; today's dictations with copy,
  paste again and delete), History (search and filters), Dictionary, Snippets, Style and a setup
  checklist. Light and dark mode.
- **Snippets.** Mouth a short trigger ("my standup") and Lippy pastes your saved text. Only the
  trigger is sent to Claude.
- **History keeps more.** How long you mouthed each dictation and whether you edited it, so stats are
  real; up to 10,000 entries on your Mac.
- **Mac installer.** A self-contained, signed `Lippy.app` in a drag-to-Applications disk image.
  Python, every package and the lip-reading code are inside the app, so nothing else needs
  installing.
- **Automatic updates** through Sparkle. Lippy checks for a new version once a day, and
  "Check for Updates…" checks now. Updates are signed and verified before they install.
- **First-launch model download.** The 1 GB lip-reading model downloads once from its authors,
  with progress, resume after a dropped connection, and a checksum check. A notice explains that
  the model is licensed for non-commercial research use only.
- **Setup window** ("Set up Lippy…"). Opens by itself the first time: what Lippy does and its
  privacy promise, the permissions with a live tick for each and a "Restart Lippy" button, your
  Claude API key with a Test button, a camera check, your team, and a short practice. Reopen it any
  time from the menu bar.
- **Your own Claude key.** Each person pastes their own key in the setup window or in
  Settings → Account (save, test, remove). No Lippy account or server needed.
- **Camera check.** A live preview with meters for face size, light and centring, and plain hints
  such as "Move closer" or "Too dark".
- **Settings window** ("Settings…") with General, Camera, Writing, Vocabulary, Account and
  Advanced tabs, replacing environment variables and YAML edits. Changes apply straight away.
- **Choose your hotkey:** Right Option, Right Command, Right Control, Right Shift or F13–F19, and
  hold-to-mouth or tap-to-start. Lippy warns you if your keyboard layout uses Option to type
  characters.
- **Pick your camera** (including an iPhone through Continuity Camera) and resolution; Lippy uses
  1280×720 when the camera supports it.
- **Edit your words** in Settings → Vocabulary: your dictionary, your phrases, and the corrections
  Lippy has learned (forget one, or all).
- **Writing settings:** cleanup level, Claude model (Opus or Sonnet) and fast mode with the cost
  per dictation, and the writing style for each app (add, change or reset apps).
- **Screen context** (on by default; Settings → Writing). Lippy sends a little on-screen text,
  such as the window and tab title, the selected text and the text just before your cursor, so
  Claude spells names and identifiers right. It never reads password fields and redacts anything
  that looks like a key.
- **Errors you can act on.** Instead of "Something went wrong", the pill says what happened and
  offers one button to fix it: add your key, open the camera settings, add billing credit, and so on.
- **The eye turns amber** while you're mouthing if Lippy can't see your face, so you know straight
  away rather than after you finish.
- **Help menu:** Copy Diagnostics (a zip of logs, version, settings and permission status, with
  dictated text and keys removed, for bug reports), Report a Problem… (a pre-filled GitHub issue),
  Open Log, and each permission's status.
- **Help improve Lippy…** An optional recorder: after a consent screen, mouth sentences shown on
  screen out loud, silently exaggerated and silently natural. Only small mouth crops are kept (no
  video, no audio, no name), nothing is uploaded, and you export a zip to send if you want to.
  Hidden by default while its consent text is a draft: turn it on with `"contrib_enabled": true` in
  `settings.json` or `LIPPY_CONTRIB=1`.
- **Tune Lippy to my lips (beta)** in Settings → Advanced. Trains a small personal layer on your own
  recorded sentences, on your Mac, in a few minutes. It switches on only if it reads your held-out
  sentences better than the standard model.
- **Team profiles.** Pick the vocabulary Lippy expects: a generic profile, or Tanda's. Your own
  phrases and dictionary words are merged on top.
- **Your data in one place.** History, learned corrections, settings, phrases, recordings, the
  model and your API key live in `~/Library/Application Support/Lippy`. Files from older
  versions are copied in once, automatically.
- **Open source.** Apache-2.0 licence, credits and third-party licences, the model's licence
  notice, a contributing guide, Code of Conduct, security policy, and issue templates for bugs, bad
  transcriptions and feature ideas.
- **Optional extras.** The demo screen, AirPods head gestures and the fast "Jev" judge are off
  by default and can be turned on when you want them.

### Changed
- **Faster:** the lip model searches 10 guesses wide instead of 15 (about 0.9 s instead of 1.5 s,
  with the same accuracy in our tests), it warms up in the background after loading so the first
  dictation isn't slow, and repeated file reads per dictation are cached.
- **Menu bar reorganised** around Settings…, Set up Lippy…, Check for Updates… and Help. The
  Developer submenu is gone; the demo screen and extras moved to Settings → Advanced.
- **"Hey Lippy" is now a beta** under Settings → Advanced, off by default, because it needs a
  5-minute calibration first.
- **Pill:** the tiny pill follows light and dark mode, appears on the screen you're working on
  (and moves when displays change), shows shorter hints that name your hotkey, and shows clearer
  model-download progress.
- One version number for the whole app (`lippy/__init__.py`), used by the build, the app's
  Info.plist and the update feed.

### Fixed
- Crashes and errors on background threads are written to the log instead of disappearing.
- The setup window's camera check and the recorder use Lippy's own camera instead of opening a
  second one.

[Unreleased]: https://github.com/farajgrow/lippy/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/farajgrow/lippy/releases/tag/v1.0.0
