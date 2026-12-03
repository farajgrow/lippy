# Developing Lippy

This is the developer guide: building from source, running from Terminal, measuring accuracy, settings and a map of the code. If you just want to use Lippy, download it from GitHub Releases instead (see the README).

## Build from source

About 20–30 minutes, mostly downloads. You need:
- An **Apple Silicon Mac** (M1 or later) running macOS 14.6 (Sonoma) or later.
- About **5 GB** free disk space.
- A webcam.

### 1. Prerequisites (once)
- **Python 3.12 from python.org:** https://www.python.org/downloads/macos/. Pick 3.12.x, **not 3.13** (mediapipe 0.10.21 has no 3.13 wheels).
  - Homebrew or pyenv Python won't work: the Mac app is linked against the python.org install.
  - Check with `ls /Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12`.
- **Xcode command-line tools:** `xcode-select --install`.

### 2. Code and packages
```bash
git clone https://github.com/farajgrow/lippy.git
cd lippy
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt                                   # ~5 min
git clone --depth 1 https://github.com/mpc001/auto_avsr third_party/auto_avsr
.venv/bin/python -m lippy.model_download                                    # ~1 GB model, resumable
.venv/bin/python -m pytest -q                                               # all tests should pass
```
- `third_party/auto_avsr` is Auto-AVSR's Apache-2.0 code. It's cloned, not committed.
- The model goes to `~/Library/Application Support/Lippy/models/` (the app downloads it on first launch too). A copy in the repo's `models/` also works. Its terms are non-commercial: read [`MODEL_LICENSE.md`](../MODEL_LICENSE.md).
- If the download fails (Google Drive sometimes rate-limits), fetch `vsr_trlrs2lrs3vox2avsp_base.pth` from the link in the [Auto-AVSR README](https://github.com/mpc001/auto_avsr) in a browser and put it in either place. Its size and SHA-256 are checked against `lippy/config.py`.

Data from older builds (`data/memory.json`, `data/history.jsonl`, `data/calibration.jsonl`, `data/wake/`, `recordings/`, `~/.config/lippy/env`) is copied into `~/Library/Application Support/Lippy` the first time the new code runs from the repo.

### 3. Build and open the app
```bash
tools/build_app.sh            # dev app: runs this repo's code with its .venv (this Mac only)
open dist/Lippy.app

LIPPY_ALLOW_NO_UPDATES=1 tools/build_release.sh   # self-contained dist/Lippy.app + dist/Lippy.dmg (test build, no auto-updates)
```
- Lippy lives in the **menu bar** (top right) and has no Dock icon. The **tiny pill** appears at the bottom centre of the screen.
- Always open it with `open` or from Finder. Running the binary from Terminal gives the permissions to Terminal instead of Lippy.
- After pulling new code, **quit Lippy from its menu and open it again**. You only need to rebuild if files in `packaging/` changed.
- Release builds, signing, notarisation, Sparkle and the DMG are described in [`docs/APP.md`](APP.md) and summarised in *Releasing* below.

### 4. Permissions (first launch)
- **Camera:** click **Allow** on the prompt.
- **Accessibility** and **Input Monitoring:** turn on **Lippy** in System Settings → Privacy & Security. The setup window (**Set up Lippy…**) has a Grant button for each, and the **Help** menu lists each permission with ✓/⚠ and opens its page.
- Then restart Lippy (the setup window's **Restart Lippy** button). macOS only applies these after a restart.
- The setup window opens by itself at launch while anything is missing; `--no-onboarding` stops that.
- **Permissions stuck after a rebuild:** run `tccutil reset All dev.lippy.Lippy`, reopen and re-grant.

### 5. Claude: your API key
- **API key:** each user brings their own. Paste it in the setup window's **Claude key** step, or **Settings… → Account** (Save / Paste from Clipboard / Test / Remove). The key starts with `sk-ant-` and is stored only on that Mac, in `~/Library/Application Support/Lippy/env` (mode 0600). Never commit it.
- There is no Lippy server. `lippy/account.py` (and `BACKEND_URL` in `lippy/config.py`) is unused client code for an experimental sign-in proxy that isn't part of this repository; leave it empty.

## Organisation profiles

Lippy tells Claude who is speaking, to break ties between words that look alike on the lips. The shipped profile, `data/org.yaml`, is a generic software engineer who often prompts AI coding tools, with no company.

For a company profile, copy `data/orgs/tanda.yaml` (an example) to `data/orgs/<name>.yaml` and edit it:
- `org_name`: the company.
- `persona`: one or two sentences about who speaks and what the company does (e.g. "A software engineer at Acme (payments software: ledgers, invoices, refunds), often prompting an AI coding tool such as Claude Code.").
- `dictionary`: product and domain words, on top of `data/dictionary.txt`. Public product vocabulary only; no customer or staff names in a committed profile.
- `phrases`: extra known phrases (`id: text`), on top of `data/phrases.yaml`.

Then pick it in **Settings… → Vocabulary → Team profile** (it lists every file in `data/orgs/`), or set `LIPPY_ORG=<name>` in `~/Library/Application Support/Lippy/env` (from Terminal: `--org <name>`). The log's first lines say which profile loaded.

## Run from Terminal
```bash
.venv/bin/python -m lippy.app                  # same app; permissions belong to your terminal
.venv/bin/python -m lippy.app --no-wake        # Right Option and the pill only
.venv/bin/python -m lippy.app --save           # also save each utterance to <user data>/recordings/ (fine-tuning data)
.venv/bin/python -m lippy.app --org tanda      # use data/orgs/tanda.yaml (or LIPPY_ORG=tanda)
.venv/bin/python -m lippy.app --demo           # demo phrases + stage view; --stage / --airpods also exist
.venv/bin/python -m lippy.app --no-onboarding --no-warmup   # skip the setup window / the dummy encode
.venv/bin/python -m lippy.app --smoke-test     # load the model, log, quit
.venv/bin/python -m lippy.recorder             # the "Help improve Lippy" window with its own camera
.venv/bin/python -m lippy.recorder --screen consent   # layout check of one screen, no camera
.venv/bin/python tools/demo_pill.py mini 30    # the pill on its own, with fake data
.venv/bin/python tools/demo_stage.py           # the stage view without a webcam
```
The full log is `~/Library/Logs/Lippy/lippy.log` (`tail -f` it). It records why each recording ended (for example "ended: pause (1.5 s still)").

## Measure accuracy
```bash
.venv/bin/python tools/record_clip.py --script     # 30 labelled clips: 10 sentences × (out loud, silent exaggerated, silent natural)
.venv/bin/python tools/record_clip.py --crops-only --speaker spk-me   # save like the in-app recorder (mouth crops only)
.venv/bin/python tools/eval.py                     # raw vs phrase match vs each Claude model; word error rate and timing
.venv/bin/python tools/eval.py --no-claude         # lip model + phrase match only (free)
.venv/bin/python tools/eval.py --org tanda --airpods   # the setup the README's per-condition table was measured with
.venv/bin/python tools/eval.py --models claude-opus-5-5 route   # Opus with smart routing to Sonnet
.venv/bin/python tools/eval.py --judge             # adds Jev: raw / best possible / Jev / Claude / combined, with threshold sweeps
.venv/bin/python tools/eval.py --timing --beam 10  # lip-model speed only
.venv/bin/python tools/eval_wake.py                # "Hey Lippy" hit rate and false triggers per minute
.venv/bin/python tools/calibrate_phrases.py        # turn labelled clips into personal examples for Claude
```
- Clips stay in `~/Library/Application Support/Lippy/recordings/` and are **never committed**, because they're videos of faces.
- The eval uses the app's phrase set and org profile. 3 of the 10 test sentences (`explain_file`, `fix_failing`, `summarize_changes`) are known phrases only with `--airpods`, so a default run can score lower than the README's table, which was measured with the Tanda profile and all 5 subvox phrases.
- Personal examples (`calibration.jsonl` in the user data dir) also feed the eval, so keep calibration clips separate from test clips. Otherwise the scores look better than a new user would get.
- The current numbers come from **one speaker**. Results from more speakers, lighting and cameras are the most useful accuracy contribution.

### Contributed clips (multi-speaker test set)
The contributor recorder is **hidden by default** while its consent text is a draft; turn it on with `"contrib_enabled": true` in `settings.json` or `LIPPY_CONTRIB=1`. Contributors then record with **Help → Help improve Lippy…** (`lippy/recorder.py`): a consent screen ([`docs/CONSENT.md`](CONSENT.md)), then shown sentences from `data/prompts/sentences.yaml` in 3 conditions, stored as 96×96 mouth crops (`.npz`) plus a JSON label under `<user data>/contrib/<speaker_id>/` (`lippy/contrib.py`). Nothing is uploaded.
```bash
.venv/bin/python tools/export_clips.py             # contributor: zip this Mac's clips to the Desktop (same as the window's Export button)
.venv/bin/python tools/import_clips.py ~/Downloads/lippy-clips-*.zip --dataset ~/lippy-testset   # maintainer: validate, de-dup, manifest
.venv/bin/python tools/import_clips.py --dataset ~/lippy-testset --remove spk-3f9a1c2e          # a contributor withdraws
.venv/bin/python tools/eval.py --dataset ~/lippy-testset --no-claude   # per-speaker / per-condition WER and exact match
.venv/bin/python tools/eval.py --contrib --no-claude                   # your own contributed clips
```
Keep the dataset dir private and out of the repo. `tools/eval.py --dataset` defaults to no calibration examples and no learned corrections (`--calibration` chooses), so scores match what a new user gets.

### Personal tune-up (LoRA adapter)
`lippy/adapter.py` trains a rank-8 LoRA on the last conformer blocks of the Auto-AVSR encoder from the user's labelled clips (contrib crops and `recordings/`), with a KL penalty to the base model, and holds out ~10%: it switches itself on (settings `adapter_enabled`) only if held-out WER drops. In the app: **Settings… → Advanced → Tune Lippy to my lips (beta)**. From Terminal:
```bash
.venv/bin/python tools/tune_adapter.py                       # user data clips, 10% held out (what the app does)
.venv/bin/python tools/tune_adapter.py --src recordings --split condition:silent_natural --no-save
.venv/bin/python tools/tune_adapter.py --src recordings --split sentences --no-save   # unseen sentences
```
The adapter is saved to `<user data>/adapter/`. It's a derivative of the non-commercial weights and stays on the user's Mac.

### Second lip-reading backend: USR 2.0
`lippy/vsr_usr.py` wraps [USR 2.0](https://github.com/ahaliassos/usr2) (MIT code, non-commercial weights) behind the same interface as `lippy.vsr.LipReader`. It's selected with settings `vsr_backend` = `"usr2"` (and `usr2_size`, default `"huge"`) in `settings.json`; there is no UI for it, it isn't in the release bundle, and the app falls back to Auto-AVSR if its code or weights are missing.
```bash
tools/get_usr.sh                                   # code + Huge checkpoint (7.6 GB) into third_party/usr2, models/usr2 (git-ignored)
.venv/bin/python tools/compare_backends.py         # A/B auto_avsr vs usr2-large vs usr2-huge on the same crops
.venv/bin/python tools/compare_backends.py --claude claude-opus-5-5 --backends usr2-huge
```
Result (30 clips, one speaker): Huge's lip-only WER is a little better (0.38 vs 0.42) but not after Claude repair (21/30 exact for Auto-AVSR vs 19/30), and its lip stage is ~3× slower, so Auto-AVSR stays the default. Large is worse than Auto-AVSR. Details in `tools/compare_backends.py`.

### Decisions made from the measurements
- **Opus over Sonnet and Haiku.** The smaller models were barely faster and less accurate: 10% words wrong for Opus, 14% for Sonnet, 24% for Haiku.
- **Opus fast mode.** About 1.15 s per call instead of 1.9 s, same answers.
- **Beam width 10** (was 15). On 36 clips: Opus end-to-end WER 0.178 and 24/36 exact at beam 10, vs 0.210 and 23/36 at 15 (within noise), and the lip model takes ~0.9 s instead of ~1.5 s. Beam 8 loses words (0.237, 21/36). Numbers in the `lippy/config.py` comment.
- **Smart routing off.** Sending easy utterances (top guesses agree) to Sonnet: 17 of 36 clips routed, WER 0.219 vs 0.178 at beam 10 (exact 22 vs 24), and no faster. Kept behind settings `smart_routing` for experiments (`lippy/cleanup.py`).
- **Screen context on by default.** The window/tab title, selection and text before the cursor go into the per-call user message (never the cached system prompt), labelled for disambiguating names only.
- **Jev (TypeSafe) off by default.** It was faster (0.27 s) but less accurate: 17/30 exact with it in front of Claude.

## Main settings (`lippy/config.py`)
| Setting | Value | What it does |
|---|---|---|
| `CLAUDE_MODEL` / `CLAUDE_SPEED` / `CLAUDE_EFFORT` | `claude-opus-5-5` / `fast` / `low` | the cleanup model |
| `VSR_BEAM_SIZE` / `VSR_DEVICE` | 10 / `mps` | lip-model search width (speed vs accuracy), Apple GPU |
| `CONFIRM_BELOW` | 0.45 | below this Claude confidence (with an alternative), ask "Did you mean…?" |
| `END_STILL_S` | 1.5 s | "Hey Lippy" pause that ends a recording |
| `MAX_UTTERANCE_S` / `HANDSFREE_MAX_S` | 120 s / 120 s | recording limits (safety caps; past 10 s a recording is lip-read in chunks while you mouth, `lippy/longform.py`) |
| `PREVIEW_TIMEOUT_S` / `CONFIRM_TIMEOUT_S` | 10 s / 20 s | how long the pill waits |
| `SNAP_THRESHOLD` | 82 | how close a guess must be to snap to a known phrase |
| `ORG` | `""` (`LIPPY_ORG`) | org profile: `""` = `data/org.yaml`, a name = `data/orgs/<name>.yaml` |
| `AIRPODS_ENABLED` / `STAGE_ENABLED` / `JEV_ENABLED` / `DEMO_MODE` | False (`LIPPY_AIRPODS` / `LIPPY_STAGE` / `LIPPY_JEV` / `LIPPY_DEMO`) | optional extras; set `=1` in the environment or `~/Library/Application Support/Lippy/env` |
| `AUTO_PASTE` | True | paste sure results without a preview |
| `HOTKEY` / `HOTKEY_MODE` | `alt_r` / `hold` | Right Option, held; also `cmd_r`, `ctrl_r`, `shift_r`, `f13`–`f19`, and `toggle` |
| `CAMERA_RESOLUTION` | `auto` | 1280×720 when the camera has it, else 640×480 |
| `CLEANUP_LEVEL` | `light` | `light` keeps your words, `full` rewrites |
| `WAKE_ENABLED` / `VERBOSE_LOG` | False / False | "Hey Lippy" (beta), verbose logging of the lip model's guesses |

Settings chosen in the app are stored in `settings.json` in the user data dir (`lippy/settings.py`, which lists every key and its default). An explicit `LIPPY_*` environment variable or command-line flag (developer use) wins over `settings.json`, which wins over the defaults (`config.apply_settings`). Settings with no window control: `smart_routing` (False), `vsr_backend` (`auto_avsr`), `usr2_size` (`huge`), `contrib_sentences` (20 per round).

### Environment variables
For the app, put these in `~/Library/Application Support/Lippy/env` (an app opened from Finder doesn't see your shell). A set variable wins over the Settings window.

| Variable | What it does |
|---|---|
| `LIPPY_ORG` | team profile (`""` generic, or a name in `data/orgs/`) |
| `LIPPY_HOTKEY`, `LIPPY_HOTKEY_MODE` | hotkey (`alt_r`, `cmd_r`, `ctrl_r`, `shift_r`, `f13`…`f19`) and `hold` / `toggle` |
| `LIPPY_CAMERA`, `LIPPY_CAMERA_INDEX`, `LIPPY_CAMERA_RESOLUTION` | camera by AVFoundation uniqueID, by OpenCV index, and `auto` / `640x480` / `1280x720` |
| `LIPPY_AUTO_PASTE`, `LIPPY_PREVIEW_TIMEOUT` | paste sure results at once; preview seconds |
| `LIPPY_LEVEL`, `LIPPY_MODEL`, `LIPPY_FAST` | cleanup level, Claude model, Opus fast mode |
| `LIPPY_WAKE`, `LIPPY_STAGE`, `LIPPY_VERBOSE` | "Hey Lippy", stage view, verbose logging |
| `LIPPY_AIRPODS`, `LIPPY_JEV`, `LIPPY_DEMO` | optional extras (below) |
| `LIPPY_DATA_DIR` | the user data dir (default `~/Library/Application Support/Lippy`) |
| `LIPPY_MIGRATE_FROM` | an old checkout to copy hackathon-era data from, once |
| `LIPPY_MEMORY_FILE`, `LIPPY_HISTORY_FILE` | alternative corrections / history files (tests, eval) |
| `LIPPY_MODEL_URL`, `LIPPY_MODEL_SHA256`, `LIPPY_MODEL_SIZE` | a different model download (tests, mirrors) |
| `LIPPY_BACKEND_URL`, `LIPPY_BACKEND_ANON_KEY` | experimental sign-in proxy (not included; leave unset) |
| `LIPPY_LOG_STDOUT=1` | keep output on the console instead of the log file |

Build and release variables (`LIPPY_SIGN_IDENTITY`, `LIPPY_VERSION`, `LIPPY_TIMESTAMP`, `LIPPY_APPCAST_URL`, `LIPPY_SPARKLE_PUBLIC_KEY`, `LIPPY_ALLOW_NO_UPDATES`, `LIPPY_BUILD_PYTHON`, `LIPPY_RELEASE_REPO`, `LIPPY_SPARKLE_KEY_FILE`, `LIPPY_SPARKLE_ACCOUNT`, `LIPPY_NOTARY_PROFILE`, `LIPPY_DMG_LAYOUT`, `LIPPY_REPO`) are described in [`docs/APP.md`](APP.md) and at the top of each script. `LIPPY_PUBLIC_AUTHOR` / `LIPPY_PUBLIC_REPO` belong to `tools/export_public.sh` (see *Publishing*); the repo name replaces the repo placeholder in docs and code, including Help → Report a Problem…'s link (`lippy/diagnostics.py`).

## Known phrases
A guess that closely matches a known phrase (by lip shape) is pasted exactly as written, without asking Claude. The set is:
- `data/phrases.yaml`: about 28 everyday prompts to AI coding tools ("Run the tests.", "Commit these changes.", "Fix the type errors.", …). Always on.
- your organisation profile's `phrases`.
- the 5 subvox phrases (`config.AIRPODS_PHRASES`), only while AirPods is on.
- `data/demo_phrases.yaml` (if present), only in demo mode: `--demo` or `LIPPY_DEMO=1`. Put stage-demo sentences there, not in `data/phrases.yaml`, so they never steer normal use.
- your own `phrases.yaml` in the user data dir.
- your snippet triggers (below), last.

## Snippets
Save `{trigger, text}` (Home window → Snippets, bridge methods `snippets.*` in [`HOME_API.md`](HOME_API.md)); mouth the short trigger ("my standup", "sign off", "bug template") and Lippy pastes the full text.
- Store: `lippy/snippets.py`, `<user data dir>/snippets.yaml` (a list of `{id, trigger, text}`, written atomically; a missing or broken file counts as no snippets). `save()` raises `ValueError` for a trigger outside 1–8 words, an empty body, a body over 5000 characters, or a trigger another snippet already uses. Each change publishes a `snippets` bus event.
- Matching: `snippets.as_phrases()` adds each trigger to `snap.load_phrases()` as id `snippet:<id>`, so triggers get lip-shape snapping and appear in Claude's known-phrase list. Only the trigger ever goes in the prompt; `cleanup.cached_phrases()` re-reads when `snippets.yaml` changes (mtime/size), so the cached system block stays byte-identical while snippets don't change.
- Expansion happens in one place: `fusion.decide()` → `_expand_snippet()`, whatever path matched (camera snap, Jev, Claude). The text becomes the body, `raw_best` keeps the lip guess, `notes` starts with `Snippet: <trigger>`, and the pill's grey line shows that hint. It is marked sure (auto-pasted) only when the camera snap itself matched that snippet at ≥ `fusion.SNAP_STRONG_SCORE` (92); otherwise it shows as a normal preview. Short triggers (under 12 characters) need a near-exact snap score (`snap.SHORT_PHRASE_MIN_SCORE`), so prefer two or three distinct words.

## Optional extras (off by default)

### Stage view (demo screen)
Turn it on in **Settings… → Advanced → Stage view**, or start Lippy with `--stage`, `--demo` or `LIPPY_STAGE=1`. Then open **http://127.0.0.1:8765/** (**Open Stage View** next to the checkbox; it only listens on your Mac) full-screen on a projector. It shows, live: the camera with the lip outline, the 96×96 mouth image the model sees, the 10 guesses as score bars, the Jev and AirPods panels, Claude's text streaming in, and each paste with timings.

### Demo mode
`--demo` (or `LIPPY_DEMO=1`) loads `data/demo_phrases.yaml` and starts the stage view. Use it for a stage demo; never in normal use.

### AirPods (subvox)
Turn on with `LIPPY_AIRPODS=1` (in `~/Library/Application Support/Lippy/env` for the app) or `--airpods`. Until then Lippy opens no network port, doesn't load the 5 AirPods phrases, and leaves the AirPods part out of the Claude prompt.

**subvox**, a separate app, reads AirPods Pro head and jaw motion (Apple's `CMHeadphoneMotionManager`, about 25 Hz) and recognises 5 trained phrases. It sends each recognised phrase to Lippy as one small message, UDP on `127.0.0.1:7777`. Lippy treats it as an independent vote:
- **Confident and agrees with the camera:** paste the phrase.
- **Confident but disagrees:** a strong hint for Claude.
- **Camera can't see your mouth:** enough on its own.

The Swift side is in [`docs/AIRPODS_BRIDGE.md`](AIRPODS_BRIDGE.md). To test without AirPods, run Lippy with `--airpods`, then `.venv/bin/python tools/fake_airpods.py run_tests`. AirPods' dedicated speech sensor is processed inside the earbuds' H2 chip, and no app can read it; Lippy uses only the motion data apps are allowed to access.

### Jev (TypeSafe)
Jev is a fast "system one" judge that can pick among the lip-model guesses in about 0.3 s, racing Claude. It's **off by default** and not installed: on the 30 test clips it confidently picked literal guesses such as "Had a unit test…": it can choose but can't repair, so accuracy dropped. To try it: `.venv/bin/pip install -r requirements-extras.txt`, set `LIPPY_JEV=1`, add a Jev key in **Settings… → Advanced → Extras → Set Jev Key…** (shown once Jev is on), and measure with `tools/eval.py --judge`.

## Code map
| Path | What it does |
|---|---|
| `lippy/__init__.py` | `__version__`: the one version number (build, Info.plist, appcast, diagnostics) |
| `lippy/app.py` | the app: wires everything together, the state machine, triggers, decide → show → paste |
| `lippy/capture.py` | webcam thread, FaceMesh landmarks, the 96×96 mouth crop |
| `lippy/vsr.py` | Auto-AVSR lip reading → top 10 guesses; `make_reader()` picks the backend and applies the adapter |
| `lippy/vsr_usr.py` | optional USR 2.0 backend (`vsr_backend = "usr2"`; `tools/get_usr.sh`) |
| `lippy/adapter.py` | personal tune-up: LoRA adapter, training, held-out gate |
| `lippy/wake.py` | "Hey Lippy", end-of-speech detection, nod/shake from head pose |
| `lippy/snap.py` | known-phrase matching by lip shape |
| `lippy/fusion.py` | the decide step: AirPods / phrase match / Claude (/ Jev); expands snippets |
| `lippy/snippets.py` | snippets: saved `{trigger, text}`, triggers become known phrases |
| `lippy/cleanup.py` | the Claude call: prompt, structured output, alternatives, fast mode, smart routing, cached file reads |
| `lippy/screen_context.py` | on-screen text near the cursor via Accessibility (window/tab title, selection, text before the cursor; never secure fields) |
| `lippy/org.py` | the organisation profile (`load_org()`): persona, extra dictionary terms and phrases |
| `lippy/memory.py` | learned corrections and personal vocabulary |
| `lippy/history.py` | transcription history |
| `lippy/settings.py` | the shared settings store (`settings.json` in the user data dir) and its defaults |
| `lippy/settings_window.py` | **Settings…**: General, Camera, Writing, Vocabulary, Account, Advanced |
| `lippy/onboarding.py` | **Set up Lippy…**: welcome + model notice, permissions, Claude key, camera check, team, practice, done |
| `lippy/camera_check.py` | face size / light / centring check and the live preview view |
| `lippy/messages.py` | raw errors → a friendly title, detail and one action button |
| `lippy/diagnostics.py` | crash handlers; Help → Copy Diagnostics (redacted zip) and Report a Problem… |
| `lippy/updater.py` | Sparkle 2 auto-updates (release builds only; a no-op elsewhere) |
| `lippy/recorder.py`, `lippy/contrib.py` | Help → Help improve Lippy… (hidden unless `contrib_enabled` / `LIPPY_CONTRIB=1`): consent, shown sentences, mouth-crop clips, export; also the tune-up's Record Sentences… |
| `lippy/judge.py` | Jev (TypeSafe) client (optional extra) |
| `lippy/airpods.py` | listener for subvox messages (optional extra) |
| `lippy/pill.py` | the pill: tiny resting pill, preview, "Did you mean…?", editing, history menu |
| `lippy/menubar.py`, `lippy/keystore.py` | menu bar (status, Settings…, Set up Lippy…, Check for Updates…, Help), API key storage |
| `lippy/account.py` | experimental sign-in client for a proxy that isn't included (unused by default) |
| `lippy/context.py`, `lippy/output.py`, `lippy/hotkey.py` | frontmost app and style, paste, Right Option |
| `lippy/stage.py`, `lippy/stage_static/` | the stage view server and page |
| `lippy/bus.py` | internal event stream (feeds the stage view and menu) |
| `lippy/permissions.py`, `lippy/login_item.py` | macOS permissions, launch at login |
| `lippy/userdata.py`, `lippy/model_download.py` | user data dir + migration, first-launch model download |
| `packaging/`, `tools/build_app.sh` | the `Lippy.app` bundle: a small C launcher embedding Python, so permissions belong to Lippy; `packaging/selftest.py` is `--lippy-selftest` |
| `tools/build_release.sh`, `packaging/bundle.py`, `tools/make_dmg.sh`, `tools/notarize.sh` | the self-contained release app, DMG and notarisation |
| `tools/release.sh`, `tools/fetch_sparkle.sh`, `tools/sparkle_keys.sh` | cutting a release: build → notarise → signed appcast → GitHub release; pinned Sparkle; the EdDSA key |
| `tools/record_clip.py`, `tools/eval.py`, `tools/export_clips.py`, `tools/import_clips.py` | labelled clips, accuracy eval, contributed-clip export / import |
| `tools/tune_adapter.py`, `tools/compare_backends.py`, `tools/get_usr.sh` | personal tune-up from Terminal; Auto-AVSR vs USR 2.0 A/B; fetch USR 2.0 |
| `tools/third_party_licenses.py` | regenerates `THIRD_PARTY_LICENSES.md` from what the release bundles |
| `tools/scan_public.py`, `tools/export_public.sh` | the personal-data / secret scan, and the squashed public export |
| `data/phrases.yaml`, `data/dictionary.txt` | known phrases and vocabulary (shipped in the app; your additions go in the user data dir) |
| `data/org.yaml`, `data/orgs/` | default (generic) and example (`tanda.yaml`) organisation profiles |
| `data/prompts/sentences.yaml` | the sentences the recorder shows (shipped in the app) |
| `data/demo_phrases.yaml` | stage-demo sentences, loaded only with `--demo` (not shipped in the app) |
| `requirements-extras.txt` | optional extras (Jev's `typesafe-sdk`) |
| `~/Library/Application Support/Lippy/` | personal data: settings.json, memory, history, calibration, wake/, recordings/, contrib/, adapter/, models/, env (keys) |

## Other docs
- [`docs/ARCHITECTURE.html`](ARCHITECTURE.html): illustrated walkthrough with diagrams, timings and results. It predates "Did you mean…?", editing and the tiny pill.
- [`docs/APP.md`](APP.md): the app bundle, release build, signing, permissions, user data, troubleshooting.
- [`docs/AIRPODS_BRIDGE.md`](AIRPODS_BRIDGE.md): connecting subvox.
- [`docs/INTERFACES.md`](INTERFACES.md): module contracts.

## Releasing (maintainers)
The version lives only in `lippy/__init__.py` (`__version__`); `CHANGELOG.md`'s section for it becomes the release notes and the in-app update notes.
```bash
tools/sparkle_keys.sh                     # once: Sparkle EdDSA key into the login Keychain; prints the public key
export LIPPY_SPARKLE_PUBLIC_KEY=...       # that public key (written into Info.plist as SUPublicEDKey)
xcrun notarytool store-credentials lippy-notary --apple-id you@example.com --team-id TEAMID1234   # once
.venv/bin/python tools/third_party_licenses.py   # regenerate THIRD_PARTY_LICENSES.md

tools/release.sh                          # dry run: prints every step, runs nothing
LIPPY_ALLOW_NO_UPDATES=1 tools/release.sh --local --no-notarize   # test build (no update key, not notarised)
LIPPY_NOTARY_PROFILE=lippy-notary tools/release.sh --local        # build, notarise, signed appcast; prints the gh command
LIPPY_NOTARY_PROFILE=lippy-notary tools/release.sh --publish      # + gh release create vX.Y.Z with Lippy.dmg and appcast.xml
```
Notarisation needs a **Developer ID Application** certificate; without one, builds are signed with "Apple Development" (or ad-hoc) and Gatekeeper blocks them on other Macs. Details, including what goes into the bundle and how to check it, are in [`docs/APP.md`](APP.md).

## Publishing the public repo (maintainers)
The public repo is a squashed export of this one, so private history (author emails, old URLs) never leaves:
```bash
LIPPY_PUBLIC_AUTHOR="Lippy maintainers <maintainers@example.com>" LIPPY_PUBLIC_REPO=farajgrow/lippy \
  tools/export_public.sh ../lippy-public
```
It always leaves out `reports/`, `research_notes/`, `backend/`, `third_party/`, `models/` and the internal planning notes. It runs `tools/scan_public.py` on the result and refuses to finish if anything is found. It never pushes; it prints the `gh repo create` command to run yourself.
