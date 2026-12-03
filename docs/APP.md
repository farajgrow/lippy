# Lippy.app (menu bar app)

`Lippy.app` is a menu-bar app with no Dock icon, like Wispr Flow. It runs the same code as
`python -m lippy.app`, but macOS gives the Camera, Accessibility and Input Monitoring
permissions to **Lippy** instead of to your terminal.

There are two builds:

| | `tools/build_release.sh` (release) | `tools/build_app.sh` (dev) |
|---|---|---|
| Python, packages | inside the app | python.org Python + the repo's `.venv` |
| Lippy code | inside the app (`Contents/Resources/app`) | the repo, live (pull + reopen) |
| Runs on | any Apple Silicon Mac, macOS 14.6+ | only this Mac; the repo must stay put |
| Output | `dist/Lippy.app` (1.2 GB) + `dist/Lippy.dmg` (~330 MB) | `dist/Lippy.app` (small) |
| Signing | hardened runtime + entitlements, notarisable | plain signature, no hardened runtime |

Both keep personal data in `~/Library/Application Support/Lippy` (see "User data") and use the
same bundle id (`dev.lippy.Lippy`), so with the same signing certificate the permissions carry over.

## Release build (self-contained app + DMG)

```bash
tools/build_release.sh               # -> dist/Lippy.app + dist/Lippy.dmg   (= tools/build_app.sh --release)
tools/build_release.sh --no-dmg      # app only
LIPPY_ALLOW_NO_UPDATES=1 tools/build_release.sh   # test build without the Sparkle public key (no auto-updates)
LIPPY_LOG_STDOUT=1 dist/Lippy.app/Contents/MacOS/Lippy --lippy-selftest --deep   # check it ("Self-test")
open -n dist/Lippy.app --args --smoke-test     # real launch: loads the model, logs, quits
```

The build Mac needs the repo `.venv` (or `LIPPY_BUILD_PYTHON=/path/to/venv/bin/python`), python.org
Python 3.12 in `/Library/Frameworks`, `third_party/auto_avsr`, the Xcode command line tools and
network access the first time (`tools/fetch_sparkle.sh` downloads Sparkle). The user's Mac needs nothing.

A real release build refuses to start without `LIPPY_SPARKLE_PUBLIC_KEY` and a real
`LIPPY_APPCAST_URL` (see "Updates"); `LIPPY_ALLOW_NO_UPDATES=1` skips that check for test builds,
whose updater then stays off. To cut a release end to end, use `tools/release.sh` (below).

What goes into `Lippy.app/Contents` (`packaging/bundle.py`):

| Path | What |
|---|---|
| `MacOS/Lippy` | the C launcher (`packaging/launcher.c`), linked to `@executable_path/../Frameworks/libpython3.12.dylib` |
| `Frameworks/libpython3.12.dylib` | python.org's `Python.framework/Versions/3.12/Python`, thinned to arm64 |
| `Resources/python/lib/python3.12/` | the stdlib, without `test`, `tkinter`, `idlelib`, `ensurepip`, `lib2to3` |
| `Resources/python/lib/python3.12/site-packages/` | the venv's packages minus pip/setuptools, pytest, PyObjCTest, gdown (replaced by `lippy/model_download.py`), jax/jaxlib (a mediapipe extra that is never imported, ~270 MB), typesafe_sdk (Jev: optional and off), package test dirs, headers and `torch/include` |
| `Resources/python/lib/libssl.3.dylib`, `libcrypto.3.dylib` | OpenSSL from the framework, needed by `_ssl` / `_hashlib` |
| `Frameworks/Sparkle.framework` | Sparkle 2.10.1 (MIT) from `tools/fetch_sparkle.sh`, without XPC services, headers and modules |
| `Resources/app/` | `lippy/`, the shipped `data/phrases.yaml`, `data/dictionary.txt`, `data/org.yaml`, `data/orgs/` and `data/prompts/` (the recorder's sentences), `tools/calibrate.py`, `packaging/selftest.py`, and the inference part of `third_party/auto_avsr` with its Apache 2.0 `LICENSE` |
| `Resources/LICENSE`, `NOTICE`, `MODEL_LICENSE.md`, `THIRD_PARTY_LICENSES.md` | the licences (also in the DMG's `Licenses` folder) |

Deliberately left out: `data/demo_phrases.yaml` (stage demos only), Auto-AVSR's `spm/input.txt`
(training transcripts from the licensed datasets), the optional USR 2.0 backend
(`third_party/usr2`, dev checkouts only) and the model weights (downloaded on first launch).

Every Mach-O is thinned to arm64. References to `/Library/Frameworks/Python.framework` are
rewritten to `@loader_path`-relative paths, and the build fails if anything links outside the
bundle other than `/usr/lib` and `/System`. `.py` files are byte-compiled at build time
(unchecked-hash `.pyc`).

How the launcher runs it: it finds `Contents/Resources/app/lippy_bundle.json` and switches to
release mode. `PYTHONHOME` is `Contents/Resources/python`; `Resources/app` is on `sys.path`
(through `site-packages/lippy-app.pth`); shell `PYTHON*` variables and `~/Library/Python` are
ignored; no bytecode is written (the signed bundle must never change); the current directory is
the user data dir; `SSL_CERT_FILE` is the bundled certifi CA file (python.org's OpenSSL otherwise
looks for certificates inside `/Library/Frameworks`). `Lippy script.py`, `Lippy -c ...` and
`Lippy -m mod` behave like `python`, so `subprocess.run([sys.executable, ...])` works (the
"Hey Lippy" calibration, Settings… → Advanced → Calibrate…, uses it).

### Signing and notarisation

`tools/build_release.sh` signs inside-out: every `.so` / `.dylib` / helper (~460 files), then
Sparkle's `Autoupdate`, `Updater.app` and `Sparkle.framework`, then the launcher, then the bundle, all with the **hardened runtime** and `packaging/entitlements.plist`:

| Entitlement | Why |
|---|---|
| `com.apple.security.device.camera` | the hardened runtime blocks the camera without it |
| `com.apple.security.automation.apple-events` | reading the browser tab title (`lippy/context.py`) |
| `com.apple.security.cs.disable-library-validation` | lets an ad-hoc or differently signed build load the wheels' `.so` files |

Not needed (tested): `allow-unsigned-executable-memory`, `allow-jit`.

Identity: `LIPPY_SIGN_IDENTITY`, else the first "Developer ID Application", else "Apple Development",
else ad-hoc. **Only a Developer ID Application certificate can be notarised.** Until there is one,
the app runs on the build Mac, and on other Macs only after the user removes the quarantine flag
(right-click > Open, or `xattr -dr com.apple.quarantine /Applications/Lippy.app`).

Once a Developer ID exists (Apple Developer Program; the Account Holder creates the
"Developer ID Application" certificate):

```bash
xcrun notarytool store-credentials lippy-notary --apple-id you@example.com --team-id TEAMID1234
LIPPY_SIGN_IDENTITY="Developer ID Application: Company (TEAMID1234)" tools/build_release.sh
LIPPY_NOTARY_PROFILE=lippy-notary tools/notarize.sh
```

`tools/notarize.sh` checks the signature and secure timestamp (`--timestamp` is turned on
automatically for Developer ID identities, or with `LIPPY_TIMESTAMP=1`). It submits the zipped app
with `notarytool --wait` and staples it, rebuilds and signs the DMG around the stapled app,
notarises and staples the DMG, then runs `spctl`. Instead of a keychain profile it also accepts
`APPLE_ID` / `APPLE_TEAM_ID` / `APPLE_APP_PASSWORD`, or an App Store Connect API key
(`APPLE_API_KEY_PATH` / `APPLE_API_KEY_ID` / `APPLE_API_ISSUER`) for CI.

### DMG

`tools/make_dmg.sh [app] [dmg] [identity]`: `Lippy.app` plus an `Applications` symlink to drag it
onto and a `Licenses` folder, ULFO-compressed and signed. `LIPPY_DMG_LAYOUT=1` also arranges the icons through Finder (it
opens a Finder window briefly and needs Automation permission for the terminal).

### First launch: model download

The lip-reading checkpoint (1.0 GB) isn't in the app. On first launch `lippy/model_download.py`
downloads it to `~/Library/Application Support/Lippy/models/`. Progress shows as a bar in the mini
pill (hover it for the percentage) and in the menu bar's top line. It resumes `.part` files with
HTTP Range requests, checks size and sha256 before using the file, and keeps retrying (backoff up
to 5 min) while the network is down. On a Mac with a dev checkout, the checkout's `models/` copy is
hard-linked in instead (no download, no extra disk).

URLs: `config.VSR_CKPT_URLS`, tried in order: an unmodified mirror on GitHub
(`farajgrow/lippy-models`, so a launch rush doesn't hit Google Drive's daily quota), then the
Auto-AVSR authors' Google Drive file through Drive's direct-download endpoint (no gdown). Override
both with `LIPPY_MODEL_URL` (plus `LIPPY_MODEL_SHA256` / `LIPPY_MODEL_SIZE` for a different file).
The weights stay licensed for non-commercial research use only (`MODEL_LICENSE.md`); Lippy
downloads them after the setup window's Welcome step has shown that notice
(`model_download.model_notice()`; accepting it sets settings `model_notice_accepted`).

### Updates (Sparkle)

Release builds update themselves with [Sparkle 2](https://sparkle-project.org) (MIT licence):

- **Framework.** `tools/fetch_sparkle.sh` downloads the pinned official release (2.10.1) into
  `build/vendor/` (git-ignored) and checks its SHA-256 against the digest GitHub publishes.
  `packaging/bundle.py` copies `Sparkle.framework` into `Contents/Frameworks` and
  `tools/build_release.sh` re-signs it with Lippy's identity and the hardened runtime.
- **Info.plist.** `tools/build_release.sh` writes `SUFeedURL` from `LIPPY_APPCAST_URL`,
  `SUPublicEDKey` from `LIPPY_SPARKLE_PUBLIC_KEY`, `SUEnableAutomaticChecks` = true and
  `SUScheduledCheckInterval` = 86400 (daily). The feed defaults to
  `https://github.com/<LIPPY_RELEASE_REPO>/releases/latest/download/appcast.xml` (repo default
  `farajgrow/lippy`); without a public key, or with an `OWNER/...` placeholder feed, the build stops
  unless `LIPPY_ALLOW_NO_UPDATES=1` (a test build). `LippyRepo` is set to the repo too (Help → Report
  a Problem uses it). `LSMinimumSystemVersion` is 14.6 (mediapipe's binaries need it);
  `generate_appcast` copies it into the appcast as `sparkle:minimumSystemVersion`, which
  `tools/release.sh` checks.
- **App.** `lippy/updater.py` loads the framework through PyObjC and starts
  `SPUStandardUpdaterController` on the main thread from `app.run()`; the menu bar shows
  **Check for Updates…** when it is running. It's a no-op that never raises when updates can't work
  (checkout, dev app, no framework, no feed or key). `--lippy-selftest --require-updater` fails a
  bundle whose updater can't be created.
- **Keys.** `tools/sparkle_keys.sh` (once) runs Sparkle's `generate_keys`, which keeps the EdDSA
  private key in the login Keychain, and prints the public key to export as
  `LIPPY_SPARKLE_PUBLIC_KEY`. Back the private key up offline: without it installed copies can't be
  updated. CI can use `LIPPY_SPARKLE_KEY_FILE` instead of the Keychain.
- **Releases.** `tools/release.sh` (a dry run unless `--local` or `--publish`): reads the version
  from `lippy/__init__.py` and its notes from `CHANGELOG.md`, runs `tools/build_release.sh` with
  `LIPPY_APPCAST_URL=https://github.com/<repo>/releases/latest/download/appcast.xml`, notarises
  (`tools/notarize.sh`; `--no-notarize` for test runs, refused with `--publish`), runs
  `generate_appcast` to sign the DMG into `dist/appcast.xml`, and with `--publish` runs
  `gh release create vX.Y.Z` with `Lippy.dmg` and `appcast.xml`. Each GitHub release carries its
  own appcast, so `releases/latest/download/appcast.xml` always points at the newest DMG. The repo
  comes from `LIPPY_RELEASE_REPO` or the `origin` remote. `CFBundleVersion` is the build timestamp,
  so it always increases.
- **Test build:** `LIPPY_ALLOW_NO_UPDATES=1 tools/release.sh --local --no-notarize` builds the app
  and DMG and writes an unsigned appcast (a warning, not an error, in that mode).

Medium term the 1.2 GB app (mostly PyTorch) should shrink with a Core ML encoder and no PyTorch
(roadmap #12), which also makes updates smaller.

## User data

Everything personal or downloaded lives in `~/Library/Application Support/Lippy` (mode 0700;
`LIPPY_DATA_DIR` overrides it), for both builds and for `python -m lippy.app`:

| File | What |
|---|---|
| `settings.json` | everything chosen in Settings… and the setup window (`lippy/settings.py`) |
| `memory.json`, `history.jsonl`, `calibration.jsonl` | learned corrections, transcription history, personal examples |
| `phrases.yaml`, `dictionary.txt` | your own additions, merged over the shipped files (the app's / repo's `data/`) |
| `wake/` | "Hey Lippy" takes and templates |
| `recordings/` | `--save` clips and eval clips |
| `contrib/` | "Help improve Lippy" clips: consent record + 96×96 mouth crops (`lippy/contrib.py`; the recorder is hidden unless `contrib_enabled` / `LIPPY_CONTRIB=1`) |
| `adapter/` | the personal tune-up (`lippy/adapter.py`) |
| `models/` | the lip-reading checkpoint |
| `env` | API keys (mode 0600) |

On first run `lippy/userdata.py` copies the old locations in, once: the repo's `data/` files,
`data/wake/` and `recordings/` (when running from a checkout, or from any old checkout with
`LIPPY_MIGRATE_FROM=/path/to/repo`), and `~/.config/lippy/env`. It never overwrites, leaves the
originals where they are, and records what it did in `.migrated.json`. So on a Mac that used the
hackathon build, run the new code once from the repo (or the dev app) before switching to the
release app, or launch the release app with `LIPPY_MIGRATE_FROM` set.

## Dev build

```bash
tools/build_app.sh              # -> dist/Lippy.app
tools/build_app.sh --install    # also copies it to /Applications (or ~/Applications)
open dist/Lippy.app             # or double-click it / open it from Launchpad
```

The dev app uses this repo and its `.venv` where they are, so don't move or delete them.
Requirements: the Xcode command line tools (`clang`), the python.org Python 3.12 framework,
and the repo's `.venv` (see README). Rebuilding replaces `dist/Lippy.app` and is safe to repeat.

| Env var | Effect |
|---|---|
| `LIPPY_REPO` | At build time: the repo path baked into the launcher (default: this repo). At run time: overrides the baked path. |
| `LIPPY_SIGN_IDENTITY` | The codesign identity. Default: the first valid "Apple Development" / "Developer ID Application" identity in your keychain, otherwise ad-hoc (`-`). |
| `LIPPY_VERSION` | `CFBundleShortVersionString`. Default for both builds: `lippy.__version__` in `lippy/__init__.py`, the one version source. |
| `LIPPY_LOG_STDOUT=1` | At run time: keep stdout/stderr on the console instead of the log file. |
| `LIPPY_DATA_DIR` | At run time (both builds): the user data dir. |

### How it works

`Contents/MacOS/Lippy` is a small C program (`packaging/launcher.c`) linked against
`/Library/Frameworks/Python.framework/Versions/3.12/Python`. It **embeds** Python
(`Py_InitializeFromConfig` + `Py_RunMain`): it sets `sys.executable` to `<repo>/.venv/bin/python3`
so the venv is picked up from `pyvenv.cfg`, puts the repo on `sys.path`, changes into the repo
directory and runs `lippy.app` as `__main__`. Every command-line argument is passed through.

macOS privacy (TCC) gives permissions to whatever code is running, identified by its signature.
Because Python runs inside Lippy's own signed binary, the permissions go to `dev.lippy.Lippy`.
The two obvious alternatives don't work:

- A shell-script launcher: the permissions go to `/bin/bash`.
- Exec'ing `python3.12`: the framework's python re-execs into `Python.framework/.../Resources/Python.app`,
  so the permissions would go to "Python".

The dev bundle is signed **without** the hardened runtime: library validation would refuse
python.org's libpython and every pip-installed `.so`. (The release build re-signs all of them.)

### Self-test

`dist/Lippy.app/Contents/MacOS/Lippy --lippy-selftest` imports torch, mediapipe, cv2 and the PyObjC
frameworks, and prints versions, `sys.prefix`, whether the venv is active (dev) or the bundle info
(release), the bundle id and the permission status. Then it exits (`packaging/selftest.py`).
`--deep` also imports every `lippy` module, runs FaceMesh and one lip-model pass (when the
checkpoint is there, or with `--ckpt PATH`), checks the HTTPS certificates and, in a release build,
fails if any module, dylib or `sys.path` entry comes from outside the bundle. Set
`LIPPY_LOG_STDOUT=1` when piping its output. To run it with Lippy's own permissions, as Finder
would launch it, use `open dist/Lippy.app --args --lippy-selftest` and read the log.

`--smoke-test` (an app flag) starts the real app without the hotkey, wake phrase, AirPods or stage
view, downloads or loads the model, logs `smoke test: model loaded, exiting` and quits.

## Logs

stdout and stderr go to `~/Library/Logs/Lippy/lippy.log`. When it grows past 5 MB, it is moved to
`lippy.log.1` at the next launch. If you start the binary from a terminal, output stays on the
terminal.

```bash
tail -f ~/Library/Logs/Lippy/lippy.log
```

Crashes (including native ones, through `faulthandler`) and uncaught exceptions on any thread are
logged too (`lippy/diagnostics.py`). **Help → Copy Diagnostics** zips the logs (dictated text and
key-like strings redacted), version and build info, `settings.json`, permission status, macOS
version and model status onto the Desktop; never video, crops, keys, history or corrections.
**Help → Report a Problem…** opens a pre-filled GitHub issue on the repo in the app's Info.plist
`LippyRepo` (release builds; `farajgrow/lippy` otherwise).

## First launch: permissions

Open the app from Finder, Launchpad or `open`. **Don't** run `Contents/MacOS/Lippy` from Terminal:
a process started from Terminal uses Terminal's permissions.

The prompts appear in this order:

1. **Camera**: "Lippy would like to access the camera". It uses the text "Lippy reads your lips
   through the camera. Video never leaves your Mac." Click Allow. The app asks for the camera on the
   main thread before the camera thread starts (`lippy.permissions.request_camera()`), because
   OpenCV can't show this prompt from a background thread.
2. **Accessibility**: "Lippy would like to control this computer using accessibility features".
   Click *Open System Settings* and turn on **Lippy** under Privacy & Security > Accessibility.
   Lippy needs this to paste (Cmd+V) at your cursor.
3. **Input Monitoring** (needed for the Right Option hotkey): turn on **Lippy** under
   Privacy & Security > Input Monitoring.
4. **Automation** (only the first time Lippy reads a browser tab title): "Lippy wants access to
   control Google Chrome/Safari". It uses the text from `NSAppleEventsUsageDescription`.

After granting Accessibility or Input Monitoring, **restart Lippy** (the setup window's button, or quit from the menu bar and open it again).
The hotkey listener and the paste rights are only picked up at launch.

To open the panes directly:

```bash
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
```

The same panes open from code with `lippy.permissions.open_settings("camera" | "accessibility" | "input_monitoring")`.
The setup window (**Set up Lippy…**, `lippy/onboarding.py`) does all of this with Grant buttons, a
live ✓/✗ per permission, the browser Automation prompt, and a **Restart Lippy** button that
relaunches the bundle (`open -n`) so the quit-and-reopen step isn't manual.

### After a rebuild

TCC stores each grant with the app's code signature requirement:

- **Signed with a real identity** (the default when the keychain has an "Apple Development"
  certificate): the requirement is "bundle id dev.lippy.Lippy + this certificate", which stays the
  same across rebuilds. **Your grants survive a rebuild.**
- **Ad-hoc** (`-`, used when no identity exists): the requirement is the hash of the binary, which
  changes on every build. After a rebuild, System Settings may still show Lippy switched on, but it
  won't work. Fix it by selecting Lippy and removing it with **–**, then granting again. Or use the
  reset commands below.

## Claude API key

Each user brings their own key: paste it in the setup window's **Claude key** step (with a **Test**
button), or later in **Settings… → Account**. The key is saved to
`~/Library/Application Support/Lippy/env` (mode 0600) and loaded at startup (an old
`~/.config/lippy/env` is copied there once). An app launched from Finder doesn't see your shell's
`export ANTHROPIC_API_KEY=...`, so set the key here. You can also write the file yourself:

```bash
D="$HOME/Library/Application Support/Lippy"; mkdir -p "$D" && echo 'ANTHROPIC_API_KEY=sk-ant-...' > "$D/env" && chmod 600 "$D/env"
```

## Open at login

**Settings… → General → Open Lippy when you log in** calls `lippy.login_item.set_enabled(True)`, which registers the app with `SMAppService.mainAppService`
(macOS 13+). The app then appears under System Settings > General > Login Items. This only works
inside the bundle. Install to /Applications first, so the login item points at a path that stays put.

## Troubleshooting

- **Nothing happens on launch**: check `~/Library/Logs/Lippy/lippy.log`. The message
  `no venv python at ...` (dev build) means the repo moved: rebuild, or set `LIPPY_REPO`.
- **"Lippy can't be opened" / "is damaged" on another Mac**: the build isn't notarised (no
  Developer ID yet). Right-click > Open, or `xattr -dr com.apple.quarantine /Applications/Lippy.app`.
- **Model download stuck or failing**: the menu's top line shows the error; it keeps retrying and
  resumes. Or copy `vsr_trlrs2lrs3vox2avsp_base.pth` into
  `~/Library/Application Support/Lippy/models/` and reopen.
- **Check the bundle**: `codesign -dv dist/Lippy.app` and `codesign -d -r- dist/Lippy.app`.
- **See which app TCC charges**:
  `/usr/bin/log stream --style compact --predicate 'subsystem == "com.apple.TCC"' | grep -i lippy`.
  Lines should show `subject=dev.lippy.Lippy`. (In zsh, plain `log` is a shell builtin, so use `/usr/bin/log`.)
- **Start the permissions over** (affects only Lippy, not Terminal or other apps):

  ```bash
  tccutil reset Camera dev.lippy.Lippy
  tccutil reset Accessibility dev.lippy.Lippy
  tccutil reset ListenEvent dev.lippy.Lippy      # Input Monitoring
  tccutil reset AppleEvents dev.lippy.Lippy      # Automation (browser tab titles)
  # or everything at once:
  tccutil reset All dev.lippy.Lippy
  ```

- **Camera prompt never appears / camera "not delivering frames"**: the camera was requested
  from a background thread before the main-thread request ran, or another app is using the camera.
  Run `open dist/Lippy.app --args --lippy-selftest` and check the `permissions:` line in the log.
