# Contributing to Lippy

Thanks for helping. Lippy is a small project, so the process is light. Please read the short "never commit" list below before your first pull request.

## Ways to help

- **Report a bad transcription.** This is the most useful thing you can do. Use the **Bad transcription** issue template: what you mouthed, what Lippy typed, the lighting and camera, and the diagnostics zip from **Help → Copy Diagnostics**.
- **Report a bug** or **suggest a feature** with the other templates.
- **Fix something.** Issues labelled `good first issue` are a good start.
- **Improve accuracy.** Prompting, phrase matching, beam settings and the decide step all have measurable effects. See "Measuring accuracy" in [`docs/DEVELOPING.md`](docs/DEVELOPING.md).
- **A commercially clean model.** Lippy's lip-reading weights are non-commercial ([`MODEL_LICENSE.md`](MODEL_LICENSE.md)). Help with a model trained only on data we have rights to is very welcome. Talk to us in an issue first.

## Never commit

- **Videos or images of faces**, including your own: no recordings, clips, mouth crops or screenshots with faces. Clips live in `~/Library/Application Support/Lippy/recordings/` and are gitignored. **Never attach or commit videos of other people.**
- **API keys or any secret.** Your Claude key lives in `~/Library/Application Support/Lippy/env`, outside the repo.
- **Model weights** (`*.pth`) or `third_party/`. They're downloaded, not committed.
- **Personal data**: your history, corrections or calibration files, names of colleagues or customers, local paths like `/Users/<you>/…`.

Run the scanner before you open a pull request. It exits non-zero if it finds keys, emails, local paths or phone numbers:

```bash
.venv/bin/python tools/scan_public.py
```

## Development setup

Full instructions are in [`docs/DEVELOPING.md`](docs/DEVELOPING.md). In short: an Apple Silicon Mac, python.org Python 3.12, then

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
git clone --depth 1 https://github.com/mpc001/auto_avsr third_party/auto_avsr
.venv/bin/python -m lippy.model_download
.venv/bin/python -m pytest -q
```

## Pull requests

1. **Open an issue first** for anything bigger than a small fix, so we can agree on the approach.
2. **Keep it focused.** One change per pull request; explain the "why" in the description.
3. **Tests stay green.** `.venv/bin/python -m pytest -q` must pass. Add tests for new behaviour. The tests run without a camera, a model or a network: mock those.
4. **Accuracy changes need numbers.** If you change anything on the path from lips to text (`vsr.py`, `snap.py`, `fusion.py`, `cleanup.py`, prompts, thresholds), include `tools/eval.py` results before and after, and say how many speakers and clips. Keep changes that don't raise word error rate.
5. **Privacy changes need care.** Anything that changes what leaves the Mac (the Claude request, screen context, diagnostics, telemetry) must be called out in the description and documented in the README's privacy section. Video never leaves the Mac.
6. **UI changes:** add a screenshot or a short screen recording, **without faces**. Use `tools/demo_pill.py` or `tools/demo_stage.py` for fake data.

## Code style

- Python 3.12, standard library first, type hints where they help, short docstrings that say *why*.
- Match the surrounding code. No formatter is enforced; keep lines under about 110 characters.
- macOS calls go through PyObjC. Keep them on the main thread where AppKit requires it.
- User-facing text is plain, short and friendly. Errors say what to do next.

## Licence

Lippy is Apache-2.0 ([`LICENSE`](LICENSE)). By contributing you agree that your contribution is licensed under the same terms (Apache-2.0 §5). No CLA is required. Please don't contribute code you don't have the right to license, or code copied from projects with incompatible licences.

## Conduct

Everyone taking part follows the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately, as described in [`SECURITY.md`](SECURITY.md).
