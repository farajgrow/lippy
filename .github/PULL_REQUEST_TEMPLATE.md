## What and why

<!-- What does this change, and why? Link the issue: "Fixes #123". -->

## How I tested it

<!-- Commands you ran, what you tried in the app. -->

- [ ] `.venv/bin/python -m pytest -q` passes
- [ ] `.venv/bin/python tools/scan_public.py` passes (no keys, emails, local paths)

## Accuracy (if this touches lips → text)

<!-- vsr.py, snap.py, fusion.py, cleanup.py, prompts, thresholds: paste tools/eval.py before/after
     and say how many speakers and clips. Delete this section otherwise. -->

| | Before | After |
|---|---|---|
| Exact sentences | | |
| Word error rate | | |
| Median time to text | | |

## Privacy

- [ ] This doesn't change what leaves the Mac, **or** I've described the change above and updated the privacy docs.
- [ ] No videos, images of faces, recordings, model weights or API keys are included.

## Screenshots

<!-- For UI changes. No faces, please: tools/demo_pill.py and tools/demo_stage.py show fake data. -->
