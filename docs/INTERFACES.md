# Module interfaces (the contract between parallel builders)

Shared types: `lippy/types.py`. Settings: `lippy/config.py`. Do not edit either; if you need a
new setting, define it as a module-level constant in your own file and mention it in your report.

Run everything from the repo root with `.venv/bin/python` (Python 3.12). Imports are
`from lippy import config` / `from lippy.types import ...`.

## lippy/capture.py  (owner: A)
```python
class Camera:
    def __init__(self, index: int = config.CAMERA_INDEX, compute_mouth: bool = True): ...
    def start(self) -> None          # background thread, ~25 fps, never blocks the caller
    def stop(self) -> None
    def add_listener(self, fn: Callable[[Frame], None]) -> None   # called on the camera thread for every frame
    def latest(self) -> Frame | None
```
- `Frame.landmarks`: MediaPipe FaceMesh 468 points (refine_landmarks=False), normalised (x, y, z), or None.
- `Frame.mouth`: 96x96 grayscale uint8 crop prepared exactly the way Auto-AVSR expects, or None.
- Listeners must be fast; heavy work goes to the listener's own thread.

## lippy/vsr.py  (owner: A)
```python
class LipReader:
    def __init__(self, ckpt=config.VSR_CKPT, device=config.VSR_DEVICE, beam_size=config.VSR_BEAM_SIZE): ...
    def transcribe_frames(self, frames: list[Frame], nbest: int = config.VSR_NBEST) -> list[Hypothesis]
    def transcribe_file(self, path: str | Path, nbest: int = config.VSR_NBEST) -> list[Hypothesis]
```
Hypotheses sorted best first, text lower-case. CLI: `python -m lippy.vsr recordings/clip_01.mp4`.

## Recording format (owner: A writes, B reads)
`tools/record_clip.py` writes `recordings/<name>.mp4` (25 fps, full frame) plus `recordings/<name>.json`:
`{"truth": "run the tests", "condition": "loud" | "silent_exag" | "silent_natural", "phrase_id": "run_tests" | null}`.

## lippy/snap.py  (owner: B)
```python
def load_phrases(path=None) -> dict[str, str]   # id -> text; None = active set (phrases.yaml + org + AirPods/demo extras)
def snap(hyps: list[Hypothesis], phrases: dict[str, str] | None = None,
         threshold: float = config.SNAP_THRESHOLD) -> PhraseMatch | None
```

## lippy/cleanup.py  (owner: B)
```python
def clean(hyps: list[Hypothesis], ctx: AppContext, level: CleanupLevel = CleanupLevel.LIGHT,
          airpods_hint: PhraseMatch | None = None, model: str = config.CLAUDE_MODEL,
          on_text: Callable[[str], None] | None = None) -> CleanResult
```
`on_text` receives the growing text while streaming (for the pill). Never raises on API errors:
returns CleanResult(text="", confidence=0, notes=<error>).

## lippy/context.py  (owner: D)
`def frontmost() -> AppContext`

## lippy/output.py  (owner: D)
`def paste(text: str) -> None`  — clipboard + Cmd+V into the focused app, then restore the previous clipboard.

## lippy/pill.py  (owner: D)
```python
class Pill:
    def __init__(self): ...
    def set_state(self, state: AppState, text: str = "", raw: str = "") -> None   # thread-safe, any thread
    def set_watching(self, on: bool) -> None                                      # small dot: camera active
    def run(self) -> None                                                         # blocks; must be called on the main thread
    def call_soon(self, fn: Callable[[], None]) -> None                           # run fn on the UI thread
```
Never steals focus from the app the user is typing in. Hidden in IDLE (only the dot shows).

## lippy/hotkey.py  (owner: D)
```python
class Hotkey:
    def __init__(self, on_hold_start, on_hold_end, on_tap): ...   # callbacks, no args
    def start(self) -> None
    def stop(self) -> None
```
Right Option (`config.HOTKEY`). Press > `config.HOLD_THRESHOLD_S` = hold (start fires when the threshold passes); shorter = tap.

## lippy/airpods.py  (owner: E)
```python
def parse(datagram: bytes, received_at: float | None = None) -> AirpodsEvent | None
class AirpodsListener:
    def __init__(self, host=config.AIRPODS_HOST, port=config.AIRPODS_PORT): ...
    def start(self) -> None; def stop(self) -> None
    def add_listener(self, fn: Callable[[AirpodsEvent], None]) -> None
    def latest(self, within_s: float = config.AIRPODS_WINDOW_S, now: float | None = None) -> AirpodsEvent | None
```

## lippy/fusion.py  (owner: E)
```python
def decide(hyps: list[Hypothesis], airpods: AirpodsEvent | None, ctx: AppContext,
           level: CleanupLevel = CleanupLevel.LIGHT, face_present: bool = True,
           clean_fn=None, snap_fn=None, phrases: dict[str, str] | None = None,
           on_text=None) -> CleanResult
```
`clean_fn` / `snap_fn` default to `lippy.cleanup.clean` / `lippy.snap.snap` (import lazily inside the function).

## lippy/wake.py  (owner: C)
```python
class FaceEvents:
    def __init__(self, templates_path=config.WAKE_TEMPLATES_FILE): ...
    def set_mode(self, mode: str) -> None     # "idle" | "listening" | "preview" | "off"
    def feed(self, frame: Frame) -> list[str] # events: "wake" (idle), "end" (listening), "nod"/"shake" (preview)
    def mouth_activity(self) -> float         # recent 0..1 activity, for UI/debug
```
Works from `Frame.landmarks` only (cheap). If no templates file exists, "wake" never fires (key fallback still works).

## lippy/app.py  (owner: main session)
Wires everything: Camera -> FaceEvents + utterance buffer; Hotkey; LipReader; fusion.decide; Pill; paste.
