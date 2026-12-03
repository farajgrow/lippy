"""Record webcam clips for the lip-reading eval.

Single clip:  .venv/bin/python tools/record_clip.py --truth "run the tests" --condition silent_exag --phrase-id run_tests
Script mode:  .venv/bin/python tools/record_clip.py --script      (10 sentences x 3 conditions = 30 clips)

Window keys: SPACE start/stop recording, Q quit (in script mode: N skip, B back, R redo last).
Writes recordings/<name>.mp4 (25 fps, full frame, unmirrored) + recordings/<name>.json
{"truth", "condition", "phrase_id"[, "speaker"]}. The preview is mirrored; the file is not.

--speaker ID   tag the clips with a speaker id (tools/eval.py reports per speaker; default "local").
--crops-only   save like the in-app "Help improve Lippy" recorder instead: only the live 96x96
               mouth crops + a label, in <user data>/contrib/<speaker>/clips/<sentence>__<condition>.npz|json
               (lippy/contrib.py). No video is written. Needs a consent record for the speaker: you are
               asked once (the same text as the app's consent screen). --speaker defaults to this Mac's
               contributor id (a new random one if there is none).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lippy import config  # noqa: E402
from lippy.capture import Camera  # noqa: E402
from lippy.types import Frame  # noqa: E402

CONDITIONS = ("loud", "silent_exag", "silent_natural")
CONDITION_HELP = {
    "loud": "SPEAK OUT LOUD, clearly",
    "silent_exag": "SILENT - exaggerate the mouth shapes",
    "silent_natural": "SILENT - mouth it naturally",
}
FREEFORM_PROMPTS = [
    ("refactor_async", "can you refactor this function to use async await"),
    ("endpoint_404", "why is this endpoint returning a four oh four"),
    ("unit_test_roster", "add a unit test for the roster export"),
    ("rename_variable", "rename this variable to something clearer"),
    ("error_meaning", "what does this error mean"),
]
WINDOW = "record_clip (SPACE start/stop, Q quit)"


def _truth_text(s: str) -> str:
    """Canonical text -> lower-case words, no punctuation (matches Hypothesis.text style)."""
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split())


def next_clip_name(out_dir: Path) -> str:
    nums = [int(m.group(1)) for p in out_dir.glob("clip_*.mp4") if (m := re.fullmatch(r"clip_(\d+)", p.stem))]
    return f"clip_{(max(nums) + 1) if nums else 1:02d}"


class Recorder:
    """Collects camera frames while recording (camera thread) and writes them out."""

    def __init__(self):
        self.lock = threading.Lock()
        self.recording = False
        self.frames: list[Frame] = []

    def on_frame(self, f: Frame) -> None:
        with self.lock:
            if self.recording:
                self.frames.append(f)

    def start(self) -> None:
        with self.lock:
            self.frames = []
            self.recording = True

    def stop(self) -> list[Frame]:
        with self.lock:
            self.recording = False
            frames, self.frames = self.frames, []
        return frames


def save_clip(frames: list[Frame], out_dir: Path, name: str, truth: str, condition: str, phrase_id: str | None,
              speaker: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp4 = out_dir / f"{name}.mp4"
    h, w = frames[0].bgr.shape[:2]
    writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), config.FPS, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open video writer for {mp4}")
    for f in frames:
        writer.write(f.bgr)
    writer.release()
    meta = {"truth": truth, "condition": condition, "phrase_id": phrase_id}
    if speaker:
        meta["speaker"] = speaker
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n")
    secs = len(frames) / config.FPS
    real = frames[-1].t - frames[0].t if len(frames) > 1 else 0.0
    print(f"saved {mp4.name}: {len(frames)} frames ({secs:.1f}s @25fps, wall {real:.1f}s)  {meta}")
    return mp4


def _draw(img, lines: list[tuple[str, tuple[int, int, int]]], recording: bool, face: bool, n_frames: int):
    for i, (txt, color) in enumerate(lines):
        y = 30 + 30 * i
        cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, txt, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    h = img.shape[0]
    if recording:
        cv2.circle(img, (img.shape[1] - 30, 30), 12, (0, 0, 255), -1)
        cv2.putText(img, f"REC {n_frames / config.FPS:.1f}s", (img.shape[1] - 150, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    if not face:
        cv2.putText(img, "NO FACE", (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)


def save_crops(frames: list[Frame], speaker: str, name: str, truth: str, condition: str) -> Path:
    """--crops-only: keep only the live mouth crops (Frame.mouth), like lippy/recorder.py."""
    from lippy import contrib
    mouths, mask = contrib.assemble_mouths([f.mouth if f.landmarks is not None else None for f in frames])
    if mouths is None:
        raise RuntimeError("no face seen in this clip, not saved")
    q = contrib.quality_check(mouths, mask)
    sentence_id = re.sub(r"[^a-z0-9_]+", "_", name.split("__")[0].lower()).strip("_") or "clip"
    item = contrib.PlanItem(sentence_id, truth, condition)
    path = contrib.save_clip(speaker, item, mouths, mask, q, extra={"source": "record_clip"})
    print(f"saved {path}: {len(mouths)} frames, face {q.face_ratio:.0%}, motion {q.motion:.1f}"
          + ("" if q.ok else "  WARNING: " + " ".join(q.problems)))
    return path


def ensure_consent(speaker: str | None) -> str:
    """--crops-only: the speaker needs a consent record (asked here once, in the terminal)."""
    from lippy import contrib
    if speaker and not contrib.SPEAKER_RE.match(speaker):
        raise SystemExit(f"--crops-only needs a random contributor id like spk-3f9a1c2e (got {speaker!r}); "
                         "leave --speaker out to use / create this Mac's")
    spk = speaker or contrib.current_speaker_id()
    if spk and contrib.has_consent(spk):
        return spk
    print(contrib.CONSENT_TEXT + "\n")
    ok = lambda q: input(q + " [y/N] ").strip().lower() in ("y", "yes")  # noqa: E731
    if not (ok("I am 18 or older and I don't live in Illinois, USA.")
            and ok("I agree to record clips and that clips I choose to send are used to measure Lippy's accuracy.")):
        raise SystemExit("no consent, nothing recorded")
    choices = contrib.ConsentChoices(adult=True, test_set=True)
    choices.training = ok("Optional: you may also use my clips to train or improve Lippy's models.")
    choices.commercial = choices.training and ok("Optional: ...including models in a future paid version of Lippy.")
    rec = contrib.save_consent(choices, spk or None)
    print(f"consent recorded for {rec['speaker_id']}")
    return rec["speaker_id"]


def run(items: list[dict], out_dir: Path, names: list[str] | None = None,
        speaker: str | None = None, crops_speaker: str | None = None) -> None:
    """items: [{"truth", "condition", "phrase_id", "display"}]. Records them in order.
    crops_speaker: save mouth crops for this (consented) speaker instead of mp4 files."""
    cam = Camera(compute_mouth=crops_speaker is not None)
    rec = Recorder()
    cam.add_listener(rec.on_frame)
    cam.start()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    idx = 0
    last_saved: Path | None = None
    try:
        while idx < len(items):
            item = items[idx]
            frame = cam.latest()
            if cam.error:
                print(cam.error, file=sys.stderr)
                return
            if frame is None:
                cv2.waitKey(30)
                continue
            img = cv2.flip(frame.bgr, 1)
            with rec.lock:
                n = len(rec.frames)
            lines = [
                (f"[{idx + 1}/{len(items)}] {CONDITION_HELP[item['condition']]}", (0, 255, 255)),
                (f"\"{item['display']}\"", (255, 255, 255)),
                ("SPACE start/stop   Q quit" + ("   N skip  B back  R redo" if len(items) > 1 else ""), (200, 200, 200)),
            ]
            _draw(img, lines, rec.recording, frame.landmarks is not None, n)
            cv2.imshow(WINDOW, img)
            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), 27):
                if rec.recording:
                    rec.stop()
                break
            if key == ord(" "):
                if not rec.recording:
                    rec.start()
                else:
                    frames = rec.stop()
                    if len(frames) < 5:
                        print("too short, not saved")
                        continue
                    name = names[idx] if names else next_clip_name(out_dir)
                    if crops_speaker:
                        try:
                            last_saved = save_crops(frames, crops_speaker, item.get("phrase_id") or name,
                                                    item["truth"], item["condition"])
                        except RuntimeError as e:
                            print(e)
                            continue
                    else:
                        last_saved = save_clip(frames, out_dir, name, item["truth"], item["condition"],
                                               item["phrase_id"], speaker)
                    idx += 1
            elif len(items) > 1 and not rec.recording:
                if key == ord("n"):
                    idx += 1
                elif key == ord("b"):
                    idx = max(0, idx - 1)
                elif key == ord("r") and last_saved is not None:
                    idx = max(0, idx - 1)
        print("done")
    finally:
        cam.stop()
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def script_items() -> tuple[list[dict], list[str]]:
    sentences = [(pid, text, pid) for pid, text in config.AIRPODS_PHRASES.items()]
    sentences += [(None, text, name) for name, text in FREEFORM_PROMPTS]
    items, names = [], []
    for condition in CONDITIONS:
        for phrase_id, text, slug in sentences:
            items.append({"truth": _truth_text(text), "condition": condition, "phrase_id": phrase_id, "display": text})
            names.append(f"{slug}__{condition}")
    return items, names


def main(argv: list[str] | None = None) -> None:
    from lippy import userdata
    userdata.ensure()   # ~/Library/Application Support/Lippy (+ one-time migration from data/)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", help="what you will say/mouth")
    ap.add_argument("--condition", choices=CONDITIONS, default="silent_exag")
    ap.add_argument("--phrase-id", default=None, help="id from config.AIRPODS_PHRASES / data/phrases.yaml, if any")
    ap.add_argument("--name", default=None, help="output basename (default: next clip_XX)")
    ap.add_argument("--script", action="store_true", help="walk through the 30-clip baseline set")
    ap.add_argument("--out", default=str(config.RECORDINGS_DIR))
    ap.add_argument("--speaker", default=None, help="speaker id stored with each clip (eval reports per speaker)")
    ap.add_argument("--crops-only", action="store_true",
                    help="save only 96x96 mouth crops + label into <user data>/contrib/<speaker>/ (no video)")
    args = ap.parse_args(argv)
    out_dir = Path(args.out)
    crops_speaker = ensure_consent(args.speaker) if args.crops_only else None

    if args.script:
        items, names = script_items()
        run(items, out_dir, names, args.speaker, crops_speaker)
        return
    if not args.truth:
        ap.error("--truth is required (or use --script)")
    if crops_speaker and not (args.phrase_id or args.name):
        args.name = _truth_text(args.truth).replace(" ", "_")[:48]
    item = {"truth": _truth_text(args.truth), "condition": args.condition,
            "phrase_id": args.phrase_id, "display": args.truth}
    run([item], out_dir, [args.name] if args.name else None, args.speaker, crops_speaker)


if __name__ == "__main__":
    main()
