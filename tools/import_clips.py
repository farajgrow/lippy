"""Maintainer side: import contributors' clip zips into one dataset dir, with de-dup and a manifest.

    .venv/bin/python tools/import_clips.py ~/Downloads/lippy-clips-*.zip --dataset ~/lippy-testset
    .venv/bin/python tools/import_clips.py --dataset ~/lippy-testset --remove spk-3f9a1c2e   # withdrawal
    .venv/bin/python tools/import_clips.py --dataset ~/lippy-testset --manifest-only        # rebuild manifest

Dataset layout (same as a contributor's contrib dir, so tools/eval.py --dataset reads either):

    <dataset>/<speaker_id>/consent.json
    <dataset>/<speaker_id>/clips/<sentence_id>__<condition>.npz | .json
    <dataset>/manifest.jsonl  manifest.csv      one row per clip (rebuilt after every run)
    <dataset>/imports.jsonl                     what was imported from which zip, when

Zips are untrusted input: only names matching <spk>/consent.json or <spk>/clips/<stem>.(npz|json)
are read (no paths outside the dataset, nothing else extracted), every .npz must be a uint8
(T, 96, 96) stack loaded without pickle, every label must pass contrib.validate_label and match
its file name and speaker, and the speaker must have a valid consent record. A zip whose speaker
already exists with a different consent record keeps the newer record.

De-dup: a clip whose crops are byte-identical (sha256) to one already in the dataset is skipped.
The same speaker + sentence + condition with different crops (a re-recording) replaces the old
clip only if its label's `created` is newer.

Keep the dataset dir somewhere private and not in the repo; delete a speaker on request with --remove.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lippy import contrib  # noqa: E402

MAX_MEMBER_BYTES = 50 * 1024 * 1024      # a 12 s clip is ~1 MB; refuse anything absurd (zip bombs)
MANIFEST_FIELDS = ["speaker_id", "sentence_id", "condition", "text", "frames", "fps", "face_ratio", "motion",
                   "created", "consent_version", "consent_training", "consent_commercial", "sha256", "path"]


class ImportError_(Exception):
    pass


def _read_member(z: zipfile.ZipFile, info: zipfile.ZipInfo) -> bytes:
    if info.file_size > MAX_MEMBER_BYTES:
        raise ImportError_(f"{info.filename}: too large")
    return z.read(info)


def import_zip(zip_path: Path, dataset: Path, log=print) -> dict:
    """Import one zip. Returns counts {"added", "replaced", "duplicate", "rejected"}."""
    counts = {"added": 0, "replaced": 0, "duplicate": 0, "rejected": 0}
    known = {row["sha256"] for row in scan(dataset)}
    with zipfile.ZipFile(zip_path) as z:
        members, speakers = {}, set()
        for info in z.infolist():
            if info.is_dir():
                continue
            m = contrib.EXPORT_NAME_RE.match(info.filename)
            if not m:
                log(f"  ignoring unexpected file {info.filename!r}")
                continue
            speakers.add(m.group(1))
            members[info.filename] = info
        if len(speakers) != 1:
            raise ImportError_(f"{zip_path.name}: expected one speaker, found {sorted(speakers) or 'none'}")
        spk = speakers.pop()
        cinfo = members.get(f"{spk}/consent.json")
        if cinfo is None:
            raise ImportError_(f"{zip_path.name}: no consent.json, not importing")
        consent = json.loads(_read_member(z, cinfo))
        if not contrib.consent_valid(consent, current_version=False) or consent.get("speaker_id") != spk:
            raise ImportError_(f"{zip_path.name}: consent record missing required choices or for another speaker")

        sdir = contrib.speaker_dir(spk, dataset)
        (sdir / "clips").mkdir(parents=True, exist_ok=True)
        old = contrib.load_consent(spk, dataset)
        if old is None or str(consent.get("created", "")) >= str(old.get("created", "")):
            contrib.write_json(sdir / "consent.json", consent)

        stems = sorted({Path(n).stem for n in members if "/clips/" in n})
        for stem in stems:
            npz_i, js_i = members.get(f"{spk}/clips/{stem}.npz"), members.get(f"{spk}/clips/{stem}.json")
            if npz_i is None or js_i is None:
                log(f"  {stem}: missing .npz or .json, skipped")
                counts["rejected"] += 1
                continue
            try:
                label = json.loads(_read_member(z, js_i))
                errs = contrib.validate_label(label)
                if errs or label["speaker_id"] != spk or f"{label['sentence_id']}__{label['condition']}" != stem:
                    raise ImportError_(f"bad label: {errs or 'does not match file name / speaker'}")
                blob = _read_member(z, npz_i)
                with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as tf:
                    tf.write(blob)
                    tmp = Path(tf.name)
                try:
                    mouths, _ = contrib.load_clip(tmp)          # no pickle; must be (T,96,96) uint8
                    if len(mouths) != label["frames"]:
                        raise ImportError_("frame count does not match label")
                    sha = contrib.sha256_file(tmp)
                    if sha in known:
                        counts["duplicate"] += 1
                        continue
                    dest = sdir / "clips" / f"{stem}.npz"
                    replaced = False
                    if dest.exists():
                        try:
                            cur = json.loads(dest.with_suffix(".json").read_text())
                        except (OSError, ValueError):
                            cur = {}
                        if str(label["created"]) <= str(cur.get("created", "")):
                            counts["duplicate"] += 1
                            log(f"  {stem}: older than the copy already imported, kept the existing one")
                            continue
                        replaced = True
                    shutil.move(str(tmp), dest)
                    contrib.write_json(dest.with_suffix(".json"), label)
                    known.add(sha)
                    counts["replaced" if replaced else "added"] += 1
                finally:
                    tmp.unlink(missing_ok=True)
            except (ImportError_, ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
                log(f"  {stem}: rejected ({e})")
                counts["rejected"] += 1
    with open(dataset / "imports.jsonl", "a") as f:
        f.write(json.dumps({"zip": zip_path.name, "speaker_id": spk, "t": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            **counts}) + "\n")
    return counts


def scan(dataset: Path) -> list[dict]:
    """One manifest row per valid clip on disk."""
    rows = []
    if not Path(dataset).is_dir():
        return rows
    consents: dict[str, dict] = {}
    for npz, label in contrib.iter_clips(dataset):
        spk = label["speaker_id"]
        if spk not in consents:
            consents[spk] = contrib.load_consent(spk, dataset) or {}
        ch = consents[spk].get("choices") or {}
        rows.append({
            **{k: label.get(k) for k in MANIFEST_FIELDS if k in label},
            "consent_training": bool(ch.get("training")),
            "consent_commercial": bool(ch.get("commercial")),
            "sha256": contrib.sha256_file(npz),
            "path": str(npz.relative_to(dataset)),
        })
    return rows


def write_manifest(dataset: Path) -> list[dict]:
    rows = scan(dataset)
    with open(dataset / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=MANIFEST_FIELDS)
    w.writeheader()
    w.writerows(rows)
    (dataset / "manifest.csv").write_text(buf.getvalue())
    return rows


def summary(rows: list[dict]) -> str:
    by_spk: dict[str, dict[str, int]] = {}
    for r in rows:
        by_spk.setdefault(r["speaker_id"], {c: 0 for c in contrib.CONDITIONS})[r["condition"]] += 1
    lines = [f"{'speaker':14s} " + " ".join(f"{c:>15s}" for c in contrib.CONDITIONS)]
    for spk, d in sorted(by_spk.items()):
        lines.append(f"{spk:14s} " + " ".join(f"{d[c]:>15d}" for c in contrib.CONDITIONS))
    tot = {c: sum(d[c] for d in by_spk.values()) for c in contrib.CONDITIONS}
    lines.append(f"{'ALL (' + str(len(by_spk)) + ')':14s} " + " ".join(f"{tot[c]:>15d}" for c in contrib.CONDITIONS))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zips", nargs="*", type=Path, help="lippy-clips-*.zip files from contributors")
    ap.add_argument("--dataset", type=Path, required=True, help="dataset dir (created if missing)")
    ap.add_argument("--remove", metavar="SPEAKER_ID", action="append", default=[],
                    help="delete this speaker's clips and consent record (withdrawal); repeatable")
    ap.add_argument("--manifest-only", action="store_true", help="just rebuild the manifest")
    args = ap.parse_args(argv)
    ds = args.dataset.expanduser()
    ds.mkdir(parents=True, exist_ok=True)
    rc = 0
    for spk in args.remove:
        d = contrib.speaker_dir(spk, ds)
        if d.exists():
            shutil.rmtree(d)
            print(f"removed {spk}")
        else:
            print(f"{spk}: not in {ds}", file=sys.stderr)
    if not args.manifest_only:
        for zp in args.zips:
            print(f"{zp.name}:")
            try:
                c = import_zip(zp, ds)
                print(f"  added {c['added']}, replaced {c['replaced']}, duplicate {c['duplicate']}, rejected {c['rejected']}")
            except (ImportError_, zipfile.BadZipFile, ValueError, OSError) as e:
                print(f"  not imported: {e}", file=sys.stderr)
                rc = 1
    rows = write_manifest(ds)
    print(f"\n{len(rows)} clips in {ds} (manifest.jsonl / manifest.csv)\n" + summary(rows))
    return rc


if __name__ == "__main__":
    sys.exit(main())
