"""Zip your "Help improve Lippy" clips so you can send them to the Lippy maintainer.

    .venv/bin/python tools/export_clips.py                 # this Mac's speaker -> ~/Desktop/lippy-clips-<id>-<date>.zip
    .venv/bin/python tools/export_clips.py --out /tmp      # somewhere else
    .venv/bin/python tools/export_clips.py --list          # what would go in the zip, without writing it

The zip contains ONLY <speaker_id>/consent.json and <speaker_id>/clips/*.npz|json (96x96 mouth
crops + labels). Nothing is uploaded: sending the zip is up to you. The recorder window's
"Export clips…" button does exactly the same thing (lippy.contrib.export_zip).
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lippy import contrib  # noqa: E402


def main(argv=None) -> int:
    from lippy import userdata
    userdata.ensure()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--speaker", default=None, help="speaker id (default: this Mac's, from the recorder)")
    ap.add_argument("--root", default=None, help="contrib dir (default <user data>/contrib)")
    ap.add_argument("--out", default=None, help="folder for the zip (default ~/Desktop)")
    ap.add_argument("--list", action="store_true", help="list what would be exported and stop")
    args = ap.parse_args(argv)
    root = Path(args.root) if args.root else None
    spk = args.speaker or contrib.current_speaker_id()
    if not spk:
        print("No speaker id on this Mac yet: open Lippy → Help improve Lippy… and record some clips first.",
              file=sys.stderr)
        return 1
    if args.list:
        clips = sorted((contrib.speaker_dir(spk, root) / "clips").glob("*.npz"))
        print(f"{spk}: consent.json + {len(clips)} clips")
        for p in clips:
            print("  ", p.name)
        return 0
    try:
        out = contrib.export_zip(spk, Path(args.out) if args.out else None, root)
    except (contrib.ConsentRequired, ValueError) as e:
        print(f"Can't export: {e}", file=sys.stderr)
        return 1
    with zipfile.ZipFile(out) as z:
        n = sum(1 for n in z.namelist() if n.endswith(".npz"))
    print(f"Wrote {out} ({n} clips, {out.stat().st_size / 1e6:.1f} MB).\n"
          "Send it to the Lippy maintainer when you're ready (Slack DM or email).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
