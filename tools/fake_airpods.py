#!/usr/bin/env python3
"""Fake subvox: send AirPods events over UDP, or --listen to print what arrives.

  python tools/fake_airpods.py run_tests --distance 0.4 --margin 0.3
  python tools/fake_airpods.py open_pr --repeat 5 --interval 2
  python tools/fake_airpods.py --listen
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lippy import config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", nargs="?", help="phrase id, e.g. run_tests ('' = rejected)")
    ap.add_argument("--distance", type=float, default=0.4)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--host", default=config.AIRPODS_HOST)
    ap.add_argument("--port", type=int, default=config.AIRPODS_PORT)
    ap.add_argument("--listen", action="store_true", help="print received events instead of sending")
    a = ap.parse_args()

    if a.listen:
        from lippy.airpods import parse
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((a.host, a.port))
        print(f"listening on {a.host}:{a.port} (Ctrl-C to quit)")
        try:
            while True:
                data, addr = s.recvfrom(65535)
                ev = parse(data)
                print(f"{addr[0]}: {data.decode(errors='replace')}  ->  "
                      f"{ev if ev else 'IGNORED (bad or rejected)'}", flush=True)
        except KeyboardInterrupt:
            return 0

    if a.label is None:
        ap.error("give a label (or --listen)")
    if a.label and a.label not in config.AIRPODS_PHRASES:
        print(f"warning: {a.label!r} is not one of {list(config.AIRPODS_PHRASES)}", file=sys.stderr)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for i in range(a.repeat):
        msg = json.dumps({"label": a.label, "distance": a.distance, "margin": a.margin, "t": time.time()})
        s.sendto(msg.encode(), (a.host, a.port))
        print("sent", msg)
        if i + 1 < a.repeat:
            time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    sys.exit(main())
