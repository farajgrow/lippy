"""Tiny in-process event bus so the stage view / menu bar can watch the app without coupling.

publish("state", state="listening", text="", raw="")   from any thread
subscribe(fn)  -> fn(event: dict) is called on the publisher's thread; keep it fast.

Event kinds (all carry "kind" and "t" = time.time()):
  state    {state, text, raw}                      every pill update
  context  {app_name, bundle_id, style}            target app for this utterance
  hyps     {hyps: [[text, score], ...], vsr_s, frames, dur_s, lip_motion}
  result   {text, confidence, source, matched_phrase, raw_best, latency_s, notes, airpods}
  airpods  {label, distance, margin}               every subvox datagram
  pasted   {text}
  log      {msg}
  settings {enabled, wake, wake_available, level}
"""
from __future__ import annotations

import threading
import time
from typing import Callable

_subs: list[Callable[[dict], None]] = []
_lock = threading.Lock()


def subscribe(fn: Callable[[dict], None]) -> None:
    with _lock:
        _subs.append(fn)


def unsubscribe(fn: Callable[[dict], None]) -> None:
    with _lock:
        if fn in _subs:
            _subs.remove(fn)


def publish(kind: str, **data) -> None:
    ev = {"kind": kind, "t": time.time(), **data}
    with _lock:
        subs = list(_subs)
    for fn in subs:
        try:
            fn(ev)
        except Exception:  # noqa: BLE001  a broken viewer must never break the app
            pass
