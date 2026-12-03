"""The user data dir (config.USER_DATA_DIR, default ~/Library/Application Support/Lippy).

    memory.json  history.jsonl  calibration.jsonl  phrases.yaml / dictionary.txt (user additions)
    wake/  recordings/  models/  env (API keys, 0600)

ensure() creates it and runs a one-time, copy-only migration from where older builds kept things:
the repo's data/ and recordings/ (dev checkout, or LIPPY_MIGRATE_FROM=<old repo path>) and
~/.config/lippy/env. Files that already exist in the user dir are never overwritten, and the old
copies are left in place. The dev checkout's models/ checkpoint is hard-linked (no extra 1 GB) so
a release build on the same Mac doesn't download it again.

Call ensure() from entry points (app.main, tools), never at import: tests must not touch $HOME.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Optional

from lippy import config

MARKER = ".migrated.json"            # {source path: {"t": ..., "copied": [...]}}
DATA_FILES = ("memory.json", "history.jsonl", "calibration.jsonl")
DATA_DIRS = ("wake",)


def _legacy_roots() -> list[Path]:
    roots = []
    if os.environ.get("LIPPY_MIGRATE_FROM"):
        roots.append(Path(os.environ["LIPPY_MIGRATE_FROM"]).expanduser())
    if not config.IS_BUNDLE:
        roots.append(config.ROOT)    # dev checkout: <repo>/data, <repo>/recordings, <repo>/models
    out, seen = [], set()
    for r in roots:
        try:
            k = r.resolve()
        except OSError:
            continue
        if k not in seen and k.is_dir():
            seen.add(k)
            out.append(k)
    return out


def _read_marker(dest: Path) -> dict:
    try:
        d = json.loads((dest / MARKER).read_text())
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _copy(src: Path, dst: Path, copied: list[str]) -> None:
    if not src.exists() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst)
    copied.append(str(dst))


def _link_model(src: Path, dst: Path, copied: list[str]) -> None:
    """Hard-link the dev checkout's checkpoint into the user models dir (same volume: no extra space).
    Different volume: skip; config.VSR_CKPT falls back to the repo copy in dev runs anyway."""
    if not src.is_file() or dst.exists() or src.stat().st_size != config.VSR_CKPT_SIZE:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        copied.append(str(dst))
    except OSError:
        pass


def migrate(dest: Optional[Path] = None) -> list[str]:
    """Copy legacy data into the user dir once per source. Returns the paths created."""
    dest = Path(dest or config.USER_DATA_DIR)
    marker = _read_marker(dest)
    created: list[str] = []
    sources: list[tuple[str, list]] = []
    for root in _legacy_roots():
        if str(root) in marker:
            continue
        copied: list[str] = []
        data = root / "data"
        for name in DATA_FILES + DATA_DIRS:
            _copy(data / name, dest / name, copied)
        _copy(root / "recordings", dest / "recordings", copied)
        _link_model(root / "models" / config.VSR_CKPT_NAME, dest / "models" / config.VSR_CKPT_NAME, copied)
        sources.append((str(root), copied))
    legacy_env = Path(config.LEGACY_ENV_FILE)
    if legacy_env.is_file() and str(legacy_env) not in marker:
        copied = []
        _copy(legacy_env, dest / "env", copied)
        if copied:
            os.chmod(dest / "env", 0o600)
        sources.append((str(legacy_env), copied))
    if sources:
        for src, copied in sources:
            marker[src] = {"t": time.time(), "copied": copied}
            created += copied
        tmp = dest / (MARKER + ".tmp")
        tmp.write_text(json.dumps(marker, indent=2))
        os.replace(tmp, dest / MARKER)
    return created


def ensure() -> list[str]:
    """Create the user data dir (mode 0700) and migrate legacy data. Never raises."""
    dest = Path(config.USER_DATA_DIR)
    try:
        dest.mkdir(parents=True, exist_ok=True, mode=0o700)
        for sub in ("models", "wake"):
            (dest / sub).mkdir(exist_ok=True)
        created = migrate(dest)
    except Exception as e:  # noqa: BLE001
        print(f"user data dir {dest}: {e!r}", flush=True)
        return []
    if created:
        print(f"migrated into {dest}: " + ", ".join(Path(p).name for p in created), flush=True)
    # The checkpoint may have just been linked in: re-point the default.
    if Path(config.USER_VSR_CKPT).exists():
        config.VSR_CKPT = config.USER_VSR_CKPT
    return created
