"""Tiny secret store for the Claude API key: ~/Library/Application Support/Lippy/env
(KEY=VALUE lines, mode 0600; migrated once from the old ~/.config/lippy/env by lippy/userdata.py).

Never logs or prints values.
"""
from __future__ import annotations

import os
from pathlib import Path

from lippy import config

KEY_FILE = Path(config.ENV_FILE)
VAR = "ANTHROPIC_API_KEY"


def _parse_line(line: str):
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    k, v = line.split("=", 1)
    k = k.strip()
    if k.startswith("export "):
        k = k[7:].strip()
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1]
    return (k, v) if k else None


def _read() -> list[str]:
    try:
        return KEY_FILE.read_text().splitlines()
    except OSError:
        return []


def load_into_environ() -> None:
    """Export file entries into os.environ without overriding variables already set."""
    for line in _read():
        kv = _parse_line(line)
        if kv and kv[1] and not os.environ.get(kv[0]):
            os.environ[kv[0]] = kv[1]


TYPESAFE_VAR = "TYPESAFE_API_KEY"   # Jev (TypeSafe AI)


def save_api_key(key: str, var: str = VAR) -> None:
    """Save KEY=value for `var` (default: the Claude key), keeping the file's other lines."""
    key = key.strip()
    if not key or "\n" in key or "\r" in key:
        raise ValueError("invalid API key")
    keep = [ln for ln in _read() if (_parse_line(ln) or ("",))[0] != var]
    keep.append(f"{var}={key}")
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(KEY_FILE.parent, 0o700)
    except OSError:
        pass
    tmp = KEY_FILE.with_name(KEY_FILE.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write("\n".join(keep) + "\n")
    os.chmod(tmp, 0o600)
    os.replace(tmp, KEY_FILE)


def has_api_key(var: str = VAR) -> bool:
    return bool(os.environ.get(var, "").strip())


def remove_api_key(var: str = VAR) -> None:
    """Delete `var` from the file (other lines are kept) and from this process's environment."""
    lines = _read()
    keep = [ln for ln in lines if (_parse_line(ln) or ("",))[0] != var]
    if keep != lines:
        tmp = KEY_FILE.with_name(KEY_FILE.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(keep) + ("\n" if keep else ""))
        os.replace(tmp, KEY_FILE)
    os.environ.pop(var, None)
