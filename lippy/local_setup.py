"""Choose how Lippy repairs lip readings: Claude (your key) or the free offline model.

Opened from the menu bar (Offline Model…) and from the "Choose…" button on the no-key message.
Main thread. The download runs on a thread; its progress shows on the pill and the bus.

    options(state) -> [(label, action)]   pure, for tests
    show(app)                             the alert, then runs the chosen action
"""
from __future__ import annotations

import threading
from typing import Optional

from lippy import bus, local_llm

PRIVACY = ("The offline model runs on your Mac with Apple's MLX: no key, no cost, and nothing you "
           "mouth leaves your Mac. It's less accurate than Claude, especially on long or unusual "
           "sentences. It downloads once from Hugging Face ({size}, {licence} licence).")


def state(has_claude: Optional[bool] = None) -> dict:
    from lippy import settings
    m = local_llm.chosen()
    return {"engine": str(settings.get("cleanup_engine", "auto")),
            "has_claude": local_llm._has_claude_access() if has_claude is None else has_claude,
            "installed": local_llm.installed(m),
            "downloading": local_llm.download_progress() is not None,
            "runtime": local_llm.runtime_available(),
            "model": m}


def options(st: dict) -> list[tuple[str, str]]:
    """Buttons for the alert, first = default. Actions: download, use_local, use_claude,
    add_key, remove, cancel."""
    out: list[tuple[str, str]] = []
    if not st["runtime"]:
        return [("Add Claude Key…", "add_key"), ("Cancel", "cancel")]
    if st["downloading"]:
        return [("OK", "cancel")]
    if not st["installed"]:
        out.append((f"Download Offline Model ({st['model'].size_bytes / 1e9:.1f} GB)", "download"))
    elif st["engine"] != "local":
        out.append(("Use Offline Model", "use_local"))
    if st["engine"] == "local" or not st["has_claude"]:
        out.append(("Use Claude" if st["has_claude"] else "Add Claude Key…",
                    "use_claude" if st["has_claude"] else "add_key"))
    if st["installed"]:
        out.append(("Delete Offline Model", "remove"))
    out.append(("Cancel", "cancel"))
    return out[:4] if len(out) <= 4 else out[:3] + [("Cancel", "cancel")]


def describe(st: dict) -> tuple[str, str]:
    m = st["model"]
    if not st["runtime"]:
        return ("The offline model isn't available",
                "This build of Lippy doesn't include the MLX runtime. Add your Claude key instead.")
    now = {"local": "the offline model", "claude": "Claude"}.get(
        local_llm.engine(st["has_claude"], st["installed"]) or "", "nothing yet")
    if st["downloading"]:
        p = local_llm.download_progress() or 0.0
        return (f"Downloading the offline model… {int(p * 100)}%",
                "You can keep using Lippy; it switches over when the download finishes.")
    text = PRIVACY.format(size=f"{m.size_bytes / 1e9:.1f} GB", licence=m.licence)
    return (f"Lippy is using {now}", text)


def show(app) -> None:
    st = state()
    title, text = describe(st)
    opts = options(st)
    from lippy.model_recovery import _alert
    i = _alert(title, text, tuple(label for label, _ in opts))
    action = opts[i][1] if 0 <= i < len(opts) else "cancel"
    run(app, action)


def run(app, action: str) -> None:
    from lippy import settings
    if action == "download":
        start_download(app)
    elif action == "use_local":
        settings.set("cleanup_engine", "local")
        threading.Thread(target=local_llm.warm, daemon=True).start()
        _log(app, "repair step: offline model")
    elif action == "use_claude":
        settings.set("cleanup_engine", "claude")
        _log(app, "repair step: Claude")
    elif action == "add_key":
        from lippy import onboarding
        onboarding.show(app, step="key")
    elif action == "remove":
        local_llm.remove()
        if settings.get("cleanup_engine", "auto") == "local":
            settings.set("cleanup_engine", "auto")
        _log(app, "offline model deleted")


def start_download(app) -> None:
    def progress(frac: float) -> None:
        bus.publish("local_model", phase="download", progress=frac)

    def work():
        from lippy import settings
        try:
            local_llm.download(progress)
        except Exception as e:  # noqa: BLE001
            _log(app, f"offline model download failed: {e!r}")
            bus.publish("local_model", phase="error", text=str(e))
            return
        if not local_llm._has_claude_access() or settings.get("cleanup_engine", "auto") == "local":
            settings.set("cleanup_engine", "local")
        _log(app, "offline model downloaded")
        bus.publish("local_model", phase="ready")
        local_llm.warm()

    threading.Thread(target=work, name="local-model-download", daemon=True).start()


def _log(app, text: str) -> None:
    log = getattr(app, "_log", None)
    if log:
        log(text)
