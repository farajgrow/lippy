"""When the first-launch model download gives up: let the user get the model another way.

The download (lippy/model_download.py, driven by SilentApp._ensure_checkpoint) stops retrying after
a few attempts, at once on a Google Drive quota page or a checksum mismatch, and shows a message
whose "Options…" button (or the menu bar items) runs one of these actions:

    model_fix      an alert offering the three below
    model_manual   open the download link in the browser
    model_locate   choose the downloaded file: verified (size + sha256), then put in place
    model_retry    try the download again

Main thread (pill button / menu). Verifying 1 GB takes a few seconds, so it runs on a thread.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Optional

from lippy import bus, config

ACTIONS = ("model_fix", "model_manual", "model_locate", "model_retry")


def browser_url(url: Optional[str] = None) -> str:
    """The page to open in a browser. For the Google Drive direct-download link that is the file's
    Drive page: it shows the file name and size, and when the quota is hit lets a signed-in user
    still download it (or add it to their Drive)."""
    url = url or config.VSR_CKPT_URL
    m = re.search(r"(?:drive|docs)(?:\.usercontent)?\.google\.com/.*[?&]id=([A-Za-z0-9_-]+)", url)
    if m:
        return f"https://drive.google.com/file/d/{m.group(1)}/view"
    return url


def run(app, action: str) -> None:
    if action == "model_fix":
        choose(app)
    elif action == "model_manual":
        open_in_browser(app)
    elif action == "model_locate":
        locate(app)
    elif action == "model_retry":
        retry(app)


def retry(app) -> None:
    ev = getattr(app, "model_retry", None)
    if ev is not None:
        ev.set()


def open_in_browser(app) -> None:
    from lippy import permissions
    url = browser_url()
    app._log(f"lip-reading model: opening {url} for a manual download")
    try:
        permissions._open_url(url)
    except Exception:  # noqa: BLE001
        import subprocess
        subprocess.Popen(["open", url])


def choose(app) -> None:
    m = getattr(app, "model_failure", None)
    title = m.title if m is not None else "Get the lip-reading model"
    size = f"{config.VSR_CKPT_SIZE / 1e9:.1f} GB"
    text = ((m.detail + "\n\n") if m is not None and m.detail else "") + (
        f"To download it yourself: click Download in Browser, save the file ({config.VSR_CKPT_NAME}, "
        f"{size}), then come back and click Locate Model File… to choose it. Lippy checks that it's "
        "the right file before using it.")
    i = _alert(title, text, ("Download in Browser", "Locate Model File…", "Try Again", "Cancel"))
    if i == 0:
        open_in_browser(app)
    elif i == 1:
        locate(app)
    elif i == 2:
        retry(app)


def locate(app) -> None:
    path = _open_panel()
    if path is None:
        return
    threading.Thread(target=install, args=(app, path), name="model-locate", daemon=True).start()


def install(app, path: Path) -> bool:
    """Verify `path` and put it in place, then let the waiting download loop pick it up."""
    from lippy import messages, model_download

    def progress(done, total, phase):
        frac = done / total if total else 0.0
        bus.publish("model", text=f"Checking {Path(path).name}… {frac:.0%}", done=done, total=total,
                    phase="verify")

    app._log(f"lip-reading model: checking {path}")
    try:
        dest = model_download.install_local(Path(path), progress=progress)
    except Exception as e:  # noqa: BLE001
        app._log(f"lip-reading model: {path} rejected: {e}")
        m = messages.for_kind("model_download_failed", title="That isn't the lip-reading model",
                              detail=str(e))
        app.model_failure = m
        bus.publish("model", text=m.title, phase="error")
        _call_main(_alert, m.title, f"{e}.\n\nChoose the file named {config.VSR_CKPT_NAME} "
                   f"({config.VSR_CKPT_SIZE:,} bytes).")
        return False
    app._log(f"lip-reading model installed from {path} -> {dest}")
    retry(app)
    return True


# ------------------------------------------------------------------------- AppKit
def _alert(title: str, text: str, buttons=("OK",)) -> int:
    from AppKit import NSAlert, NSApplication
    a = NSAlert.alloc().init()
    a.setMessageText_(title)
    a.setInformativeText_(text)
    for b in buttons:
        a.addButtonWithTitle_(b)
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    return int(a.runModal()) - 1000      # 0 = first button


def _open_panel() -> Optional[Path]:
    from AppKit import NSApplication, NSOpenPanel
    panel = NSOpenPanel.openPanel()
    panel.setTitle_("Locate the lip-reading model")
    panel.setMessage_(f"Choose {config.VSR_CKPT_NAME} ({config.VSR_CKPT_SIZE / 1e9:.1f} GB), "
                      "the file you downloaded.")
    panel.setPrompt_("Use This File")
    panel.setCanChooseFiles_(True)
    panel.setCanChooseDirectories_(False)
    panel.setAllowsMultipleSelection_(False)
    downloads = Path.home() / "Downloads"
    if downloads.is_dir():
        from Foundation import NSURL
        panel.setDirectoryURL_(NSURL.fileURLWithPath_(str(downloads)))
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    if panel.runModal() != 1:            # NSModalResponseOK
        return None
    urls = panel.URLs()
    return Path(str(urls[0].path())) if urls and len(urls) else None


def _call_main(fn, *a) -> None:
    try:
        from PyObjCTools import AppHelper
        AppHelper.callAfter(fn, *a)
    except Exception:  # noqa: BLE001
        pass
