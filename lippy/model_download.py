"""First-launch download of the lip-reading checkpoint (~1 GB) into config.USER_MODELS_DIR.

    ensure_checkpoint(progress=cb)  ->  Path of a verified checkpoint (downloads if missing)

- Plain HTTPS with urllib (no gdown). Google Drive's drive.usercontent.google.com endpoint with
  confirm=t serves large files directly and honours Range requests.
- Resumable: bytes go to <name>.part; a retry (or the next launch) continues with a Range request.
  If the server ignores Range (200 instead of 206), it starts over.
- Verified: size and sha256 must match config.VSR_CKPT_SIZE / VSR_CKPT_SHA256 before the file is
  renamed into place, so a half or wrong file is never loaded.
- Retries with backoff on network errors. Two failures are final (no retry, the caller asks the
  user): a web page instead of the file (QuotaError: Google Drive's download quota, or a broken
  link) and a checksum mismatch (ChecksumError: the bad file is deleted).
- install_local(path) verifies and installs a checkpoint the user downloaded by hand.

HOSTING: config.VSR_CKPT_URLS, tried in order by download_any(): an unmodified mirror on GitHub
(farajgrow/lippy-models, so a launch rush doesn't hit Google Drive's daily quota; one quick retry),
then the Auto-AVSR authors' own Google Drive file. The weights stay non-commercial research use only
(MODEL_LICENSE.md); the user sees MODEL_NOTICE (model_notice()) first. Self-hosters can set
LIPPY_MODEL_URL (replaces both); size and sha256 stay the same for the same file.

CLI (dev):  python -m lippy.model_download [--url URL] [--dest PATH]
"""
from __future__ import annotations

import hashlib
import http.client
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

from lippy import config

CHUNK = 1 << 20                 # 1 MiB
RETRIES = 6
BACKOFF_S = (2, 5, 10, 20, 30, 60)
TIMEOUT_S = 30
USER_AGENT = "Lippy-model-download/1"

# Shown before the download starts (onboarding / first launch). Plain language; keep it short.
MODEL_NOTICE_TITLE = "About the lip-reading model"
MODEL_NOTICE = (
    "The lip-reading model (~1 GB) is made by the Auto-AVSR research project, not by Lippy. It "
    "downloads from an unmodified mirror, or from its authors' own link. Its weights are licensed for non-commercial research use only, because of the "
    "video datasets it was trained on. By downloading it you agree to use it only for "
    "non-commercial research and evaluation. The download happens once; after that, lip reading "
    "runs entirely on your Mac."
)
MODEL_SOURCE_URL = "https://github.com/mpc001/auto_avsr"     # the authors' project (licence terms)


def model_notice() -> dict:
    """The notice to show before downloading: title, text, size, where it comes from, and a link."""
    return {"title": MODEL_NOTICE_TITLE, "text": MODEL_NOTICE,
            "size_bytes": int(config.VSR_CKPT_SIZE),
            "size_text": f"{config.VSR_CKPT_SIZE / 1e9:.1f} GB",
            "download_url": config.VSR_CKPT_URL,
            "more_info_url": MODEL_SOURCE_URL}


# progress(done_bytes, total_bytes, phase) with phase "download" | "verify"
Progress = Callable[[int, int, str], None]


class DownloadError(RuntimeError):
    fatal = False          # True: retrying won't help, ask the user (download by hand / locate)


class QuotaError(DownloadError):
    """The host sent a web page (Google Drive quota / virus-scan / missing-file page), not the file."""
    fatal = True


class ChecksumError(DownloadError):
    """The whole file arrived but its sha256 is wrong. The file has been deleted."""
    fatal = True


HTML_MAX_BYTES = 1_000_000      # a response this small, when we expect ~1 GB, is an error page
QUOTA_HINT = ("Google Drive is refusing the download right now (it limits how often a shared file "
              "can be downloaded). Download the model in your browser, then choose it with "
              "Locate model file…, or try again later.")


def _ssl_context() -> ssl.SSLContext:
    """python.org's OpenSSL looks for certificates inside /Library/Frameworks/Python.framework,
    which doesn't exist in the bundle or on a clean Mac: use certifi's CA bundle when present."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def sha256_file(path: Path, progress: Optional[Progress] = None, total: int = 0) -> str:
    h = hashlib.sha256()
    done = 0
    last = 0.0
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK * 4)
            if not b:
                break
            h.update(b)
            done += len(b)
            if progress and time.monotonic() - last > 0.25:
                last = time.monotonic()
                progress(done, total or done, "verify")
    return h.hexdigest()


def is_valid(path: Path, size: int, sha256: str) -> bool:
    try:
        return path.stat().st_size == size and sha256_file(path) == sha256
    except OSError:
        return False


def _fetch(url: str, part: Path, size: int, progress: Optional[Progress]) -> None:
    """One attempt: append to `part` from where it stops."""
    have = part.stat().st_size if part.exists() else 0
    if size and have > size:
        part.unlink()
        have = 0
    if size and have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=TIMEOUT_S, context=_ssl_context()) as r:
        status = getattr(r, "status", 200)
        ctype = (r.headers.get("Content-Type", "") or "").lower()
        clen = r.headers.get("Content-Length")
        remaining = (size - have) if (size and have and status == 206) else size
        tiny = (clen is not None and clen.isdigit() and remaining
                and int(clen) < min(HTML_MAX_BYTES, remaining))
        if "text/html" in ctype or tiny:
            # Drive answers with a small HTML page for quota / virus-scan warnings / missing files.
            raise QuotaError("the model host returned a web page instead of the file "
                             "(Google Drive download quota or link problem)")
        if have and status != 206:
            have = 0                      # server ignored Range: start over
        mode = "ab" if have else "wb"
        total = size or (have + int(r.headers.get("Content-Length") or 0))
        done = have
        last = 0.0
        with open(part, mode) as f:
            while True:
                b = r.read(CHUNK)
                if not b:
                    break
                f.write(b)
                done += len(b)
                if progress and time.monotonic() - last > 0.25:
                    last = time.monotonic()
                    progress(done, total, "download")
        if progress:
            progress(done, total, "download")


def download(url: str, dest: Path, size: int, sha256: str, progress: Optional[Progress] = None,
             retries: int = RETRIES, backoff=BACKOFF_S, sleep=time.sleep) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_err: Optional[BaseException] = None
    for attempt in range(retries + 1):
        try:
            _fetch(url, part, size, progress)
            got = part.stat().st_size
            if size and got < size:
                raise DownloadError(f"connection closed early ({got} of {size} bytes)")
            if size and got != size:
                part.unlink(missing_ok=True)
                raise DownloadError(f"wrong size: {got} bytes, expected {size}")
            digest = sha256_file(part, progress, got)
            if sha256 and digest != sha256:
                part.unlink(missing_ok=True)   # never keep (or resume) a corrupt file
                raise ChecksumError(f"checksum mismatch (sha256 {digest[:12]}…)")
            os.replace(part, dest)
            return dest
        except (OSError, DownloadError, urllib.error.URLError, http.client.HTTPException) as e:
            if getattr(e, "fatal", False):
                raise
            last_err = e
            if attempt >= retries:
                break
            wait = backoff[min(attempt, len(backoff) - 1)] if backoff else 0
            print(f"model download attempt {attempt + 1} failed ({e}); retrying in {wait}s", flush=True)
            if wait:
                sleep(wait)
    raise DownloadError(f"model download failed: {last_err}")


def install_local(src: Path, dest: Optional[Path] = None, size: Optional[int] = None,
                  sha256: Optional[str] = None, progress: Optional[Progress] = None) -> Path:
    """Verify a checkpoint the user downloaded by hand (size + sha256), then put it in place
    (a hard link when on the same disk, else a copy; the original is left alone).
    Raises DownloadError with a user-readable message if it isn't the right file."""
    import shutil
    src = Path(src)
    dest = Path(dest or config.USER_VSR_CKPT)
    size = config.VSR_CKPT_SIZE if size is None else size
    sha256 = config.VSR_CKPT_SHA256 if sha256 is None else sha256
    try:
        got = src.stat().st_size
    except OSError as e:
        raise DownloadError(f"can't read {src.name}: {e.strerror or e}") from e
    if size and got != size:
        hint = " (that looks like a web page, not the model)" if got < HTML_MAX_BYTES else ""
        raise DownloadError(f"{src.name} is {got:,} bytes, but the model is {size:,} bytes{hint}")
    if sha256 and sha256_file(src, progress, got) != sha256:
        raise ChecksumError(f"{src.name} is the right size but its contents don't match the model "
                            "(damaged or a different file)")
    if src.resolve() == dest.resolve():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".installing")
    tmp.unlink(missing_ok=True)
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copyfile(src, tmp)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    (dest.with_name(dest.name + ".part")).unlink(missing_ok=True)
    return dest


def ensure_checkpoint(progress: Optional[Progress] = None, dest: Optional[Path] = None) -> Path:
    """A checkpoint that exists (config.VSR_CKPT, e.g. a dev checkout's models/), else download it
    to config.USER_VSR_CKPT. An existing file is trusted (verifying 1 GB costs ~2 s each launch);
    only fresh downloads are verified."""
    if dest is None and Path(config.VSR_CKPT).exists():
        return Path(config.VSR_CKPT)
    dest = Path(dest or config.USER_VSR_CKPT)
    if dest.exists():
        return dest
    path = download_any(config.VSR_CKPT_URLS, dest, config.VSR_CKPT_SIZE, config.VSR_CKPT_SHA256,
                        progress)
    config.VSR_CKPT = path
    return path


def download_any(urls, dest: Path, size: int, sha256: str, progress: Optional[Progress] = None,
                 **kw) -> Path:
    """download() from each source in turn (mirror first, then the authors' link); the last
    source's error is raised if none works. A partial file is dropped before switching source."""
    urls = [u for u in urls if u]
    last: Optional[BaseException] = None
    for i, url in enumerate(urls):
        try:
            if i:
                Path(dest).with_name(Path(dest).name + ".part").unlink(missing_ok=True)
            last_source = i + 1 == len(urls)
            # An earlier source (the mirror) gets one quick retry; the last one gets the full patience.
            opts = kw if last_source else {"retries": 1, "backoff": (3,), **kw}
            return download(url, dest, size, sha256, progress, **opts)
        except DownloadError as e:
            last = e
            if i + 1 < len(urls):
                print(f"model download from {url.split('/')[2]} failed ({e}); trying the next source",
                      flush=True)
    raise last if last else DownloadError("no model download source configured")


def _main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Download and verify the lip-reading checkpoint.")
    ap.add_argument("--url", default=config.VSR_CKPT_URL)
    ap.add_argument("--dest", default=str(config.USER_VSR_CKPT))
    a = ap.parse_args()

    def show(done, total, phase):
        pct = 100.0 * done / total if total else 0.0
        print(f"\r{phase}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)", end="", flush=True)

    p = download(a.url, Path(a.dest), config.VSR_CKPT_SIZE, config.VSR_CKPT_SHA256, show)
    print(f"\nok: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
