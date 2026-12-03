"""First-launch model download against a local HTTP server (Range / resume / verify / retry)."""
import hashlib
import http.server
import threading
from pathlib import Path

import pytest

from lippy import config, model_download

BLOB = bytes(range(256)) * 4096 + b"tail"          # ~1 MB


class _Handler(http.server.BaseHTTPRequestHandler):
    cut_after = None          # serve only this many bytes, then close (simulates a dropped link)
    honour_range = True
    html = False
    blob = BLOB
    hits: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        cls = type(self)
        cls.hits.append(self.headers.get("Range"))
        if cls.html:
            body = b"<html>quota exceeded</html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        start = 0
        rng = self.headers.get("Range")
        if rng and cls.honour_range:
            start = int(rng.split("=")[1].split("-")[0])
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(BLOB) - 1}/{len(BLOB)}")
        else:
            self.send_response(200)
        body = cls.blob[start:]
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if cls.cut_after is not None:
            body, cls.cut_after = body[: cls.cut_after], None   # only the first response is cut
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def server():
    class H(_Handler):
        hits = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield H, f"http://127.0.0.1:{srv.server_address[1]}/model.pth"
    srv.shutdown()


SHA = hashlib.sha256(BLOB).hexdigest()


def _dl(url, dest, sha=SHA, **kw):
    seen = []
    kw.setdefault("sleep", lambda s: None)
    p = model_download.download(url, dest, len(BLOB), sha, lambda d, t, ph: seen.append((d, t, ph)), **kw)
    return p, seen


def test_download_verifies_and_reports_progress(server, tmp_path):
    H, url = server
    p, seen = _dl(url, tmp_path / "m.pth")
    assert p.read_bytes() == BLOB
    assert not (tmp_path / "m.pth.part").exists()
    assert seen[-1][2] in ("download", "verify")
    assert any(ph == "download" and d == len(BLOB) for d, _, ph in seen)


def test_dropped_connection_resumes_with_range(server, tmp_path):
    H, url = server
    H.cut_after = 300_000
    p, _ = _dl(url, tmp_path / "m.pth")
    assert p.read_bytes() == BLOB
    assert H.hits[0] is None and H.hits[1] == "bytes=300000-"


def test_partial_file_from_earlier_launch_is_resumed(server, tmp_path):
    H, url = server
    (tmp_path / "m.pth.part").write_bytes(BLOB[:12345])
    p, _ = _dl(url, tmp_path / "m.pth")
    assert p.read_bytes() == BLOB
    assert H.hits == ["bytes=12345-"]


def test_server_ignoring_range_restarts_cleanly(server, tmp_path):
    H, url = server
    H.honour_range = False
    (tmp_path / "m.pth.part").write_bytes(b"x" * 999)
    p, _ = _dl(url, tmp_path / "m.pth")
    assert p.read_bytes() == BLOB


def test_checksum_mismatch_fails_and_leaves_no_file(server, tmp_path):
    H, url = server
    with pytest.raises(model_download.DownloadError, match="checksum"):
        _dl(url, tmp_path / "m.pth", sha="0" * 64, retries=1)
    assert not (tmp_path / "m.pth").exists()
    assert not (tmp_path / "m.pth.part").exists()


def test_html_page_is_not_saved_as_model(server, tmp_path):
    H, url = server
    H.html = True
    with pytest.raises(model_download.DownloadError, match="web page"):
        _dl(url, tmp_path / "m.pth", retries=0)
    assert not (tmp_path / "m.pth").exists()


def test_ensure_checkpoint_uses_existing_file_without_network(monkeypatch, tmp_path):
    f = tmp_path / "have.pth"
    f.write_bytes(b"x")
    monkeypatch.setattr(config, "VSR_CKPT", f)
    monkeypatch.setattr(config, "VSR_CKPT_URL", "http://127.0.0.1:9/never")
    assert model_download.ensure_checkpoint() == f


def test_ensure_checkpoint_downloads_to_user_models_dir(server, monkeypatch, tmp_path):
    H, url = server
    dest = tmp_path / "models" / "ckpt.pth"
    monkeypatch.setattr(config, "VSR_CKPT", dest)
    monkeypatch.setattr(config, "USER_VSR_CKPT", dest)
    monkeypatch.setattr(config, "VSR_CKPT_URLS", [url])
    monkeypatch.setattr(config, "VSR_CKPT_SIZE", len(BLOB))
    monkeypatch.setattr(config, "VSR_CKPT_SHA256", SHA)
    assert model_download.ensure_checkpoint() == dest
    assert Path(config.VSR_CKPT) == dest and dest.read_bytes() == BLOB


def test_default_url_is_a_direct_download():
    assert config.VSR_CKPT_URL.startswith("https://")
    assert "confirm=t" in config.VSR_CKPT_URL      # skips Drive's "can't scan for viruses" page
    assert len(config.VSR_CKPT_SHA256) == 64 and config.VSR_CKPT_SIZE > 900_000_000


def test_quota_page_is_final_no_retries(server, tmp_path):
    H, url = server
    H.html = True
    with pytest.raises(model_download.QuotaError):
        _dl(url, tmp_path / "m.pth", retries=5)
    assert len(H.hits) == 1                       # gave up at once: retrying a quota page won't help


def test_tiny_non_html_body_counts_as_error_page(server, tmp_path, monkeypatch):
    H, url = server
    H.blob = b"Quota exceeded. Too many users have viewed or downloaded this file recently."
    with pytest.raises(model_download.QuotaError):
        model_download.download(url, tmp_path / "m.pth", 50_000_000, SHA, retries=3, sleep=lambda s: None)
    assert len(H.hits) == 1


def test_checksum_mismatch_is_final(server, tmp_path):
    H, url = server
    with pytest.raises(model_download.ChecksumError):
        _dl(url, tmp_path / "m.pth", sha="0" * 64, retries=5)
    assert len(H.hits) == 1
    assert not (tmp_path / "m.pth.part").exists()


def test_install_local_verifies_and_places(tmp_path):
    src = tmp_path / "Downloads" / "vsr.pth"
    src.parent.mkdir()
    src.write_bytes(BLOB)
    dest = tmp_path / "models" / "vsr.pth"
    (dest.parent).mkdir()
    (dest.parent / "vsr.pth.part").write_bytes(b"old")
    assert model_download.install_local(src, dest, len(BLOB), SHA) == dest
    assert dest.read_bytes() == BLOB and src.exists()
    assert not (dest.parent / "vsr.pth.part").exists()


def test_install_local_rejects_wrong_files(tmp_path):
    dest = tmp_path / "m.pth"
    page = tmp_path / "page.html"
    page.write_bytes(b"<html>quota</html>")
    with pytest.raises(model_download.DownloadError, match="web page"):
        model_download.install_local(page, dest, len(BLOB), SHA)
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"x" * len(BLOB))
    with pytest.raises(model_download.ChecksumError):
        model_download.install_local(bad, dest, len(BLOB), SHA)
    assert not dest.exists()


def test_ensure_checkpoint_falls_back_to_the_next_source(server, monkeypatch, tmp_path):
    H, url = server
    dest = tmp_path / "models" / "ckpt.pth"
    monkeypatch.setattr(config, "VSR_CKPT", dest)
    monkeypatch.setattr(config, "USER_VSR_CKPT", dest)
    # the first source refuses (nothing listens on port 9), the second serves the file
    monkeypatch.setattr(config, "VSR_CKPT_URLS", ["http://127.0.0.1:9/mirror.pth", url])
    monkeypatch.setattr(config, "VSR_CKPT_SIZE", len(BLOB))
    monkeypatch.setattr(config, "VSR_CKPT_SHA256", SHA)
    import time as _t
    t0 = _t.monotonic()
    assert model_download.ensure_checkpoint() == dest
    assert _t.monotonic() - t0 < 15          # the dead mirror is abandoned quickly
    assert dest.read_bytes() == BLOB


def test_mirror_is_tried_first_then_the_authors_link():
    if __import__("os").environ.get("LIPPY_MODEL_URL"):
        return
    assert config.VSR_CKPT_URLS[0] == config.VSR_CKPT_MIRROR_URL
    assert config.VSR_CKPT_MIRROR_URL.startswith("https://github.com/")
    assert config.VSR_CKPT_URLS[-1] == config.VSR_CKPT_URL      # the authors' Drive link last
