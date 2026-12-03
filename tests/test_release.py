"""Version plumbing and release tooling (no building, signing or network)."""
import os
import re
import subprocess
import sys
from pathlib import Path

import lippy
from lippy import config, model_download

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "packaging"))
import bundle  # noqa: E402


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", lippy.__version__)


def test_bundle_reads_the_one_version():
    assert bundle.read_version(REPO) == lippy.__version__
    out = subprocess.run([sys.executable, str(REPO / "packaging" / "bundle.py"), "--print-version"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == lippy.__version__


def test_read_version_parses_without_importing(tmp_path):
    (tmp_path / "lippy").mkdir()
    (tmp_path / "lippy" / "__init__.py").write_text('raise SystemExit("never imported")\n__version__ = "9.8.7"\n')
    assert bundle.read_version(tmp_path) == "9.8.7"


def test_build_script_has_no_hardcoded_version():
    s = (REPO / "tools" / "build_release.sh").read_text()
    assert "--print-version" in s
    assert not re.search(r"LIPPY_VERSION:-\d", s)


def test_changelog_has_a_section_for_this_version():
    s = (REPO / "CHANGELOG.md").read_text()
    assert "## [Unreleased]" in s
    assert f"## [{lippy.__version__}]" in s


def _env(**kw):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("LIPPY_SPARKLE", "LIPPY_ALLOW", "LIPPY_APPCAST", "LIPPY_VERSION",
                                      "LIPPY_RELEASE_REPO"))}
    env.update(kw)
    return env


def test_release_build_refuses_without_sparkle_key():
    r = subprocess.run(["bash", str(REPO / "tools" / "build_release.sh"), "--no-dmg"],
                       capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode == 1
    assert "LIPPY_SPARKLE_PUBLIC_KEY" in r.stderr


def test_release_build_refuses_placeholder_feed():
    key = "A" * 43 + "="
    feed = "https://github.com/OWNER/REPO/releases/latest/download/appcast.xml"
    r = subprocess.run(["bash", str(REPO / "tools" / "build_release.sh"), "--no-dmg"],
                       capture_output=True, text=True, timeout=60,
                       env=_env(LIPPY_SPARKLE_PUBLIC_KEY=key, LIPPY_APPCAST_URL=feed))
    assert r.returncode == 1
    assert "placeholder" in r.stderr


def test_release_build_refuses_placeholder_repo():
    r = subprocess.run(["bash", str(REPO / "tools" / "build_release.sh"), "--no-dmg"],
                       capture_output=True, text=True, timeout=60,
                       env=_env(LIPPY_RELEASE_REPO="farajgrow/lippy", LIPPY_ALLOW_NO_UPDATES="1"))
    assert r.returncode == 1
    assert "LIPPY_RELEASE_REPO" in r.stderr


def test_release_build_defaults_to_the_public_repo():
    s = (REPO / "tools" / "build_release.sh").read_text()
    assert 'RELEASE_REPO="${LIPPY_RELEASE_REPO:-farajgrow/lippy}"' in s
    assert 'plutil -replace LippyRepo -string "$RELEASE_REPO"' in s
    assert 'LIPPY_RELEASE_REPO="$SLUG"' in (REPO / "tools" / "release.sh").read_text()


def test_minimum_macos_is_consistent():
    plist = (REPO / "packaging" / "Info.plist.in").read_text()
    m = re.search(r"<key>LSMinimumSystemVersion</key>\s*<string>([\d.]+)</string>", plist)
    assert m and m.group(1) == "14.6"
    for script in ("build_release.sh", "build_app.sh"):
        assert f"-mmacosx-version-min={m.group(1)} " in (REPO / "tools" / script).read_text()
    assert "sparkle:minimumSystemVersion" in (REPO / "tools" / "release.sh").read_text()


def test_release_dry_run_prints_the_plan():
    r = subprocess.run(["bash", str(REPO / "tools" / "release.sh")], capture_output=True, text=True,
                       env=_env(LIPPY_RELEASE_REPO="example/lippy"), timeout=60)
    assert r.returncode == 0, r.stderr
    v = lippy.__version__
    assert f"gh release create v{v}" in r.stdout
    assert "--publish" in r.stdout and "dry run" in r.stdout
    assert f"https://github.com/example/lippy/releases/download/v{v}/" in r.stdout
    assert "generate_appcast" in r.stdout


def test_release_publish_needs_notarisation():
    r = subprocess.run(["bash", str(REPO / "tools" / "release.sh"), "--publish", "--no-notarize"],
                       capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode == 2 and "notarisation" in r.stderr


def test_model_notice():
    n = model_download.model_notice()
    assert "non-commercial research use only" in n["text"]
    assert "~1 GB" in n["text"] and "authors" in n["text"]
    assert n["download_url"] == config.VSR_CKPT_URL
    assert n["size_text"].endswith("GB")


def test_bundle_ships_licence_files(tmp_path):
    res = tmp_path / "Lippy.app" / "Contents" / "Resources"
    bundle.copy_licenses(REPO, res)
    for name in bundle.LICENSE_FILES:
        assert (res / name).read_bytes() == (REPO / name).read_bytes()
    assert set(bundle.LICENSE_FILES) == {"LICENSE", "NOTICE", "MODEL_LICENSE.md", "THIRD_PARTY_LICENSES.md"}
    import selftest
    assert set(selftest.LICENSE_FILES) == set(bundle.LICENSE_FILES)
    dmg = (REPO / "tools" / "make_dmg.sh").read_text()
    assert all(n in dmg for n in bundle.LICENSE_FILES) and "Licenses" in dmg


def test_bundle_refuses_missing_licence(tmp_path):
    import pytest
    (tmp_path / "LICENSE").write_text("x")
    with pytest.raises(SystemExit):
        bundle.copy_licenses(tmp_path, tmp_path / "out")
