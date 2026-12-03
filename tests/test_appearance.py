"""Look settings (lippy/appearance.py): defaults, the NSAppearance mapping, the pill glow hook."""
import pytest

from lippy import appearance, settings


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "path", lambda: tmp_path / "settings.json")
    settings._reset_for_tests()
    yield
    settings._reset_for_tests()


def test_defaults(fresh):
    assert settings.get("appearance") == "system"
    assert settings.get("pill_glow") is True
    assert settings.get("pill_glow_style") == "auto"
    assert {v for v, _ in appearance.CHOICES} == {"system", "light", "dark"}
    assert [v for v, _ in appearance.GLOW_STYLES] == ["auto", "chromatic", "metallic", "soft"]
    assert dict(appearance.GLOW_STYLES)["auto"] == "Automatic"


def test_auto_resolves_by_appearance():
    assert appearance.resolve_glow_style("auto", dark=False) == "chromatic"
    assert appearance.resolve_glow_style("auto", dark=True) == "metallic"
    for style in ("chromatic", "metallic", "soft"):          # explicit choices win in both modes
        assert appearance.resolve_glow_style(style, dark=False) == style
        assert appearance.resolve_glow_style(style, dark=True) == style
    for junk in (None, "", "rainbow", 3, "AUTO"):            # unknown -> auto
        assert appearance.resolve_glow_style(junk, dark=True) == "metallic"
    assert appearance.normalize_glow_style(" Metallic ") == "metallic"
    assert appearance.normalize_glow_style("bogus") == "auto"


def test_saved_styles_survive_the_new_default(fresh):
    """Migration: a style saved by an older version (soft / chromatic) is kept as is; only users
    who never picked one get the new "auto" default."""
    import json
    for saved in ("soft", "chromatic"):
        settings.path().write_text(json.dumps({"pill_glow_style": saved}))
        settings._reset_for_tests()
        assert settings.get("pill_glow_style") == saved
        assert appearance.resolve_glow_style(settings.get("pill_glow_style"), dark=True) == saved
    settings.path().write_text(json.dumps({"pill_glow_style": "neon"}))   # junk from the future
    settings._reset_for_tests()
    assert appearance.normalize_glow_style(settings.get("pill_glow_style")) == "auto"


def test_ns_appearance_name():
    assert appearance.ns_appearance_name("light") == "NSAppearanceNameAqua"
    assert appearance.ns_appearance_name("dark") == "NSAppearanceNameDarkAqua"
    assert appearance.ns_appearance_name("Dark ") == "NSAppearanceNameDarkAqua"
    for v in ("system", "", None, "purple", 3):
        assert appearance.ns_appearance_name(v) is None


def test_names_match_appkit():
    try:
        from AppKit import NSAppearanceNameAqua, NSAppearanceNameDarkAqua
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"no AppKit: {e!r}")
    assert appearance.ns_appearance_name("light") == NSAppearanceNameAqua
    assert appearance.ns_appearance_name("dark") == NSAppearanceNameDarkAqua


class GlowPill:
    def __init__(self):
        self.calls = []

    def set_glow_enabled(self, on):
        self.calls.append(("enabled", on))

    def set_glow_style(self, style):
        self.calls.append(("style", style))


def test_apply_pill_forwards_settings(fresh):
    p = GlowPill()
    appearance.apply_pill(p)
    assert p.calls == [("enabled", True), ("style", "auto")]
    settings.update(pill_glow=False, pill_glow_style="soft")
    p.calls.clear()
    appearance.apply_pill(p)
    assert p.calls == [("enabled", False), ("style", "soft")]
    settings.update(pill_glow=True, pill_glow_style="metallic")
    p.calls.clear()
    appearance.apply_pill(p)
    assert p.calls == [("enabled", True), ("style", "metallic")]


def test_apply_pill_without_methods_or_failing(fresh):
    appearance.apply_pill(None)
    appearance.apply_pill(object())          # an older pill: nothing to call, no error

    class Broken:
        def set_glow_enabled(self, on):
            raise RuntimeError("boom")

    appearance.apply_pill(Broken())          # never raises


def test_apply_never_raises(fresh, monkeypatch):
    from lippy import home
    seen = []
    monkeypatch.setattr(home, "appearance_changed", lambda: seen.append(1))
    appearance.apply("not-a-mode")           # on the main thread here: runs inline
    appearance.apply(None)
    assert seen == [1, 1]
