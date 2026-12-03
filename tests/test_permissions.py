from lippy import login_item, permissions


def test_status_keys_and_types():
    s = permissions.status()
    assert set(s) == {"camera", "accessibility", "input_monitoring"}
    for v in s.values():
        assert v is None or isinstance(v, bool)


def test_missing_is_subset_of_kinds():
    m = permissions.missing()
    assert isinstance(m, list)
    assert set(m) <= set(permissions.KINDS)


def test_missing_reflects_status(monkeypatch):
    monkeypatch.setattr(permissions, "status",
                        lambda: {"camera": True, "accessibility": False, "input_monitoring": None})
    assert permissions.missing() == ["accessibility", "input_monitoring"]


def test_open_settings_urls():
    opened = []
    for kind, pane in [("camera", "Privacy_Camera"), ("accessibility", "Privacy_Accessibility"),
                       ("input_monitoring", "Privacy_ListenEvent")]:
        assert permissions.open_settings(kind, opener=opened.append) is True
        assert opened[-1] == f"x-apple.systempreferences:com.apple.preference.security?{pane}"
    assert len(opened) == 3


def test_open_settings_default_opener_is_mockable(monkeypatch):
    opened = []
    monkeypatch.setattr(permissions, "_open_url", lambda url: opened.append(url) or True)
    assert permissions.open_settings("camera") is True
    assert opened == ["x-apple.systempreferences:com.apple.preference.security?Privacy_Camera"]


def test_open_settings_unknown_kind_and_failing_opener():
    assert permissions.open_settings("nope", opener=lambda u: True) is False

    def boom(url):
        raise RuntimeError("no")
    assert permissions.open_settings("camera", opener=boom) is False


def test_status_never_raises_when_backends_break(monkeypatch):
    def broken():
        raise OSError("no IOKit")
    monkeypatch.setattr(permissions, "_iokit_lib", broken)
    assert permissions.input_monitoring_status() is None
    assert permissions.request_input_monitoring() is None


def test_login_item_outside_bundle():
    assert login_item.in_bundle() is False
    assert login_item.is_enabled() is None
    assert login_item.set_enabled(True) is False
