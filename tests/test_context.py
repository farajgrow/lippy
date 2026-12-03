from unittest import mock

from lippy import context
from lippy.types import Style


def _front(name, bundle, browser_text=""):
    context._cache.update(bundle=None, t=0.0, value="")
    return (mock.patch.object(context, "_front_app", return_value=(name, bundle)),
            mock.patch.object(context, "_browser_text", return_value=browser_text))


def run(name, bundle, text=""):
    a, b = _front(name, bundle, text)
    with a, b:
        return context.frontmost()


def test_known_app():
    c = run("Slack", "com.tinyspeck.slackmacgap")
    assert c.style == Style.CHAT and c.app_name == "Slack"
    assert run("Mail", "com.apple.mail").style == Style.EMAIL


def test_unknown_app_default():
    assert run("Foo", "com.foo.bar").style == Style.PROMPT


def test_browser_mapping():
    chrome = "com.google.Chrome"
    assert run("Google Chrome", chrome, "https://mail.google.com/mail/u/0 Inbox").style == Style.EMAIL
    assert run("Google Chrome", chrome, "https://docs.google.com/document/d/1 Notes").style == Style.DOC
    assert run("Arc", "company.thebrowser.Browser", "https://app.slack.com/client").style == Style.CHAT
    assert run("Safari", "com.apple.Safari", "https://claude.ai/new Claude").style == Style.PROMPT
    assert run("Google Chrome", chrome, "https://chatgpt.com/ x").style == Style.PROMPT


def test_browser_unmapped_or_failed_uses_default():
    assert run("Google Chrome", "com.google.Chrome", "https://example.com").style == Style.PROMPT
    assert run("Google Chrome", "com.google.Chrome", "").style == Style.PROMPT


def test_osascript_failure_ignored():
    context._cache.update(bundle=None, t=0.0, value="")
    with mock.patch.object(context, "_front_app", return_value=("Safari", "com.apple.Safari")), \
         mock.patch("subprocess.run", side_effect=TimeoutError):
        assert context.frontmost().style == Style.PROMPT


def test_real_frontmost_runs():
    assert context.frontmost().style in set(Style)
