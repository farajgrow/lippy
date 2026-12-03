import argparse

from lippy import cleanup, config, judge
from lippy.org import DEFAULT_PERSONA, load_org, org_path
from lippy.snap import load_phrases
from lippy.types import AppContext, Hypothesis, Style

CTX = AppContext("Terminal", "com.apple.Terminal", Style.PROMPT)

# The "Who is speaking" line of the hackathon prompt, before org profiles existed.
TANDA_PERSONA_LINE = (
    "- A software engineer at Tanda (workforce management software: rosters, timesheets, shifts, "
    "leave, payroll), often prompting an AI coding tool such as Claude Code. Use this only to break "
    "ties between readings that look alike on the lips; never to reject a clear reading. They may "
    "say anything, including chat, questions and everyday sentences.")


def test_shipped_default_is_generic():
    o = load_org()
    assert o.source == str(config.ORG_FILE) and not o.errors
    assert o.org_name == ""
    assert "Tanda" not in o.persona and "software engineer" in o.persona
    assert o.dictionary == () and o.phrases == ()


def test_tanda_profile_by_name(monkeypatch):
    monkeypatch.setattr(config, "ORG", "tanda")
    o = load_org()
    assert org_path() == config.ORGS_DIR / "tanda.yaml"
    assert o.org_name == "Tanda" and "Tanda" in o.dictionary and "timesheet" in o.dictionary
    assert o.persona.startswith("A software engineer at Tanda (workforce management software")


def test_tanda_reproduces_hackathon_prompt(monkeypatch):
    monkeypatch.setattr(config, "ORG", "tanda")
    static = cleanup.build_static_system({}, cleanup._load_dictionary())
    assert TANDA_PERSONA_LINE in static
    assert "Tanda" in static.split("Dictionary (domain terms the speaker uses):")[1]


def test_default_prompt_has_no_company():
    static = cleanup.build_static_system(load_phrases(), cleanup._load_dictionary())
    assert "Tanda" not in static and "roster" not in static
    assert "- " + DEFAULT_PERSONA + " Use this only to break ties" in static
    assert "{persona}" not in static and "{airpods_section}" not in static


def test_airpods_section_only_when_enabled(monkeypatch):
    assert "AirPods hint" not in cleanup.build_static_system({}, [])
    monkeypatch.setattr(config, "AIRPODS_ENABLED", True)
    assert "AirPods hint\n- Sometimes" in cleanup.build_static_system({}, [])


def test_static_prompt_is_deterministic():   # it is the cached block: must not vary per call
    a = cleanup.build_static_system(load_phrases(), cleanup._load_dictionary())
    b = cleanup.build_static_system(load_phrases(), cleanup._load_dictionary())
    assert a == b


def test_custom_profile_by_path(tmp_path, monkeypatch):
    f = tmp_path / "acme.yaml"
    f.write_text("org_name: Acme\n"
                 "persona: |\n  An engineer at Acme   (payments: ledgers, refunds)\n"
                 "dictionary: [Acme, ledger, ledger, '  ']\n"
                 "phrases:\n  deploy_staging: Deploy to staging.\n  empty: ''\n")
    monkeypatch.setattr(config, "ORG", str(f))
    o = load_org()
    assert o.persona == "An engineer at Acme (payments: ledgers, refunds)."
    assert o.dictionary == ("Acme", "ledger")
    assert o.phrase_dict == {"deploy_staging": "Deploy to staging."}
    # merged into the app's phrase set and dictionary, org terms first
    assert load_phrases()["deploy_staging"] == "Deploy to staging."
    assert load_phrases()["commit_changes"] == "Commit these changes."
    d = cleanup._load_dictionary()
    assert d[:2] == ["Acme", "ledger"] and "GitHub" in d and len(d) == len(set(d))
    assert "deploy_staging: Deploy to staging." in cleanup.build_static_system(load_phrases(), d)
    # edits are picked up (cache keyed by mtime) - this is what a server sync will rely on
    f.write_text("org_name: Acme2\npersona: Someone at Acme2\n")
    import os
    os.utime(f, ns=(1, 10**18))
    assert load_org().org_name == "Acme2" and load_org().persona == "Someone at Acme2."


def test_missing_or_broken_profile_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ORG", "no-such-org")
    o = load_org()
    assert o.persona == DEFAULT_PERSONA and o.errors
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n")
    monkeypatch.setattr(config, "ORG", str(bad))
    o = load_org()
    assert o.persona == DEFAULT_PERSONA and o.errors and o.source == str(bad)
    assert cleanup.build_static_system({}, cleanup._load_dictionary())   # still builds


def test_judge_speaker_uses_org(monkeypatch):
    hyps = [Hypothesis("run the tests", -1.0)]
    assert "Tanda" not in judge._state(hyps, CTX, None)["speaker"]
    monkeypatch.setattr(config, "ORG", "tanda")
    s = judge._state(hyps, CTX, None)["speaker"]
    assert "at Tanda" in s and s.endswith("May say anything.")


def test_env_switches(monkeypatch):
    for k in ("LIPPY_ORG", "LIPPY_DEMO", "LIPPY_AIRPODS", "LIPPY_STAGE", "LIPPY_JEV"):
        monkeypatch.delenv(k, raising=False)
    config.apply_env()
    assert (config.ORG, config.DEMO_MODE, config.AIRPODS_ENABLED, config.STAGE_ENABLED,
            config.JEV_ENABLED) == ("", False, False, False, False)
    monkeypatch.setenv("LIPPY_ORG", "tanda")
    monkeypatch.setenv("LIPPY_DEMO", "1")
    monkeypatch.setenv("LIPPY_AIRPODS", "true")
    monkeypatch.setenv("LIPPY_STAGE", "0")
    monkeypatch.setenv("LIPPY_JEV", "yes")
    config.apply_env()
    assert (config.ORG, config.DEMO_MODE, config.AIRPODS_ENABLED, config.STAGE_ENABLED,
            config.JEV_ENABLED) == ("tanda", True, True, False, True)


def _args(**kw):
    base = dict(org=None, demo=False, airpods=False, no_airpods=False, stage=False, no_stage=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_app_flags():
    from lippy.app import apply_args
    apply_args(_args())
    assert not (config.DEMO_MODE or config.AIRPODS_ENABLED or config.STAGE_ENABLED)
    apply_args(_args(demo=True, org="tanda"))
    assert config.DEMO_MODE and config.STAGE_ENABLED and config.ORG == "tanda"
    apply_args(_args(airpods=True, no_stage=True))
    assert config.AIRPODS_ENABLED and not config.STAGE_ENABLED
    apply_args(_args(no_airpods=True))
    assert not config.AIRPODS_ENABLED


def test_jev_off_means_not_loaded(monkeypatch):
    from lippy import app, fusion
    monkeypatch.setattr(judge, "available", lambda: True)
    assert fusion._load_judge(None) is None and app._jev_available() is False
    monkeypatch.setattr(config, "JEV_ENABLED", True)
    assert fusion._load_judge(None) is judge and app._jev_available() is True
