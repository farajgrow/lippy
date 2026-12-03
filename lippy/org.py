"""Organisation profile: who the speaker is, plus the org's own vocabulary and phrases.

A profile is a small YAML file:

    org_name: Acme                       # "" for no company
    persona: >                           # one or two sentences, goes into the Claude prompt
      A software engineer at Acme (payments software: ledgers, invoices, refunds),
      often prompting an AI coding tool such as Claude Code.
    dictionary: [Acme, ledger, invoice]  # extra domain terms, on top of data/dictionary.txt
    phrases:                             # extra known phrases (id: text), on top of data/phrases.yaml
      deploy_staging: "Deploy to staging."

Which profile is used (config.ORG, set from LIPPY_ORG):
    ""              -> config.ORG_FILE (shipped default: a generic engineer, no company)
    "tanda"         -> config.ORGS_DIR / "tanda.yaml"
    "/x/acme.yaml"  -> that file

All loading goes through load_org(), so a later server sync only has to write the YAML file
(or replace this function). Never raises: a missing or broken file gives the generic default.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lippy import config

DEFAULT_PERSONA = ("A software engineer, often prompting an AI coding tool such as Claude Code "
                   "or an IDE chat.")


@dataclass(frozen=True)
class Org:
    org_name: str = ""
    persona: str = DEFAULT_PERSONA
    dictionary: tuple[str, ...] = ()
    phrases: tuple[tuple[str, str], ...] = ()     # (id, text) pairs, file order
    source: str = ""                              # file it came from ("" = built-in default)
    errors: tuple[str, ...] = field(default=(), compare=False)

    @property
    def phrase_dict(self) -> dict[str, str]:
        return dict(self.phrases)


def org_path(name: str | None = None) -> Path:
    name = (config.ORG if name is None else name).strip()
    if not name:
        return Path(config.ORG_FILE)
    if name.endswith((".yaml", ".yml")) or "/" in name:
        return Path(name).expanduser()
    return Path(config.ORGS_DIR) / f"{name}.yaml"


def load_org(name: str | None = None) -> Org:
    """The active organisation profile (config.ORG unless `name` is given)."""
    p = org_path(name)
    try:
        mtime = p.stat().st_mtime_ns
    except OSError:
        mtime = None
    key = (str(p), mtime)
    hit = _cache.get(key)
    if hit is None:
        hit = _cache[key] = _parse(p) if mtime is not None else Org(
            errors=(f"org profile not found: {p}",))
    return hit


_cache: dict[tuple, Org] = {}


def _clean(s) -> str:
    return " ".join(str(s or "").split())


def _parse(p: Path) -> Org:
    import yaml
    try:
        data = yaml.safe_load(p.read_text()) or {}
        if not isinstance(data, dict):
            raise ValueError("top level must be a mapping")
    except Exception as e:  # noqa: BLE001
        return Org(source=str(p), errors=(f"{p}: {type(e).__name__}: {e}",))
    persona = _clean(data.get("persona")) or DEFAULT_PERSONA
    if persona[-1] not in ".!?":
        persona += "."
    terms = data.get("dictionary") or []
    if isinstance(terms, str):
        terms = terms.split(",")
    dictionary = tuple(dict.fromkeys(t for t in (_clean(x) for x in terms) if t))
    raw = data.get("phrases") or {}
    phrases = tuple((str(k), _clean(v)) for k, v in raw.items() if _clean(v)) if isinstance(raw, dict) else ()
    return Org(org_name=_clean(data.get("org_name")), persona=persona, dictionary=dictionary,
               phrases=phrases, source=str(p))
