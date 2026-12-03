#!/usr/bin/env python3
"""Scan a tree (and optionally its git history) for things that must not go into a public repo.

    python tools/scan_public.py                      # this repo's tracked + untracked (not ignored) files
    python tools/scan_public.py --root ../lippy-public --history
    python tools/scan_public.py --names "alice,bob" --derive-from .   # extra names; names from git identities

Looks for: API keys and secrets (Anthropic, AWS, Stripe, GitHub, Google, Slack, JWTs, private keys),
email addresses that aren't obvious placeholders, personal names, local absolute paths (/Users/...,
/home/...), RunPod / ngrok URLs, and phone numbers. Exits 1 and prints a report when anything is found.

Personal names are deliberately NOT hard-coded here (this file ships in the public repo). They come from
  --names a,b,c            and/or  LIPPY_SCAN_NAMES="a,b,c"
  tools/scan_names.txt     (one per line; gitignored, so it stays local)
  --derive-from REPO       the author/committer names and email local parts in REPO's git log, plus
                           REPO's `git config user.name`, your login name and your home folder's name
                           (on by default for the scanned root when it is a git repo)

A line containing `scan-public: allow` is skipped (use sparingly, for deliberate examples).
Uses only the standard library. If `gitleaks` is on PATH it is run as well (--no-gitleaks to skip).
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ALLOW_PRAGMA = "scan-public: allow"
MAX_BYTES = 2_000_000
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "third_party", "models",
             "recordings", "dist", "build", ".eval_cache", ".claude"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".icns", ".ico", ".pdf", ".zip", ".dmg", ".npy", ".pth",
              ".pt", ".onnx", ".mp4", ".mov", ".webm", ".wav", ".pyc", ".so", ".dylib", ".model"}

SECRETS: list[tuple[str, re.Pattern]] = [
    ("Anthropic API key", re.compile(r"sk-ant-(?:api|admin)\d{2}-[A-Za-z0-9_-]{20,}|sk-ant-[A-Za-z0-9_-]{32,}")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("AWS secret key", re.compile(r"(?i)aws_secret_access_key\s*[=:]\s*['\"]?[A-Za-z0-9/+=]{40}")),
    ("Stripe key", re.compile(r"\b(?:sk|rk|pk)_(?:live|test)_[0-9A-Za-z]{16,}")),
    ("Stripe webhook secret", re.compile(r"\bwhsec_[0-9A-Za-z]{20,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[0-9A-Za-z-]{10,}")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("private key", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
    ("OpenAI-style key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{40,}")),
]
URLS: list[tuple[str, re.Pattern]] = [
    ("RunPod URL", re.compile(r"(?i)[a-z0-9.-]*\.runpod\.(?:net|io)\b|runpod\.io/[^\s)]+")),
    ("ngrok URL", re.compile(r"(?i)[a-z0-9-]+\.ngrok(?:-free)?\.(?:io|app|dev)\b")),
    ("Supabase project URL", re.compile(r"(?i)\b(?!proj\b)[a-z0-9]{15,}\.supabase\.co\b")),
]
LOCAL_PATH = re.compile(r"(?<![\w.])(?:/Users/(?!Shared\b|you\b|<|\.\.\.)[A-Za-z0-9._-]+|/home/(?!user\b|<)[a-z][a-z0-9._-]+)")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<![\w.+-])(?:\+\d{1,3}[ -]?\(?\d{1,4}\)?(?:[ -]?\d{2,4}){2,3}|\b0[45]\d{2} ?\d{3} ?\d{3})\b")

# Placeholder emails used in docs and tests.
EMAIL_OK_DOMAINS = {"example.com", "example.org", "example.net", "email.com", "company.com", "x.com",
                    "users.noreply.github.com", "noreply.github.com", "anthropic.com", "tanda.co"}
EMAIL_OK_LOCAL = {"you", "user", "name", "admin", "noreply", "no-reply", "new.person", "ada", "test",
                  "someone", "first.last", "support", "security", "conduct"}
# Emails on public domains are always flagged (personal mailboxes), even with a placeholder-ish local part.
EMAIL_PERSONAL_DOMAINS = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "icloud.com",
                          "me.com", "yahoo.com", "proton.me", "protonmail.com", "live.com"}


@dataclass
class Finding:
    where: str          # path:line, or commit:path
    kind: str
    match: str
    line: str


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                              check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def _is_git(repo: Path) -> bool:
    """True only if `repo` is the top of its own work tree (not a folder inside another repo)."""
    top = _git(repo, "rev-parse", "--show-toplevel").strip()
    return bool(top) and Path(top).resolve() == repo.resolve()


def derive_names(repo: Path) -> set[str]:
    """Identity tokens from a repo's history and the local machine (never written anywhere)."""
    names: set[str] = set()

    def add(s: str) -> None:
        for tok in re.split(r"[^A-Za-z]+", s):
            if len(tok) >= 4:
                names.add(tok.lower())

    for line in _git(repo, "log", "--all", "--format=%an%n%ae%n%cn%n%ce").splitlines():
        line = line.strip()
        if "@" in line:
            local, _, domain = line.partition("@")
            if "noreply" in domain or local in EMAIL_OK_LOCAL:
                continue
            add(re.sub(r"\d+", " ", local))
        else:
            add(line)
    add(_git(repo, "config", "user.name"))
    try:
        add(getpass.getuser())
    except Exception:
        pass
    add(Path.home().name)
    # Generic words that can appear in identities but are not personal.
    return names - {"user", "users", "admin", "root", "claude", "github", "noreply", "lippy", "tanda"}


def load_names(args: argparse.Namespace, root: Path) -> set[str]:
    names: set[str] = set()
    for src in (args.names or "", os.environ.get("LIPPY_SCAN_NAMES", "")):
        names |= {n.strip().lower() for n in src.split(",") if n.strip()}
    for f in (root / "tools" / "scan_names.txt", Path(__file__).with_name("scan_names.txt")):
        if f.is_file():
            names |= {ln.strip().lower() for ln in f.read_text().splitlines()
                      if ln.strip() and not ln.startswith("#")}
    derive = [Path(p) for p in args.derive_from] if args.derive_from else ([root] if _is_git(root) else [])
    for repo in derive:
        names |= derive_names(repo)
    return names


def scan_text(text: str, where: str, names: set[str], findings: list[Finding], start_line: int = 1) -> None:
    name_re = re.compile("|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)),
                         re.IGNORECASE) if names else None
    for i, line in enumerate(text.splitlines(), start_line):
        if ALLOW_PRAGMA in line:
            continue
        loc = f"{where}:{i}"
        short = line.strip()[:200]
        for kind, rx in SECRETS + URLS:
            for m in rx.finditer(line):
                findings.append(Finding(loc, kind, m.group(0), short))
        for m in LOCAL_PATH.finditer(line):
            findings.append(Finding(loc, "local path", m.group(0), short))
        for m in EMAIL.finditer(line):
            local, _, domain = m.group(0).lower().partition("@")
            if domain in EMAIL_PERSONAL_DOMAINS or not (domain in EMAIL_OK_DOMAINS or local in EMAIL_OK_LOCAL):
                findings.append(Finding(loc, "email address", m.group(0), short))
        for m in PHONE.finditer(line):
            digits = re.sub(r"\D", "", m.group(0))
            if 9 <= len(digits) <= 13:
                findings.append(Finding(loc, "phone number", m.group(0), short))
        if name_re:
            # The public repo's owner handle (from LIPPY_PUBLIC_REPO) is meant to be public: don't flag it.
            owner = os.environ.get("LIPPY_PUBLIC_REPO", "").strip().partition("/")[0]
            name_line = re.sub(re.escape(owner), " ", line, flags=re.IGNORECASE) if owner else line
            for m in name_re.finditer(name_line):
                findings.append(Finding(loc, "personal name", m.group(0), short))


def tree_files(root: Path) -> list[Path]:
    if _is_git(root):
        out = _git(root, "ls-files", "-co", "--exclude-standard", "-z")
        files = [root / p for p in out.split("\0") if p]
    else:
        files = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            files += [Path(dirpath) / f for f in filenames]
    return [f for f in files if f.is_file() and not f.is_symlink() and f.suffix.lower() not in BINARY_EXT]


def scan_tree(root: Path, names: set[str], findings: list[Finding]) -> int:
    n = 0
    for f in tree_files(root):
        try:
            data = f.read_bytes()
        except OSError:
            continue
        if len(data) > MAX_BYTES or b"\0" in data[:8192]:
            continue
        n += 1
        scan_text(data.decode("utf-8", "replace"), str(f.relative_to(root)), names, findings)
    return n


def scan_history(root: Path, names: set[str], allow_authors: set[str], findings: list[Finding]) -> None:
    """Added lines in every commit's diff, plus author/committer identities."""
    for line in sorted(set(_git(root, "log", "--all", "--format=%an <%ae>%n%cn <%ce>").splitlines())):
        ident = line.strip()
        if not ident or ident in allow_authors:
            continue
        email = ident[ident.rfind("<") + 1:-1].lower()
        if "noreply" not in email:
            findings.append(Finding("git identity", "commit author/committer", ident, ident))
    log = _git(root, "log", "-p", "--all", "--no-color", "--unified=0", "--format=commit %h")
    commit, path, lineno = "?", "?", 0
    for raw in log.splitlines():
        if raw.startswith("commit "):
            commit = raw.split()[1]
        elif raw.startswith("+++ "):
            path = raw[6:] if raw.startswith("+++ b/") else raw[4:]
        elif raw.startswith("@@"):
            m = re.search(r"\+(\d+)", raw)
            lineno = int(m.group(1)) if m else 0
        elif raw.startswith("+") and not raw.startswith("+++"):
            scan_text(raw[1:], f"{commit}:{path}", names, findings, start_line=lineno)
            lineno += 1
    # Commit messages too.
    for raw in _git(root, "log", "--all", "--format=%h %B").splitlines():
        if raw.strip():
            scan_text(raw, "commit message", names, findings)


def run_gitleaks(root: Path, history: bool) -> int | None:
    exe = shutil.which("gitleaks")
    if not exe:
        return None
    cmd = [exe, "detect", "--source", str(root), "--redact", "--no-banner"]
    if not history or not _is_git(root):
        cmd.append("--no-git")
    print(f"\n$ {' '.join(cmd)}")
    return subprocess.run(cmd).returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="tree to scan")
    ap.add_argument("--history", action="store_true", help="also scan `git log -p --all` and identities")
    ap.add_argument("--names", help="comma-separated extra personal names to flag")
    ap.add_argument("--derive-from", action="append", metavar="REPO",
                    help="take names from this repo's git identities (repeatable; default: --root)")
    ap.add_argument("--allow-author", action="append", default=[], metavar='"Name <email>"',
                    help="a git identity that is OK in --history (e.g. the public author)")
    ap.add_argument("--no-gitleaks", action="store_true", help="don't run gitleaks even if installed")
    ap.add_argument("--max", type=int, default=200, help="findings to print (default 200)")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    names = load_names(args, root)
    allow_authors = set(args.allow_author)
    # The allowed public author's own name is fine wherever it appears in history headers, not content.
    findings: list[Finding] = []
    nfiles = scan_tree(root, names, findings)
    if args.history and _is_git(root):
        scan_history(root, names, allow_authors, findings)

    print(f"scan_public: {root} — {nfiles} files"
          f"{' + git history' if args.history else ''}, {len(names)} personal-name tokens")
    if findings:
        by_kind: dict[str, int] = {}
        for f in findings:
            by_kind[f.kind] = by_kind.get(f.kind, 0) + 1
        print("FINDINGS: " + ", ".join(f"{k} ×{v}" for k, v in sorted(by_kind.items())))
        for f in findings[: args.max]:
            print(f"  {f.where}  [{f.kind}] {f.match!r}\n      {f.line}")
        if len(findings) > args.max:
            print(f"  … and {len(findings) - args.max} more (--max)")
    else:
        print("OK: nothing found")

    gl = None if args.no_gitleaks else run_gitleaks(root, args.history)
    if gl is None and not args.no_gitleaks:
        print("(gitleaks not installed; skipped. `brew install gitleaks` for a second opinion.)")
    return 1 if findings or (gl not in (None, 0)) else 0


if __name__ == "__main__":
    sys.exit(main())
