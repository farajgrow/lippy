#!/usr/bin/env bash
# Export this repo's committed tree (HEAD) as a fresh public repo with ONE squashed commit, so
# private history (author emails, old URLs) never leaves. Never pushes.
#
#   LIPPY_PUBLIC_AUTHOR="Lippy maintainers <maintainers@example.com>" \
#   LIPPY_PUBLIC_REPO=OWNER/lippy \
#     tools/export_public.sh [DEST]                                        # DEST default: ../lippy-public
#
#   LIPPY_PUBLIC_AUTHOR  required, "Name <email>": author and committer of the single commit.
#                        There is no default, on purpose. A GitHub noreply address works well:
#                        "Name <12345+login@users.noreply.github.com>".
#   LIPPY_PUBLIC_REPO    optional, "owner/name": replaces the OWNER/lippy placeholder in docs and
#                        templates, and goes into the printed `gh repo create` command.
#   LIPPY_PUBLIC_MESSAGE optional commit message (default "Lippy 1.0").
#   LIPPY_PYTHON         optional Python for the scan (default: .venv/bin/python, else python3).
#   --exclude-research   accepted for compatibility; does nothing (research is always left out).
#
# Always left out: third_party/, models/, recordings/, .claude/, research (reports/,
# research_notes/), backend/ (an abandoned seat-billing proxy: Lippy has no server), and internal
# planning notes (docs/POLISH_PLAN.md, docs/ROADMAP.md, docs/LICENSING.md). Runs
# tools/scan_public.py (tree and history) on the result and refuses to finish if it finds anything.
set -euo pipefail

die() { echo "export_public: $*" >&2; exit 1; }

REPO="$(git rev-parse --show-toplevel 2>/dev/null)" || die "run this inside the Lippy git repo"
DEST=""
for arg in "$@"; do
    case "$arg" in
        --exclude-research) ;;   # the default now; kept so old command lines still work
        -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
        -*) die "unknown option $arg" ;;
        *) [[ -z "$DEST" ]] || die "only one DEST, please"; DEST="$arg" ;;
    esac
done
DEST="${DEST:-$REPO/../lippy-public}"

AUTHOR="${LIPPY_PUBLIC_AUTHOR:-}"
[[ -n "$AUTHOR" ]] || die 'set LIPPY_PUBLIC_AUTHOR="Name <email>" (no default, so a personal address is never used by accident)'
[[ "$AUTHOR" =~ ^([^<>]+[^<>[:space:]])[[:space:]]*\<([^<>[:space:]]+@[^<>[:space:]]+)\>$ ]] \
    || die "LIPPY_PUBLIC_AUTHOR must look like \"Name <email>\", got: $AUTHOR"
AUTHOR_NAME="${BASH_REMATCH[1]}"
AUTHOR_EMAIL="${BASH_REMATCH[2]}"
case "$(echo "$AUTHOR_EMAIL" | tr '[:upper:]' '[:lower:]')" in
    *@gmail.com|*@googlemail.com|*@outlook.com|*@hotmail.com|*@icloud.com|*@me.com|*@yahoo.com)
        echo "export_public: warning: $AUTHOR_EMAIL is a personal mailbox and will be public in the commit." >&2 ;;
esac
PUBLIC_REPO="${LIPPY_PUBLIC_REPO:-}"
if [[ -n "$PUBLIC_REPO" && ! "$PUBLIC_REPO" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    die "LIPPY_PUBLIC_REPO must look like owner/name, got: $PUBLIC_REPO"
fi
MESSAGE="${LIPPY_PUBLIC_MESSAGE:-Lippy 1.0}"

PY="${LIPPY_PYTHON:-}"
if [[ -z "$PY" ]]; then
    if [[ -x "$REPO/.venv/bin/python" ]]; then PY="$REPO/.venv/bin/python"; else PY="$(command -v python3)"; fi
fi
[[ -x "$PY" ]] || die "no Python found for the scan (set LIPPY_PYTHON)"

if [[ -e "$DEST" ]] && [[ -n "$(ls -A "$DEST" 2>/dev/null)" ]]; then
    die "$DEST already exists and isn't empty; pick another DEST or delete it first"
fi
if [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
    echo "export_public: note: uncommitted changes are NOT exported (it exports HEAD only)." >&2
fi

HEAD_SHA="$(git -C "$REPO" rev-parse --short HEAD)"
echo "==> exporting $HEAD_SHA from $REPO"
mkdir -p "$DEST"
DEST="$(cd "$DEST" && pwd)"
case "$DEST/" in "$REPO/"*) die "DEST must be outside the repo ($DEST)";; esac
echo "    into $DEST"
git -C "$REPO" archive --format=tar HEAD | tar -x -C "$DEST"

# ---- never public
ALWAYS_OUT=(third_party models recordings .claude reports research_notes backend
            docs/POLISH_PLAN.md docs/ROADMAP.md docs/LICENSING.md docs/PLAN.md docs/COMPETITORS.md)
for p in "${ALWAYS_OUT[@]}"; do
    if [[ -e "$DEST/$p" ]]; then rm -rf "${DEST:?}/$p"; echo "    left out $p"; fi
done
# Weights, videos and keys by extension, wherever they are (none should be tracked; belt and braces).
find "$DEST" -type f \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' -o -name '*.mp4' -o -name '*.mov' \
    -o -name '*.webm' -o -name '*.key' -o -name '*.pem' -o -name '*.p12' -o -name '.env' -o -name '.env.*' \) \
    -print -delete | sed 's/^/    removed /'

# ---- placeholders
if [[ -n "$PUBLIC_REPO" ]]; then
    grep -rlI --exclude-dir=.git --exclude=export_public.sh 'OWNER/lippy' "$DEST" | while IFS= read -r f; do
        LC_ALL=C sed -i '' "s#OWNER/lippy#$PUBLIC_REPO#g" "$f"
    done
    echo "    OWNER/lippy -> $PUBLIC_REPO"
fi
LEFT="$(grep -rlI --exclude-dir=.git --exclude=export_public.sh -e 'OWNER/lippy' -e '\[INSERT CONTACT METHOD\]' "$DEST" || true)"
if [[ -n "$LEFT" ]]; then
    echo "export_public: warning: placeholders still to fill in (OWNER/lippy, [INSERT CONTACT METHOD]):" >&2
    echo "$LEFT" | sed "s#^$DEST/#    #" >&2
fi

# ---- scan the tree before anything is committed
SCAN=("$PY" "$DEST/tools/scan_public.py" --root "$DEST" --derive-from "$REPO")
echo "==> scanning the exported tree"
if ! "${SCAN[@]}"; then
    die "the scan found something (above). Fix it in the private repo, commit, and export again. $DEST was left for inspection, without a .git."
fi

# ---- one squashed commit
echo "==> creating the single commit"
G=(git -C "$DEST" -c core.hooksPath=/dev/null -c commit.gpgsign=false -c init.defaultBranch=main
   -c user.name="$AUTHOR_NAME" -c user.email="$AUTHOR_EMAIL")
"${G[@]}" init -q
"${G[@]}" add -A
GIT_AUTHOR_NAME="$AUTHOR_NAME" GIT_AUTHOR_EMAIL="$AUTHOR_EMAIL" \
GIT_COMMITTER_NAME="$AUTHOR_NAME" GIT_COMMITTER_EMAIL="$AUTHOR_EMAIL" \
    "${G[@]}" commit -q -m "$MESSAGE"

echo "==> scanning the new repo's history"
if ! "${SCAN[@]}" --history --allow-author "$AUTHOR_NAME <$AUTHOR_EMAIL>" --no-gitleaks; then
    rm -rf "${DEST:?}/.git"
    die "history scan failed (above); removed $DEST/.git"
fi

echo
echo "Done: $DEST ($(git -C "$DEST" rev-list --count HEAD) commit, $(git -C "$DEST" ls-files | wc -l | tr -d ' ') files, by $AUTHOR_NAME <$AUTHOR_EMAIL>)."
echo "Nothing was pushed. Review it, then publish it yourself:"
echo
echo "    cd \"$DEST\""
echo "    gh repo create ${PUBLIC_REPO:-OWNER/lippy} --public --source . --remote origin \\"
echo "        --description \"Silently mouth text at your Mac's webcam; Lippy types it.\" --push"
