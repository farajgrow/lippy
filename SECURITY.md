# Security policy

## Reporting a vulnerability

**Please don't open a public issue for security problems.** Use GitHub's private reporting instead: on the repository page, go to **Security → Report a vulnerability**. Only the maintainers can see the report.

Include what you found, how to reproduce it, and what an attacker could do with it. We'll acknowledge the report within a week, keep you updated, and credit you in the release notes unless you'd rather stay anonymous.

## Supported versions

Only the latest release on GitHub Releases gets security fixes. Lippy checks for updates itself; please stay on the newest version.

## What's in scope

Lippy is a macOS menu-bar app that reads your camera, types into other apps, and talks to the Anthropic API. Things we especially want to hear about:

- **Video or images leaving the Mac.** Camera frames and mouth crops must never be sent anywhere. Only text goes to Anthropic.
- **API key exposure.** Your Claude API key is stored in `~/Library/Application Support/Lippy/env` (mode 0600). It must never be logged, sent anywhere other than Anthropic, or included in diagnostics.
- **Diagnostics leaking personal data.** Help → Copy Diagnostics must not include keys, transcripts you didn't choose to share, or video.
- **Paste and Accessibility abuse.** Lippy presses ⌘V for you and never presses Enter. Any way to make it type or run something you didn't approve is in scope.
- **Screen context.** When the screen-context option is on, Lippy reads nearby text from the focused app and must skip secure (password) fields.
- **The local stage-view server** (`127.0.0.1:8765`, off by default) and the AirPods UDP listener (`127.0.0.1:7777`, off by default) must only listen on localhost.
- **Update integrity.** Updates must only install builds signed by the project.

## Out of scope

- The terms of the lip-reading model weights (see `MODEL_LICENSE.md`). That's a licensing question, not a vulnerability.
- Problems that need an attacker who already controls your Mac user account.
- Lip-reading mistakes. Please use the "Bad transcription" issue template.
