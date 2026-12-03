# Lippy

**Silently mouth a sentence at your Mac's webcam, and Lippy types it wherever your cursor is.** No microphone, no sound: it's dictation for open-plan offices, libraries, calls and sleeping households.

**[Download for Mac](https://github.com/farajgrow/lippy/releases/latest/download/Lippy.dmg)** · **[Watch the demo](https://lippy.dev)**

> ⭐ **If you like Lippy, a star on this repo really helps more people find it.** Thank you!

<!-- DEMO GIF (to do): record a 10–15 s screen capture (no other people's faces): mouth "Run the tests", the pill shows the eye, the text appears in Terminal. Save it as docs/demo.gif and move this line out of the comment:
![Lippy demo: mouth a sentence, the text appears in your app](docs/demo.gif)
-->

## Install

1. **Download** `Lippy.dmg` from the [latest release](https://github.com/farajgrow/lippy/releases/latest).
2. **Open it** and drag **Lippy** onto **Applications**, then open Lippy from Applications.
3. **Follow the setup window.** It explains what Lippy does and the model's licence, then walks you through the Camera, Accessibility and Input Monitoring permissions (with a **Restart Lippy** button where macOS needs one), your Claude API key (with a **Test** button), a camera check and a short practice. The lip-reading model (about 1 GB) downloads once in the background while you do this.

You can reopen the setup any time from the menu bar: **Set up Lippy…**

You need:
- an **Apple Silicon Mac** (M1 or later) with **macOS 14.6 (Sonoma)** or later, about 3 GB free disk space and a webcam (the built-in one is fine; an iPhone through Continuity Camera works too);
- your own **Claude API key** from [console.anthropic.com](https://console.anthropic.com/). Each person uses their own key; Lippy has no server and no account. A dictation costs about 1–2¢ with the default model. You pay Anthropic directly; Lippy itself is free.

Lippy updates itself (it checks once a day): menu bar → **Check for Updates…** to check now.

## How to use it

1. Put your cursor where the text should go: Claude Code, a terminal, Slack, an email.
2. **Hold Right Option** and silently mouth your sentence. Exaggerate a little, as if someone is lip-reading you through a window.
3. **Let go.** About 2 seconds later the pill at the bottom of the screen shows what it read.
4. **Nod**, or tap Right Option, to paste it. **Shake your head** (or click **✕**) to discard it, or **click the text** to fix it and press Enter. Lippy learns from your fixes.

Other ways to start:
- **Click the tiny pill** at the bottom of the screen for hands-free dictation; click it again (or tap the hotkey) to finish.
- **Change the hotkey** in **Settings… → General**: click **Change…** and press any key (say F5 or a key on an external keyboard), a combo such as ⌃⌥Space, a single modifier (left and right are told apart) or a middle / side mouse button. **Add Shortcut…** sets up to four at once (say Right Option on an external keyboard and Right Command on the MacBook's); each can be switched off or removed. Choose **hold** (hold while you mouth) or **toggle** (tap to start, tap again to finish). Keys and combos you record stop typing in other apps while they're the hotkey, and side mouse buttons stop going back / forward. Lippy warns you about risky picks (a letter, Space, ⌘Q…), and about Option if your keyboard layout types characters such as @ or { } with it.
- **"Hey Lippy" (beta):** silently mouth "Hey Lippy" to start. It needs a 5-minute calibration to your face first: **Settings… → Advanced → 'Hey Lippy' (beta) → Calibrate…**, then tick the checkbox. Off by default.

Lippy picks a writing style from the app you're in: close to your words for terminals and AI tools, short and casual for chat, complete sentences for email, formal for documents (change it per app in **Settings… → Writing**). Sure matches (common phrases like "Run the tests.") paste straight away; untick **Paste right away when Lippy is sure** in **Settings… → General** to always see the preview first. When it's really unsure, it asks **"Did you mean…?"** with two options. It never presses Enter for you.

**Tips:** light from the front, face the camera, keep your face reasonably large in the frame, and exaggerate. The setup's camera check (also in **Settings… → Camera**) tells you if you're too far away, too dark or off-centre.

### The Lippy window

Choose **Open Lippy** (first item in the menu bar, or click Lippy in the Dock) for the main window:
- **Home:** what Lippy is doing right now, your stats (words read off your lips, time saved, day streak, how often it reads your lips right first time, the last 7 days) and today's dictations with **Copy**, **Paste again** and **Delete**.
- **History:** every dictation, searchable and filterable by app and result.
- **Dictionary:** your own words, and the corrections Lippy learned (forget any of them).
- **Snippets** and **Style** (the writing style per app).
- A **setup checklist** in the sidebar until everything's done, plus **Settings** and **Help**.

### Snippets

Save text you type often (your standup, an email sign-off, a bug-report template) as a snippet with a short trigger phrase. Mouth the trigger, e.g. "my standup", and Lippy pastes the whole saved text instead. Manage snippets in the Lippy window under **Snippets**. A trigger can be 1–8 words and a snippet up to 5000 characters. Lippy pastes straight away only when it reads the trigger clearly; otherwise it shows the full text with "Snippet: my standup" so you can check before it pastes. Triggers of two or three distinct words work best. Snippets stay on your Mac. Only the short trigger is sent to Claude to help recognise it, never the saved text.

### The menu bar

- **Open Lippy** (the main window);
- the **status line** (what Lippy is doing, or the last problem) and **Last:** (the most recent paste; click to copy);
- **Start dictation** / **Stop dictation**, **Recent transcriptions** and **Lippy On** (pause);
- **Settings…**: tabs **General** (hotkey, mode, auto-paste, preview time, open at login), **Camera** (camera, resolution, live preview), **Writing** (cleanup level, Claude model and fast mode with the cost, screen context, style per app), **Vocabulary** (team profile, your dictionary and phrases, corrections Lippy learned), **Account** (your Claude key: save, test, remove) and **Advanced** ("Hey Lippy" beta, the personal tune-up, the stage view, verbose logging, the data folder);
- **Set up Lippy…** and **Check for Updates…**;
- **Help**: **Copy Diagnostics**, **Report a Problem…**, **Open Log**, and the Camera / Accessibility / Input Monitoring permissions with a ✓ or ⚠ (click one to open its System Settings page);
- **Quit Lippy**.

### The pill and your history

- The **preview** disappears after 10 s if you do nothing (change it in Settings → General) and is saved to your history as "timed out". **"Did you mean…?"** stays up for 20 s: click an option to check or fix it, or nod / tap the hotkey to paste the first one.
- **Right-click the tiny pill** for your last 20 transcriptions, with what happened to each; click one to copy it. The same list is under **Recent transcriptions** in the menu.
- The tiny pill shows Lippy's state: normal when ready, dimmed when paused, a progress bar while the model downloads (hover for the percentage), red when something needs your attention. While you're mouthing, it shows a small eye, which turns amber if it can't see your face.
- When something goes wrong, the pill says what happened in plain words with one button to fix it (for example "Add your Claude key" with an **Add key** button).

### Learning from your corrections

When you edit a result, or pick the second option in "Did you mean…?", Lippy remembers the word fix (for example "arm" → "GitHub") and gives it to Claude as a hint next time. It's a hint, not a blind replace. See and forget what it learned in **Settings… → Vocabulary**. Before someone else tries Lippy on your Mac, use **Forget All** there so your corrections don't steer their results.

### Tune Lippy to my lips (beta)

**Settings… → Advanced → Tune Lippy to my lips (beta)** trains a small personal layer on the lip-reading model from sentences you record (**Record Sentences…**, then **Tune Now**). It runs on your Mac in a few minutes, and switches itself on only if it reads your held-out sentences better than the standard model; otherwise it tells you it made no difference and stays off. You can turn it off or delete it there.

## Privacy

- **Video never leaves your Mac.** The camera, face tracking and lip reading all run locally. Lippy doesn't save video; the only things it stores from the camera are small mouth crops: the ones you record for the personal tune-up (**Settings… → Advanced → Tune Lippy to my lips → Record Sentences…**) and, unless you turn it off, those of dictations you paste (see Learning from use below).
- **Text goes to Anthropic.** To turn the lip model's guesses into a clean sentence, Lippy sends a few lines of text to Claude using your API key: the guesses, the name of the app you're typing into, your team profile and corrections you've made before. Anthropic's [commercial terms and privacy policy](https://www.anthropic.com/legal) apply. With the offline model (**Offline Model…** in the menu bar) nothing goes to Anthropic: the text stays on your Mac too.
- **Screen context is on by default and easy to turn off** (**Settings… → Writing → Screen context**). Lippy also sends a little nearby text: the window and browser tab title, the selected text, and up to a few hundred characters before your cursor, so Claude can spell names and identifiers. It never reads password fields, reads nothing while a password manager is in front, and blanks out anything that looks like a key or token.
- **Learning from use: on by default, this Mac only.** When you paste a dictation, Lippy keeps its mouth movements (the same small 96×96 grey mouth crops, never video or sound) with the text you pasted, so it keeps getting better at reading your lips. It skips anything you discard, snippet expansions, very short or long clips, and anything pasted into a password field. When enough is new, it re-tunes itself in the background (only when your Mac is plugged in and you're not dictating) and only switches to the new tune-up if it reads sentences it never trained on better. They live in `~/Library/Application Support/Lippy/learn`, are never uploaded or put in diagnostics, and deleting a dictation from History deletes its clip. Turn it off or **Delete All** in **Settings… → Advanced → Learning**.
- **Your data stays local.** History, corrections, settings, recordings and your key live in `~/Library/Application Support/Lippy` on your Mac. **Help → Copy Diagnostics** makes a zip for bug reports with logs (dictated text and keys removed), version, settings and permission status: no video, no keys, no history. You decide whether to share it.
- **Contributor recorder: off.** The code has a "Help improve Lippy" recorder for building a multi-speaker test set, but it's hidden because its consent text ([`docs/CONSENT.md`](docs/CONSENT.md)) is still a draft. It only appears if you set `"contrib_enabled": true` in `settings.json` or run with `LIPPY_CONTRIB=1`; even then it asks for consent first, keeps only 96×96 mouth crops (no full video, no audio, no name) and uploads nothing.
- **No analytics or telemetry, and no Lippy account.** The only other network requests are the one-time model downloads (the lip-reading model, and the offline model if you choose it, from Hugging Face) and the update check, which fetches the release feed.

## Accuracy

Honest numbers, from labelled clips by **one speaker** (the author), under good light, with no personal calibration or tune-up. Sentences are typical of prompting AI coding tools.

**Current setup** (36 clips, lip-model beam width 10, Claude Opus 5.5 in fast mode):
- the lip model alone gets about **48% of words wrong**;
- **Lippy with Claude gets 24 of 36 sentences exactly right and 18% of words wrong.**

**By how it was said** (an earlier run on 30 of those clips: 10 sentences, each said 3 ways):

| How it was said | Exactly right: lip model alone | **Exactly right: Lippy (with Claude)** | Words wrong (Lippy) |
|---|---|---|---|
| Out loud | 4 / 10 | **7 / 10** | 13% |
| Silent, exaggerated | 2 / 10 | **9 / 10** | 4.5% |
| Silent, natural | 1 / 10 | **7 / 10** | 16% |
| **All** | 7 / 30 | **23 / 30** | 11% |

That run used the Tanda team profile and a few extra known phrases, so it's a little kinder than the default setup. With so few clips, one sentence is 3–10 points, so read small differences as noise.

This is one person. Expect it to be worse at first for you, with a natural (not exaggerated) way of mouthing, in poor light, or for unusual words. It gets better as it learns your corrections. The most useful thing you can do for accuracy is to [report bad transcriptions](https://github.com/farajgrow/lippy/issues/new?template=bad_transcription.yml): what you mouthed, what Lippy typed, and your setup (light, camera, distance), so we can measure and fix them.

## Model licence notice

Lippy's code is open source (Apache-2.0). **The lip-reading model is not.** It's the [Auto-AVSR](https://github.com/mpc001/auto_avsr) model, trained by its authors on research datasets (LRS2, LRS3, VoxCeleb2, AVSpeech) whose terms are **non-commercial**. Lippy downloads it from its authors on first launch and shows this notice before it does. You may use it for personal and research use only; don't sell Lippy or build a paid service on it. A personal tune-up is built on the same weights, so the same terms apply, and it stays on your Mac. See [`MODEL_LICENSE.md`](MODEL_LICENSE.md).

## FAQ

**Does it work with my voice too?** Yes: mouthing out loud works, though it's tuned for silent mouthing. It never uses the microphone.

**Why does it need Accessibility and Input Monitoring?** Input Monitoring lets it see you hold the hotkey (a mouse-button hotkey doesn't need it). Accessibility lets it keep a recorded key or side mouse button from also reaching the app you're using, and press ⌘V to paste into the app you're using (it restores your clipboard afterwards) and read the nearby text for screen context. The first time it reads a browser tab title, macOS also asks for Automation permission for that browser.

**Why a Claude API key?** The lip model alone gets about 1 in 4 sentences exactly right. Claude repairs the rest using which sounds look alike on the lips and the context you're typing in. That takes Lippy to about 2 in 3, or better.

**Can I use it without a Claude key?** Yes. Menu bar → **Offline Model…** downloads a free model (2.3 GB, once) that runs on your Mac with Apple's MLX: no key, no cost, nothing sent anywhere. It's less accurate than Claude (it gets more long or unusual sentences slightly wrong), so if you add a key later Lippy uses Claude again, unless you pick the offline model there.

**Is it fast?** About 2 seconds from letting go to seeing text for a normal sentence: about 1 s of lip reading and about 1.2 s for Claude. Long or garbled sentences take longer.

**Can I use a cheaper model?** Yes: **Settings… → Writing → Claude model** offers Sonnet (about a quarter of a cent per dictation, a little less accurate), and Opus without fast mode (about half a cent, a little slower).

**Does it work on Intel Macs, Windows or Linux?** No. It needs Apple Silicon's GPU and macOS APIs.

**Can it read other people's lips?** It's built and calibrated for the person at the keyboard, facing their own camera. Please don't point it at people who haven't agreed.

**It typed the wrong thing.** Click the text to fix it before pasting; Lippy learns the correction. If a sentence keeps failing, [tell us](https://github.com/farajgrow/lippy/issues/new?template=bad_transcription.yml).

**Right Option does nothing / nothing is pasted.** Check the permissions in **Set up Lippy…** and use its **Restart Lippy** button: macOS applies Accessibility and Input Monitoring only after a restart. If paste fails, the text is still on your clipboard, so press ⌘V.

**Where are the logs?** `~/Library/Logs/Lippy/lippy.log` (**Help → Open Log**), or **Help → Copy Diagnostics** for a zip to attach to a bug report. **Help → Report a Problem…** opens a pre-filled GitHub issue.

**Can I use it at work?** The code, yes. The model's terms are non-commercial research only, and company use may not fit that. See [`MODEL_LICENSE.md`](MODEL_LICENSE.md) and ask your legal team if it matters.

## Contributing

Bug reports, bad transcriptions and pull requests are welcome. Start with [`CONTRIBUTING.md`](CONTRIBUTING.md); the developer guide (building from source, measuring accuracy, settings and a code map) is [`docs/DEVELOPING.md`](docs/DEVELOPING.md). Please follow the [Code of Conduct](CODE_OF_CONDUCT.md), and report security issues privately ([`SECURITY.md`](SECURITY.md)).

## Licence

Lippy is licensed under the [Apache License 2.0](LICENSE). Third-party credits are in [`NOTICE`](NOTICE) and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). The lip-reading model weights are third-party and **not** covered by this licence: see [`MODEL_LICENSE.md`](MODEL_LICENSE.md).
