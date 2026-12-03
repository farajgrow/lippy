# Help improve Lippy: consent to record test clips

> **DRAFT. Have a lawyer review this before broad use.** It was written from the checklist in
> the maintainer's privacy research and has not been legally reviewed.
> Items in [square brackets] must be filled in or confirmed before anyone outside the core team is asked
> to take part.

**Consent version:** `2026-11-draft-1` (stored with every clip; must match `CONSENT_VERSION` in
`lippy/contrib.py`. Change both together when the wording changes in a way that matters, and the app
will ask people again before they record more.)

The app shows a short version of this text on the first screen of **Help improve Lippy…**
(`lippy/contrib.py: CONSENT_TEXT`). While this text is a draft the recorder is hidden; it appears only
with `"contrib_enabled": true` in `settings.json` or `LIPPY_CONTRIB=1`. This page is the full version.

---

## In one paragraph

You can record about 60 short clips (about 10 minutes) of yourself saying and silently mouthing
sentences shown on screen. Lippy keeps only small black-and-white pictures of your mouth, on your Mac.
Nothing is sent anywhere unless you export a zip and send it yourself. We use the clips you send to
measure how well Lippy reads different people, and, only if you tick the boxes, to train Lippy's models,
including for a possible future paid version. Taking part is voluntary, has nothing to do with your job,
and you can delete your clips or ask us to delete them at any time.

## 1. Who is collecting this

- **Collector:** [legal entity / the Lippy maintainer's name and contact], the person running the Lippy
  pilot. Not your employer.
- **Shared with:** nobody else. Your clips are **not** given to your employer (including Tanda), not sold,
  and not published. If we ever want to share them with anyone else (for example a research partner),
  we will ask you separately first.
- **Processors:** [none: clips are stored on the maintainer's encrypted Mac / encrypted cloud storage
  provider and region, to confirm].

## 2. Exactly what is recorded

While you record a sentence (only while you hold Space or after you press Record):

| Recorded | Not recorded |
|---|---|
| A 96 × 96 pixel greyscale picture of your mouth area, one per video frame (25 per second), cut out of the camera image on your Mac | Full-face or full-frame video, ever |
| Which frames had a face in them | Sound. The recorder never uses the microphone, even in the "out loud" mode |
| The sentence shown, its id, and the mode: out loud, silent exaggerated, or silent natural | Your name, email, username, or anything about your computer |
| Simple quality numbers (share of frames with a face, how much the lips moved) | Face landmarks or face measurements (used live to find your mouth, then discarded) |
| The date and time of the clip | Anything outside the recorder window |
| A random speaker ID, like `spk-3f9a1c2e`, made up on your Mac. It is not based on anything about you | |
| This consent record: the version, the time, and which boxes you ticked | |

The mouth pictures are a small crop, but a mouth is still part of your face, so we treat the clips as
**sensitive personal information**.

## 3. What it's used for: you choose

| Use | How you choose |
|---|---|
| **(a) Measuring accuracy (the test set).** Scoring how well Lippy reads lips, per person and per mode, so we can tell whether changes make it better or worse. | Required to take part (second box). |
| **(b) Training or improving Lippy's lip-reading models.** For example, training a new model, or tuning an existing one. | Optional (third box). Off unless you tick it. |
| **(c) In a future paid (commercial) version of Lippy.** Models trained with your clips may be part of a product that is sold. | Optional (fourth box), and only together with (b). Off unless you tick it. |
| **(d) Marketing**: quotes, pictures or clips in demos, slides or websites. | **Never.** Not offered. |
| **Personal calibration** (tuning Lippy to your own lips on your own Mac). | Not part of this; that stays on your Mac and never needs these clips to leave it. |

**Important about (b) and (c):** once a model has been trained on your clips, the model cannot "unlearn"
them. If you withdraw, we delete your clips and won't train on them again, but models that were already
trained stay as they are.

We will **never** use your clips to identify or recognise who someone is.

## 4. Where it's stored, who can see it, how long

- **On your Mac:** in Lippy's data folder (`~/Library/Application Support/Lippy/contrib/<your speaker ID>/`).
  Only your macOS user account can read it. It stays there until you delete it.
- **Nothing is sent automatically.** To share, you click **Export** (or run `tools/export_clips.py`),
  which makes a zip on your Desktop, and you choose whether to send it to the maintainer (Slack DM or
  email). The zip contains only the mouth pictures, the labels and your consent record.
- **After you send it:** kept by the maintainer in [storage location, country (e.g. an encrypted disk in
  Australia)], encrypted at rest. Access: [the maintainer only]. The message you sent it in is deleted once
  the zip is imported, and we don't keep a list linking speaker IDs to names.
- **Retention:** clips are deleted [when the Lippy project ends, or 3 years after you sent them,
  whichever is first]. [Destruction date to be stated, as required for BIPA-style rules.]

## 5. Changing your mind (withdrawal)

- **On your Mac:** open **Help improve Lippy…** and click **Delete my clips…**. Every clip, label and
  your consent record are deleted at once.
- **Clips you already sent:** message the maintainer with your speaker ID (shown in the recorder and in
  the zip's file name). They are deleted within **30 days**
  (`tools/import_clips.py --remove <speaker ID>`), and you'll get a confirmation.
- You don't have to give a reason.

## 6. Voluntary, and nothing to do with your job

- Taking part is entirely voluntary. It is **not** part of your job and **not** a condition of
  employment. Your employer doesn't run this and won't be told who took part, who said no, or who stopped.
- Saying no, stopping halfway or withdrawing later has no effect on your work or on your use of Lippy.
- There is no payment.

## 7. Who can take part

- Adults only: **18 or older**.
- Please **don't take part if you live in Illinois, USA** (its biometric privacy law needs a process we
  don't have).
- [If anyone in the EU or UK takes part: GDPR Art. 9(2)(a) explicit consent and a DPIA. Confirm with the
  lawyer first.]

## 8. Questions and complaints

- Questions, or to withdraw: [maintainer contact].
- If you're in Australia and unhappy with how we handled your information, you can complain to the
  Office of the Australian Information Commissioner (OAIC), oaic.gov.au.

## 9. How consent is recorded

Ticking the boxes and pressing **I agree, continue** creates `consent.json` next to your clips:

```json
{
  "consent_version": "2026-11-draft-1",
  "speaker_id": "spk-3f9a1c2e",
  "created": "2026-11-27T04:12:17Z",
  "choices": {"adult": true, "test_set": true, "training": false, "commercial": false},
  "text_sha256": "<hash of the exact consent text shown>",
  "signature": "ticked 'I agree' in the Lippy recorder"
}
```

Every clip's label also carries `consent_version`. The consent record travels in the exported zip, so
the maintainer always knows which uses each speaker agreed to (`tools/import_clips.py` copies the
choices into the dataset manifest as `consent_training` / `consent_commercial`). Training code
must filter on those columns.

---

### Notes for the lawyer review (not shown to participants)

1. Is a ticked checkbox with a timestamp enough of an "electronic signature" here? Checklist item 10 asks
   for a signed, dated record. We deliberately store no name with the clips; the person sending the zip
   is identified only by the message they send it in.
2. Is a 96×96 mouth crop "biometric information" under the Privacy Act 1988 s 6 when it is used for
   speech recognition rather than identification? We treat it as sensitive regardless.
3. The pilot is framed as unpaid research evaluation. Confirm that asking for optional consent (c) now,
   for a possible future commercial model, is specific enough to be valid.
4. Small-business and employee-records exemptions (Australian Privacy Act).
5. Identity and age checks: currently self-declared (checkbox). Is that enough?
