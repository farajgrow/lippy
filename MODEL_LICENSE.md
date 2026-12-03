# The lip-reading model is not ours

Lippy's **code** is open source under Apache-2.0 (`LICENSE`). The **lip-reading model weights** it uses are a different thing, with different and much stricter terms. This page explains them in plain language. It is not legal advice.

## What the model is

- **File:** `vsr_trlrs2lrs3vox2avsp_base.pth` (about 1 GB), the visual speech recognition model published by the [Auto-AVSR](https://github.com/mpc001/auto_avsr) authors at Imperial College London.
- **Not in this repository, and not inside `Lippy.app`.** On first launch Lippy downloads it, checks its size and SHA-256, and stores it in `~/Library/Application Support/Lippy/models/`. Developers can fetch it with `python -m lippy.model_download`.
- **Where it comes from:** first from an unmodified mirror at [farajgrow/lippy-models](https://github.com/farajgrow/lippy-models), so a rush of new users doesn't hit Google Drive's daily download limit. If that fails, Lippy uses the authors' own published link. The mirror carries the same terms as below; it isn't relicensed. Rights holders who want it removed can open an issue there, and Lippy falls back to the authors' link.
- **Trained by its authors** on four public research datasets:
  - **LRS2** (BBC television; Oxford VGG), released for "non-commercial, academic research" under a BBC data-sharing agreement;
  - **LRS3** (TED and TEDx talks; Oxford VGG), whose source videos are under TED's CC BY-NC-ND terms;
  - **VoxCeleb2** (YouTube interviews; Oxford VGG), where only URL lists are licensed, not the videos;
  - **AVSpeech** (YouTube; Google), likewise URL lists only.

## What that means for you

- **Use it only for non-commercial research and personal evaluation.** The Auto-AVSR authors grant no licence for the weights and say the models "may have their own licenses or terms and conditions derived from the dataset used for training". Those dataset terms are non-commercial.
- **Don't sell Lippy with this model, or build a paid product or service on it.** Fine-tuning the model, or training another model from its outputs, does not remove these terms.
- **Don't relicense the weights.** Mirrors that label these weights MIT or Apache are wrong: a re-uploader can't relicense someone else's model. Lippy's mirror exists only to make downloads reliable, and it keeps these terms.
- Two small files that ship with Lippy come from the same repository and the same data: the SentencePiece tokenizer (`unigram5000`) and the face-alignment reference `20words_mean_face.npy`. Treat them the same way. We plan to replace both.
- Using Lippy inside a company, even for free, may not count as "non-commercial research". If that matters to you, ask your own lawyer.

## The way out

The code (Lippy, Auto-AVSR and ESPnet) is Apache-2.0 and carries no such restriction. A model trained from scratch on data you have rights to would be free of these terms. That's on the roadmap, and contributions of consented, licensed training data or a clean model are very welcome.

