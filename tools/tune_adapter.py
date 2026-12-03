"""Train the personal lip-reading adapter (lippy/adapter.py) and gate it on held-out clips.

    .venv/bin/python tools/tune_adapter.py                       # user data: contrib/ + recordings/, 10% held out
    .venv/bin/python tools/tune_adapter.py --src recordings      # the dev clips
    .venv/bin/python tools/tune_adapter.py --src recordings --split condition:silent_natural --no-save
    .venv/bin/python tools/tune_adapter.py --src recordings --split sentences --no-save
    .venv/bin/python tools/tune_adapter.py --epochs 12 --kl 0.05 --last-n 4

--split random (default): ADAPTER_HOLDOUT_FRAC of the clips held out (seeded). This is what the app does.
--split condition:<name>: train on every other condition, test on <name> (e.g. silent_natural).
--split sentences: hold out every third sentence (all its conditions), so test sentences are unseen.

Saving (default) writes <USER_DATA_DIR>/adapter/ and switches settings "adapter_enabled" on only
if held-out WER improved; --no-save just reports.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lippy import adapter, config  # noqa: E402


def split(samples, how: str, seed: int):
    if how == "random":
        return adapter.split_holdout(samples, seed=seed)
    if how.startswith("condition:"):
        cond = how.split(":", 1)[1]
        return [s for s in samples if s.condition != cond], [s for s in samples if s.condition == cond]
    if how == "sentences":
        keys = sorted({s.meta.get("phrase_id") or s.text.lower() for s in samples})
        held = set(keys[seed % 3::3])
        return ([s for s in samples if (s.meta.get("phrase_id") or s.text.lower()) not in held],
                [s for s in samples if (s.meta.get("phrase_id") or s.text.lower()) in held])
    raise SystemExit(f"unknown --split {how!r}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="*", help="dirs with *.npz (+.json) or *.mp4 (+.json); default: user data")
    ap.add_argument("--clips", default="*.mp4", help="glob for mp4 sources (default all)")
    ap.add_argument("--split", default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=adapter.ADAPTER_EPOCHS)
    ap.add_argument("--lr", type=float, default=adapter.ADAPTER_LR)
    ap.add_argument("--kl", type=float, default=adapter.ADAPTER_KL_WEIGHT)
    ap.add_argument("--rank", type=int, default=adapter.ADAPTER_RANK)
    ap.add_argument("--last-n", type=int, default=adapter.ADAPTER_LAST_N)
    ap.add_argument("--device", default=config.VSR_DEVICE, choices=["mps", "cpu"])
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--json", help="write the result here")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    if args.src:
        samples = []
        for src in args.src:
            p = Path(src)
            if any(p.rglob("*.npz")):
                samples += adapter.load_npz_dir(p)
            if any(p.glob(args.clips)):
                samples += adapter.load_video_dir(p, cache_dir=ROOT / ".eval_cache" / "crops", pattern=args.clips)
    else:
        samples = adapter.load_samples()
    train, hold = split(samples, args.split, args.seed)
    print(f"{len(samples)} clips loaded in {time.perf_counter() - t0:.1f}s: train {len(train)}, "
          f"held out {len(hold)} ({args.split})", flush=True)

    from lippy.vsr import LipReader
    reader = LipReader(device=args.device, beam_size=adapter.ADAPTER_EVAL_BEAM)
    task = adapter.AutoAvsrTask(reader, last_n=args.last_n, rank=args.rank,
                                alpha=2.0 * args.rank)
    print(f"LoRA: {task.n_params():,} trainable params on the last {args.last_n} encoder blocks", flush=True)
    last = [0.0]

    def prog(f, msg):
        if f - last[0] >= 0.05 or f >= 1.0:
            last[0] = f
            print(f"  {f:4.0%} {msg}", flush=True)

    res = adapter.fit(task, train, hold, epochs=args.epochs, lr=args.lr, kl_weight=args.kl, on_progress=prog,
                      seed=args.seed)
    print("\nheld-out clips (truth | base | adapted):")
    for cid, truth, base, ad in res.holdout:
        print(f"  {cid:34s} {truth!r}\n  {'':34s} base    {adapter.corpus_wer([(truth, base)]):.2f} {base!r}\n"
              f"  {'':34s} adapted {adapter.corpus_wer([(truth, ad)]):.2f} {ad!r}")
    print(f"\n{res.message}\nheld-out WER base {res.base_wer:.3f} -> adapted {res.adapted_wer:.3f}; "
          f"{res.steps} steps, training {res.train_s:.0f}s, total {res.total_s:.0f}s on {args.device}")
    if not args.no_save:
        meta = adapter.save(task, res, reader.ckpt.name)
        from lippy import settings
        settings.set("adapter_enabled", bool(res.improved))
        print(f"saved to {adapter.adapter_dir()} (adapter_enabled={res.improved})")
    if args.json:
        out = {k: v for k, v in res.__dict__.items() if k != "meta"}
        out.update(args=vars(args), n_params=task.n_params())
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
