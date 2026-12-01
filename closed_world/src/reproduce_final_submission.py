#!/usr/bin/env python3
"""
Rebuild the final Closed World submission from cached model outputs.

Recipe (this reproduces the submitted CSVs prediction for prediction):

1. Base ensemble: the 15 fine-tuned models below, each converted to class
   probabilities, averaged with equal weights.
     - ViT-B models use their 10-view TTA probabilities (*.{split}_tta_logits.npz);
     - ViT-S models use single-view logits (*.{split}_logits.npz), softmaxed.
2. Sidecars: six ViT-B models re-trained on train + val, TTA probabilities,
   averaged with equal weights.
3. Blend: p = (1 - alpha) * base + alpha * sidecars, prediction = argmax p.

The official private-leaderboard score (53.06 %) used alpha = 0.50.

The caches are produced by ensemble.py (one .npz per checkpoint and split,
written next to the checkpoint), e.g.

    python ensemble.py --tta --checkpoints ../checkpoints/video_mae_b_v8.pt ...
    python ensemble.py --checkpoints ../checkpoints/video_mae.pt ...

Run from src/:

    python reproduce_final_submission.py                   # alpha = 0.50
    python reproduce_final_submission.py --alphas 0 0.3 0.5
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

VIT_S = ["video_mae", "video_mae_v2", "video_mae_v3", "video_mae_v5", "video_mae_v6"]
VIT_B = [
    "video_mae_b", "video_mae_b_v2", "video_mae_b_v3",                # generation 1 (v1 backbone)
    "video_mae_b_v7", "video_mae_b_v7c", "video_mae_b_v7d",           # generation 2
    "video_mae_b_v8", "video_mae_b_v8b", "video_mae_b_v8c", "video_mae_b_v8d",
]
SIDECARS = [
    "video_mae_b_v7_sidecar", "video_mae_b_v7b_sidecar", "video_mae_b_v7c_sidecar",
    "video_mae_b_v7d_sidecar", "video_mae_b_v8_sidecar", "video_mae_b_v8c_sidecar",
]


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def load(cache_dir: Path, stem: str, split: str, tta: bool) -> np.lib.npyio.NpzFile:
    path = cache_dir / f"{stem}.{split}_{'tta_' if tta else ''}logits.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing cache {path} — run ensemble.py on {stem}.pt first")
    return np.load(path, allow_pickle=True)


def probs(cache_dir: Path, stem: str, split: str, tta: bool) -> np.ndarray:
    # TTA caches already hold averaged softmax probabilities; plain caches hold logits.
    x = load(cache_dir, stem, split, tta)["logits"].astype(np.float64)
    return x if tta else softmax(x)


def base_and_sidecars(cache_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    members = [probs(cache_dir, s, split, tta=False) for s in VIT_S]
    members += [probs(cache_dir, s, split, tta=True) for s in VIT_B]
    sidecar = [probs(cache_dir, s, split, tta=True) for s in SIDECARS]
    return np.mean(members, axis=0), np.mean(sidecar, axis=0)


def write_csv(path: Path, names: list[str], preds: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        w.writerows((n, int(p)) for n, p in zip(names, preds))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=Path("../checkpoints"))
    parser.add_argument("--output-dir", type=Path, default=Path("../submissions"))
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.5])
    args = parser.parse_args()

    # Validation: the base ensemble is a fair estimate. Sidecars were trained on val,
    # so any blend with alpha > 0 is meaningless on this split.
    val_base, _ = base_and_sidecars(args.cache_dir, "val")
    labels = load(args.cache_dir, VIT_B[-1], "val", tta=True)["labels"].astype(int)
    top1 = np.mean(val_base.argmax(1) == labels)
    top5 = np.mean((np.argsort(-val_base, axis=1)[:, :5] == labels[:, None]).any(axis=1))
    print(f"15-model base ensemble on val: top-1 {top1:.4f}  top-5 {top5:.4f}")

    test_base, test_sidecar = base_and_sidecars(args.cache_dir, "test")
    names = [str(n) for n in load(args.cache_dir, VIT_B[-1], "test", tta=True)["video_names"]]
    for alpha in args.alphas:
        preds = ((1 - alpha) * test_base + alpha * test_sidecar).argmax(1)
        out = args.output_dir / f"all15_sidecar_alpha{round(alpha * 100):02d}.csv"
        write_csv(out, names, preds)
        print(f"alpha={alpha:.2f} -> {out}")


if __name__ == "__main__":
    main()
