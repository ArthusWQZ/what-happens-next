#!/usr/bin/env python3
"""
Ensemble multiple checkpoints via log-space simplex weighting.

Caches per-model logits to <checkpoint>.{val,test}_logits.npz so re-runs are fast.
Run from src/:

    # Val accuracy only
    python ensemble.py \\
        --checkpoints ../checkpoints/video_mae_b.pt ../checkpoints/video_mae_b_v2.pt ../checkpoints/video_mae_b_v3.pt

    # Val + generate test submission
    python ensemble.py \\
        --checkpoints ../checkpoints/video_mae_b.pt ../checkpoints/video_mae_b_v2.pt ../checkpoints/video_mae_b_v3.pt \\
        --submission-output ../submissions/ensemble_submission.csv

Weights are optimised once on the val set and then applied to the test set.
Use --no-cache to discard cached logits and re-run inference (e.g. after a checkpoint
is updated mid-training).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.optimize import minimize
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Make imports work when called from the repo root or from src/
# ---------------------------------------------------------------------------
_SRC = Path(__file__).parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from dataset.video_dataset import VideoFrameDataset, collect_video_samples  # noqa: E402
from train import build_model  # noqa: E402
from utils import SSV2_FLIP_PAIRS, build_transforms, build_tta_transforms, tta_predict  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
BATCH_SIZE = 16   # conservative – GPU may be shared
NUM_WORKERS = 4


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_ckpt_meta(ckpt_path: Path) -> Tuple[dict, object, int, bool]:
    """Return (state_dict, cfg, num_frames, pretrained) from a checkpoint file."""
    raw = torch.load(ckpt_path, map_location="cpu")
    if "config" not in raw or raw["config"] is None:
        raise ValueError(f"{ckpt_path}: checkpoint has no embedded 'config' entry.")
    cfg = OmegaConf.create(raw["config"])
    # The full fine-tuned state_dict is loaded below via load_state_dict, so the
    # pretrain_checkpoint (backbone init path) is never needed here — and the file
    # may no longer exist.  Always null it out to avoid a spurious FileNotFoundError.
    from omegaconf import open_dict
    with open_dict(cfg):
        if cfg.model.get("pretrain_checkpoint") is not None:
            cfg.model.pretrain_checkpoint = None
    state_dict = raw["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state_dict):
        state_dict = {k[len("_orig_mod."):]: v for k, v in state_dict.items()}
    num_frames = int(raw.get("num_frames", cfg.dataset.num_frames))
    pretrained = bool(raw.get("pretrained", cfg.model.pretrained))
    return state_dict, cfg, num_frames, pretrained


def _build_model_on_device(state_dict: dict, cfg, device: torch.device) -> torch.nn.Module:
    model = build_model(cfg)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def _run_inference(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    label: str,
    has_labels: bool = True,
    use_tta: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Return (logits/probs [N, C], labels [N] or None) as float32 numpy arrays.

    When use_tta=True, applies 5-crop × H-flip TTA (10 views) and returns
    averaged softmax probabilities instead of raw logits.  The ensemble
    optimisation works on either (argmax is invariant to monotone transforms).
    """
    all_logits: List[torch.Tensor] = []
    all_labels: List[torch.Tensor] = []
    n_batches = len(loader)
    log_every = max(1, n_batches // 5)
    for i, batch in enumerate(loader, 1):
        clips, lbl = batch
        clips = clips.to(device)
        with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
            if use_tta:
                # tta_predict returns averaged softmax probs (B, C)
                out = tta_predict(model, clips, flip_pairs=SSV2_FLIP_PAIRS).cpu().float()
            else:
                out = model(clips).cpu().float()
        all_logits.append(out)
        if has_labels:
            all_labels.append(lbl)
        if i % log_every == 0 or i == n_batches:
            print(f"  [{label}] {i}/{n_batches} batches", flush=True)
    logits_np = torch.cat(all_logits).numpy()
    labels_np = torch.cat(all_labels).numpy() if has_labels else None
    return logits_np, labels_np


def _get_val_logits(
    ckpt_path: Path,
    device: torch.device,
    no_cache: bool = False,
    tta_override: Optional[bool] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (logits/probs [N, C], labels [N]), using on-disk cache when available.

    TTA is enabled if:
    - tta_override=True (forced on), OR
    - tta_override is None AND the checkpoint's config has use_tta=True

    TTA results are cached separately (.val_tta_logits.npz) to avoid
    mixing with non-TTA caches.
    """
    state_dict, cfg, num_frames, pretrained = _load_ckpt_meta(ckpt_path)
    use_tta = tta_override if tta_override is not None else bool(cfg.training.get("use_tta", False))

    cache_suffix = ".val_tta_logits.npz" if use_tta else ".val_logits.npz"
    cache = ckpt_path.with_suffix("").with_suffix(cache_suffix)
    if cache.exists() and not no_cache:
        print(f"  [cache{'|tta' if use_tta else ''}] {cache.name}")
        data = np.load(cache)
        return data["logits"], data["labels"]

    print(f"  [inference{'|tta' if use_tta else ''}] {ckpt_path.name} → val set")
    model = _build_model_on_device(state_dict, cfg, device)

    val_dir = Path(cfg.dataset.val_dir)
    if use_tta:
        transform = build_tta_transforms(use_imagenet_norm=pretrained)
    else:
        transform = build_transforms(is_training=False, use_imagenet_norm=pretrained)
    samples = collect_video_samples(val_dir)
    dataset = VideoFrameDataset(val_dir, num_frames=num_frames, transform=transform, sample_list=samples)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    logits, labels = _run_inference(model, loader, device, label=ckpt_path.stem, use_tta=use_tta)

    np.savez(cache, logits=logits, labels=labels)
    print(f"  [saved] {cache.name}")

    # Free GPU before next model
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return logits, labels


def _get_test_logits(
    ckpt_path: Path,
    device: torch.device,
    no_cache: bool = False,
    tta_override: Optional[bool] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Return (logits/probs [N, C], video_names)."""
    state_dict, cfg, num_frames, pretrained = _load_ckpt_meta(ckpt_path)
    use_tta = tta_override if tta_override is not None else bool(cfg.training.get("use_tta", False))

    cache_suffix = ".test_tta_logits.npz" if use_tta else ".test_logits.npz"
    cache = ckpt_path.with_suffix("").with_suffix(cache_suffix)
    if cache.exists() and not no_cache:
        print(f"  [cache{'|tta' if use_tta else ''}] {cache.name}")
        data = np.load(cache, allow_pickle=True)
        return data["logits"], data["video_names"].tolist()

    print(f"  [inference{'|tta' if use_tta else ''}] {ckpt_path.name} → test set")
    model = _build_model_on_device(state_dict, cfg, device)

    test_dir = Path(cfg.dataset.test_dir)
    if use_tta:
        transform = build_tta_transforms(use_imagenet_norm=pretrained)
    else:
        transform = build_transforms(is_training=False, use_imagenet_norm=pretrained)

    # Discover all video_* folders under test_dir
    index: dict = {}
    for dirpath, dirs, _ in os.walk(test_dir, topdown=True):
        base = Path(dirpath)
        for name in list(dirs):
            if not name.startswith("video_"):
                continue
            index[name] = base / name
            dirs.remove(name)
    video_names = sorted(index.keys())
    video_dirs = [index[n] for n in video_names]
    sample_list = [(p, 0) for p in video_dirs]

    dataset = VideoFrameDataset(test_dir, num_frames=num_frames, transform=transform,
                                sample_list=sample_list)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

    logits, _ = _run_inference(model, loader, device, label=ckpt_path.stem,
                               has_labels=False, use_tta=use_tta)

    np.savez(cache, logits=logits, labels=np.array([], dtype=object), video_names=np.array(video_names))
    print(f"  [saved] {cache.name}")

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return logits, video_names


# ---------------------------------------------------------------------------
# Ensemble optimisation
# ---------------------------------------------------------------------------

def _uniform_acc(logits_list: List[np.ndarray], labels: np.ndarray) -> float:
    combined = np.mean(np.stack(logits_list, axis=0), axis=0)
    return float(np.mean(combined.argmax(axis=1) == labels))


def _optimise_weights(
    logits_list: List[np.ndarray],
    labels: np.ndarray,
    n_restarts: int = 20,
) -> Tuple[np.ndarray, float]:
    """Find simplex weights w = softmax(θ) maximising val top-1 accuracy."""
    n = len(logits_list)
    stack = np.stack(logits_list, axis=0)  # [N_models, N_val, C]

    def neg_acc(theta: np.ndarray) -> float:
        w = np.exp(theta - theta.max())
        w /= w.sum()
        combined = np.einsum("i,ijk->jk", w, stack)
        return -float(np.mean(combined.argmax(axis=1) == labels))

    best_val = np.inf
    best_theta = np.zeros(n)
    rng = np.random.default_rng(42)
    for _ in range(n_restarts):
        theta0 = rng.standard_normal(n)
        res = minimize(neg_acc, theta0, method="L-BFGS-B",
                       options={"maxiter": 500, "ftol": 1e-9})
        if res.fun < best_val:
            best_val = res.fun
            best_theta = res.x

    w = np.exp(best_theta - best_theta.max())
    w /= w.sum()
    return w, -best_val


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Ensemble checkpoint logits")
    parser.add_argument(
        "--checkpoints", nargs="+", type=Path, required=True,
        help="Paths to .pt checkpoint files (best models, not resume checkpoints)",
    )
    parser.add_argument(
        "--submission-output", type=Path, default=None,
        help="If set, also run inference on test set and write a submission CSV",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Ignore cached logits and re-run inference",
    )
    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument(
        "--tta", action="store_true",
        help="Force TTA on for all checkpoints (5-crop × H-flip, 10 views)",
    )
    tta_group.add_argument(
        "--no-tta", action="store_true",
        help="Force TTA off for all checkpoints",
    )
    args = parser.parse_args()

    # tta_override: True = force on, False = force off, None = per-checkpoint cfg
    tta_override: Optional[bool] = None
    if args.tta:
        tta_override = True
    elif args.no_tta:
        tta_override = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Val logits ───────────────────────────────────────────────────────────
    print("=== Val logits ===")
    val_logits: List[np.ndarray] = []
    labels: Optional[np.ndarray] = None
    for ckpt in args.checkpoints:
        logits, lbl = _get_val_logits(ckpt, device, no_cache=args.no_cache,
                                      tta_override=tta_override)
        val_logits.append(logits)
        if labels is None:
            labels = lbl

    assert labels is not None

    # ── Per-model accuracies ─────────────────────────────────────────────────
    print("\n=== Per-model val accuracy ===")
    for ckpt, logits in zip(args.checkpoints, val_logits):
        acc = float(np.mean(logits.argmax(axis=1) == labels))
        print(f"  {ckpt.name:40s}  {acc:.4f}")

    # ── Uniform average ──────────────────────────────────────────────────────
    unif_acc = _uniform_acc(val_logits, labels)
    print(f"\n  Uniform average:                          {unif_acc:.4f}")

    # ── Optimised weights ────────────────────────────────────────────────────
    print("\n=== Optimising ensemble weights ===")
    weights, opt_acc = _optimise_weights(val_logits, labels)
    print(f"  Optimised val acc: {opt_acc:.4f}")
    for ckpt, w in zip(args.checkpoints, weights):
        print(f"  {ckpt.name:40s}  w={w:.4f}")

    # ── Test submission (optional) ───────────────────────────────────────────
    if args.submission_output:
        print("\n=== Test logits ===")
        test_logits: List[np.ndarray] = []
        video_names: Optional[List[str]] = None
        for ckpt in args.checkpoints:
            logits, names = _get_test_logits(ckpt, device, no_cache=args.no_cache,
                                              tta_override=tta_override)
            test_logits.append(logits)
            if video_names is None:
                video_names = names

        assert video_names is not None
        stack = np.stack(test_logits, axis=0)
        combined = np.einsum("i,ijk->jk", weights, stack)
        preds = combined.argmax(axis=1).tolist()

        out = args.submission_output
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["video_name", "predicted_class"])
            for name, pred in zip(video_names, preds):
                writer.writerow([name, int(pred)])
        print(f"\nWrote {len(preds)} rows → {out}")


if __name__ == "__main__":
    main()
