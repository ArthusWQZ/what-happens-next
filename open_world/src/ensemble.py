#!/usr/bin/env python3
"""Weighted softmax ensemble of fine-tuned checkpoints (final Open World submission).

The final submission averaged three V-JEPA 2 ViT-L runs with hand-set weights:
balanced (focal loss + oversampling) 1.0, standard 0.9, replicate 0.7.

Run from src/:
    python ensemble.py                                   # the three final checkpoints
    python ensemble.py --ckpt a.pt:1.0 --ckpt b.pt:0.5   # any other combination
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))

from dataset.video_dataset import VideoFrameDataset
from train import build_model
from utils import build_transforms, set_seed

DEFAULT_CHECKPOINTS = [
    "../checkpoints/vjepa2_balanced/best_model.pt:1.0",
    "../checkpoints/vjepa2/best_model.pt:0.9",
    "../checkpoints/vjepa2_replicate/best_model.pt:0.7",
]

BATCH_SIZE  = 16
NUM_WORKERS = 4
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SEED        = 42


def _index_video_folders(root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    for dirpath, dirs, _ in os.walk(root, topdown=True):
        base = Path(dirpath)
        for name in list(dirs):
            if not name.startswith("video_"):
                continue
            index[name] = (base / name).resolve()
            dirs.remove(name)
    return index


def discover_test_videos(test_root: Path) -> Tuple[List[str], List[Path]]:
    index = _index_video_folders(test_root)
    names = sorted(index.keys())
    return names, [index[n] for n in names]


@torch.no_grad()
def run_inference_probs(model, loader, device) -> torch.Tensor:
    model.eval()
    all_probs = []
    n_batches = len(loader)
    log_interval = max(1, n_batches // 10)
    for i, (videos, _) in enumerate(loader, 1):
        logits = model(videos.to(device))
        probs = F.softmax(logits.float(), dim=1).cpu()
        all_probs.append(probs)
        if i % log_interval == 0 or i == n_batches:
            print(f"  batch {i}/{n_batches}", flush=True)
    return torch.cat(all_probs, dim=0)


def load_model_and_transform(ckpt_path: str, device):
    print(f"\nLoading: {ckpt_path}", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    cfg = OmegaConf.create(ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    image_size = int(cfg.dataset.get("image_size", 224))
    num_frames  = int(cfg.dataset.get("num_frames", 8))
    val_acc     = ckpt.get("val_accuracy", ckpt.get("best_val_accuracy", 0.0))
    print(f"  model={cfg.model.name}  image_size={image_size}  num_frames={num_frames}  val_acc={val_acc:.4f}", flush=True)
    transform = build_transforms(image_size=image_size, is_training=False, use_imagenet_norm=True)
    return model, transform, num_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", action="append", metavar="PATH:WEIGHT",
                        help="checkpoint and its ensemble weight (repeatable)")
    parser.add_argument("--test-dir", default=os.environ.get("SSV2_DATA_ROOT", "../../data") + "/test")
    parser.add_argument("--output", default="../submissions/submission_ensemble.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    CHECKPOINTS: List[Dict[str, Any]] = []
    for item in args.ckpt or DEFAULT_CHECKPOINTS:
        path, _, weight = item.rpartition(":")
        CHECKPOINTS.append({"path": path, "weight": float(weight)})
    TEST_DIR, OUTPUT_CSV = args.test_dir, args.output

    set_seed(SEED)
    device = torch.device(DEVICE)
    print(f"Device: {device}")

    test_root = Path(TEST_DIR).resolve()
    video_names, video_dirs = discover_test_videos(test_root)
    print(f"Found {len(video_names)} test clips.")

    total_weight = sum(c["weight"] for c in CHECKPOINTS)
    ensemble_probs = None

    for entry in CHECKPOINTS:
        model, transform, num_frames = load_model_and_transform(entry["path"], device)
        w = entry["weight"] / total_weight

        sample_list = [(p, 0) for p in video_dirs]
        dataset = VideoFrameDataset(
            root_dir=test_root,
            num_frames=num_frames,
            transform=transform,
            sample_list=sample_list,
        )
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"))

        print(f"  Inference ({len(dataset)} clips, weight={w:.3f}) ...", flush=True)
        probs = run_inference_probs(model, loader, device)

        ensemble_probs = w * probs if ensemble_probs is None else ensemble_probs + w * probs

        del model
        torch.cuda.empty_cache()

    predictions = ensemble_probs.argmax(dim=1).tolist()

    output_path = Path(OUTPUT_CSV)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for name, pred in zip(video_names, predictions):
            w.writerow([name, int(pred)])

    print(f"\nDone. Wrote {len(predictions)} rows to {output_path}", flush=True)


if __name__ == "__main__":
    main()
