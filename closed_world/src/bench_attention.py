#!/usr/bin/env python3
"""
Throughput and memory of plain vs divided space-time (DST) attention, ViT-B.

Secondary measurement of the 2x2 experiment. For each attention type and token count
(4 frames -> 392 tokens, 16 frames -> 1,568 tokens), times a full training step
(forward + backward + AdamW, bf16 autocast) and an inference forward on random data,
and records the peak GPU memory. Mean-pool head in both cases, so only attention differs.

Run on an idle GPU, from src/:
    python bench_attention.py --out ../logs/exp2x2/bench_attention.csv
"""

from __future__ import annotations

import argparse
import csv
import time

import torch

from models.video_mae import VideoMAEClassifier


def measure(divided: bool, frames: int, batch: int, steps: int, train: bool) -> tuple[float, float]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = VideoMAEClassifier(
        num_classes=33, num_frames=frames, d_model=768, nhead=12, num_encoder_layers=12,
        use_divided_st=divided,
    ).cuda()
    model.train(train)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    x = torch.randn(batch, frames, 3, 224, 224, device="cuda")
    y = torch.randint(0, 33, (batch,), device="cuda")

    def step() -> None:
        if train:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                model(x)

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    clips_per_s = batch * steps / (time.perf_counter() - t0)
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    del model, opt
    return clips_per_s, peak_gb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="../logs/exp2x2/bench_attention.csv")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    rows = []
    for frames, batch in [(4, 32), (16, 8)]:
        for divided in (False, True):
            for train in (True, False):
                try:
                    cps, mem = measure(divided, frames, batch, args.steps, train)
                except torch.cuda.OutOfMemoryError:
                    cps, mem = float("nan"), float("nan")
                row = {
                    "gpu": torch.cuda.get_device_name(), "attention": "DST" if divided else "plain",
                    "frames": frames, "tokens": frames // 2 * 196, "batch": batch,
                    "mode": "train" if train else "inference",
                    "clips_per_s": round(cps, 2), "peak_mem_gb": round(mem, 2),
                }
                rows.append(row)
                print(row, flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
