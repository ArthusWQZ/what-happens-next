#!/usr/bin/env python3
"""
blend_submissions.py — blend a base ensemble with sidecar predictions.

Loads cached logit NPZ files (no GPU needed), optimises base weights on the
val set, then writes submission CSVs for a range of alpha values:

    final_logits = (1 - alpha) * base_logits + alpha * sidecar_logits
    prediction   = argmax(final_logits)

Run from src/:
    python blend_submissions.py --alphas 0.40 0.50 0.60 0.70

Logit cache conventions:
  Old models  : <stem>.val_logits.npz  /  <stem>.test_logits.npz
  New TTA     : <stem>.val_tta_logits.npz / <stem>.test_tta_logits.npz
Each NPZ has a 'logits' key with shape (N, 33).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC   = Path(__file__).parent
ROOT  = SRC.parent
CKPT  = ROOT / "checkpoints"
SUBS  = ROOT / "submissions"

# ---------------------------------------------------------------------------
# Model sets
# ---------------------------------------------------------------------------
# Exact 8-model set from ensemble_8model_updated_submission.csv (test score 0.4920).
# 3 ViT-B (b, b_v2, b_v3) + 5 ViT-S (video_mae, v2, v3, v5, v6).
# DO NOT change this set — it is the proven base for the blend that scored 0.5041.
OLD_BASE_STEMS = [
    "video_mae_b",
    "video_mae_b_v2",
    "video_mae_b_v3",
    "video_mae",
    "video_mae_v2",
    "video_mae_v3",
    "video_mae_v5",
    "video_mae_v6",
]

# New v7 fine-tune models (TTA)
NEW_BASE_STEMS = [
    "video_mae_b_v7",
    "video_mae_b_v7c",
    "video_mae_b_v7d",
]

# v8 fine-tune models (TTA, SWA)
V8_BASE_STEMS = [
    "video_mae_b_v8",
    "video_mae_b_v8b",
    "video_mae_b_v8c",
    "video_mae_b_v8d",
]

# v8 sidecar models (TTA, trained on train+val combined)
V8_SIDECAR_STEMS = [
    "video_mae_b_v8_sidecar",
    "video_mae_b_v8c_sidecar",
]

# Sidecar models
SIDECAR_V2_STEM   = "video_mae_b_sidecar_v2"               # old, no TTA
NEW_SIDECAR_STEMS = [                                        # new, TTA
    "video_mae_b_v7d_sidecar",
    "video_mae_b_v7_sidecar",
    "video_mae_b_v7b_sidecar",
    "video_mae_b_v7c_sidecar",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_logits(stem: str, split: str, prefer_tta: bool = True) -> np.ndarray | None:
    """Load logit cache for a model stem.

    prefer_tta=True  → try _tta_logits.npz first, then _logits.npz  (new TTA models)
    prefer_tta=False → try _logits.npz first, then _tta_logits.npz  (old non-TTA models)

    Old models (b, b_v2, b_v3, ViT-S) were cached with raw logits; new v7 models
    use averaged-softmax TTA probs.  Mixing the two scales breaks the ensemble, so
    old models must use prefer_tta=False to stay on the raw-logit scale.
    """
    if prefer_tta:
        suffixes = [f".{split}_tta_logits.npz", f".{split}_logits.npz"]
    else:
        suffixes = [f".{split}_logits.npz", f".{split}_tta_logits.npz"]
    for suffix in suffixes:
        p = CKPT / (stem + suffix)
        if p.exists():
            d = np.load(p, allow_pickle=True)
            arr = d["logits"]
            print(f"  Loaded {p.name}: {arr.shape}")
            return arr.astype(np.float32)
    print(f"  WARNING: no logit cache for {stem} ({split})")
    return None


def load_logit_set(stems: list[str], split: str,
                   prefer_tta: bool = True) -> tuple[list[np.ndarray], list[str]]:
    arrs, names = [], []
    for stem in stems:
        arr = _load_logits(stem, split, prefer_tta=prefer_tta)
        if arr is not None:
            arrs.append(arr)
            names.append(stem)
    return arrs, names


def optimise_weights(val_logit_list: list[np.ndarray],
                     val_labels: np.ndarray) -> np.ndarray:
    """Simplex-constrained optimisation of ensemble weights on val."""
    n = len(val_logit_list)

    def neg_acc(w):
        combo = sum(w[i] * val_logit_list[i] for i in range(n))
        preds = np.argmax(combo, axis=1)
        return -np.mean(preds == val_labels)

    w0 = np.ones(n) / n
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1}
    bounds = [(0, 1)] * n
    res = minimize(neg_acc, w0, method="SLSQP",
                   bounds=bounds, constraints=constraints,
                   options={"ftol": 1e-9, "maxiter": 1000})
    weights = np.clip(res.x, 0, 1)
    weights /= weights.sum()
    return weights


def weighted_average(logit_list: list[np.ndarray],
                     weights: np.ndarray) -> np.ndarray:
    return sum(weights[i] * logit_list[i] for i in range(len(logit_list)))


def load_val_labels(stem: str) -> np.ndarray | None:
    """Load val labels from first available cache."""
    for suffix in [".val_tta_logits.npz", ".val_logits.npz"]:
        p = CKPT / (stem + suffix)
        if p.exists():
            d = np.load(p, allow_pickle=True)
            if "labels" in d:
                lbl = d["labels"]
                if lbl.ndim == 1 and lbl.shape[0] > 0:
                    return lbl.astype(np.int64)
    return None


def load_test_video_names(stem: str) -> list[str] | None:
    for suffix in [".test_tta_logits.npz", ".test_logits.npz"]:
        p = CKPT / (stem + suffix)
        if p.exists():
            d = np.load(p, allow_pickle=True)
            if "video_names" in d:
                return list(d["video_names"])
    return None


def write_submission(video_names: list[str], preds: np.ndarray, path: Path):
    SUBS.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_name", "predicted_class"])
        for name, pred in zip(video_names, preds):
            w.writerow([name, int(pred)])
    print(f"  Wrote {len(preds)} rows → {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alphas", nargs="+", type=float,
                        default=[0.30, 0.40, 0.50, 0.60, 0.70],
                        help="Sidecar blend weights to try")
    parser.add_argument("--base", choices=["old", "new", "all", "v8"],
                        default="old",
                        help="Which base models to use: old (8-model), new (v7 trio), all (old+v7), v8 (4-model)")
    parser.add_argument("--sidecar", choices=["v2", "new", "all", "v8"],
                        default="v2",
                        help="Which sidecar: v2 (old sidecar_v2), new (v7 sidecars), all, v8 (v8/v8c sidecars)")
    args = parser.parse_args()

    # ── 1. Decide model sets ─────────────────────────────────────────────────
    if args.base == "old":
        base_stems = OLD_BASE_STEMS
    elif args.base == "new":
        base_stems = NEW_BASE_STEMS
    elif args.base == "v8":
        base_stems = V8_BASE_STEMS
    else:
        base_stems = OLD_BASE_STEMS + NEW_BASE_STEMS

    if args.sidecar == "v2":
        sidecar_stems = [SIDECAR_V2_STEM]
    elif args.sidecar == "new":
        sidecar_stems = NEW_SIDECAR_STEMS
    elif args.sidecar == "v8":
        sidecar_stems = V8_SIDECAR_STEMS
    else:
        sidecar_stems = [SIDECAR_V2_STEM] + NEW_SIDECAR_STEMS

    tag = f"{args.base}base_{args.sidecar}sidecar"

    # ── 2. Load logits ───────────────────────────────────────────────────────
    # Old models use raw logits (prefer_tta=False); new v7 models use TTA probs.
    # Mixing scales breaks the ensemble — keep each group consistent.
    base_is_old = (args.base in ("old", "all"))
    base_prefer_tta = not base_is_old   # False for old/all (raw logits), True for new (TTA probs)
    # When --base all, old and new models are in the same list — handle separately.
    if args.base == "all":
        print("=== Loading base val logits (old, non-TTA) ===")
        old_val,  old_names  = load_logit_set(OLD_BASE_STEMS, "val",  prefer_tta=False)
        print("=== Loading base val logits (new, TTA) ===")
        new_val,  new_names  = load_logit_set(NEW_BASE_STEMS, "val",  prefer_tta=True)
        base_val   = old_val  + new_val
        base_names = old_names + new_names
        print("=== Loading base test logits (old, non-TTA) ===")
        old_test, _ = load_logit_set(old_names, "test", prefer_tta=False)
        print("=== Loading base test logits (new, TTA) ===")
        new_test, _ = load_logit_set(new_names, "test", prefer_tta=True)
        base_test = old_test + new_test
    else:
        print("=== Loading base val logits ===")
        base_val,  base_names = load_logit_set(base_stems, "val",  prefer_tta=base_prefer_tta)
        print("=== Loading base test logits ===")
        base_test, _          = load_logit_set(base_names, "test", prefer_tta=base_prefer_tta)

    # Sidecars: v2 is old (non-TTA raw logits), new sidecars use TTA probs
    print("=== Loading sidecar val logits ===")
    if args.sidecar == "all":
        sc_val_old, sc_names_old = load_logit_set([SIDECAR_V2_STEM], "val", prefer_tta=False)
        sc_val_new, sc_names_new = load_logit_set(NEW_SIDECAR_STEMS,  "val", prefer_tta=True)
        sc_val, sc_names = sc_val_old + sc_val_new, sc_names_old + sc_names_new
    elif args.sidecar == "v2":
        sc_val,   sc_names    = load_logit_set(sidecar_stems, "val",  prefer_tta=False)
    else:
        sc_val,   sc_names    = load_logit_set(sidecar_stems, "val",  prefer_tta=True)
    print("=== Loading sidecar test logits ===")
    if args.sidecar == "all":
        sc_test_old, _ = load_logit_set(sc_names_old, "test", prefer_tta=False)
        sc_test_new, _ = load_logit_set(sc_names_new, "test", prefer_tta=True)
        sc_test = sc_test_old + sc_test_new
    elif args.sidecar == "v2":
        sc_test,  _           = load_logit_set(sc_names, "test", prefer_tta=False)
    else:
        sc_test,  _           = load_logit_set(sc_names, "test", prefer_tta=True)

    if not base_val or not sc_val:
        print("ERROR: could not load required logits. Aborting.")
        sys.exit(1)

    # ── 3. Val labels ────────────────────────────────────────────────────────
    val_labels = None
    for s in base_names + sc_names:
        val_labels = load_val_labels(s)
        if val_labels is not None:
            break
    if val_labels is None:
        print("ERROR: no val labels found. Aborting.")
        sys.exit(1)
    print(f"Val labels: {len(val_labels)} samples")

    # ── 4. Test video names ──────────────────────────────────────────────────
    video_names = None
    for s in base_names + sc_names:
        video_names = load_test_video_names(s)
        if video_names is not None:
            break
    if video_names is None:
        print("ERROR: no test video names found. Aborting.")
        sys.exit(1)

    # ── 5. Optimise base weights ─────────────────────────────────────────────
    print(f"\n=== Optimising base weights ({len(base_val)} models) ===")
    base_weights = optimise_weights(base_val, val_labels)
    for name, w in zip(base_names, base_weights):
        print(f"  {name:40s}  w={w:.4f}")
    base_val_logits  = weighted_average(base_val,  base_weights)
    base_test_logits = weighted_average(base_test, base_weights)
    base_val_acc = np.mean(np.argmax(base_val_logits, axis=1) == val_labels)
    print(f"  Base ensemble val acc: {base_val_acc:.4f}")

    # ── 6. Optimise sidecar weights ──────────────────────────────────────────
    print(f"\n=== Optimising sidecar weights ({len(sc_val)} models) ===")
    sc_weights = optimise_weights(sc_val, val_labels)
    for name, w in zip(sc_names, sc_weights):
        print(f"  {name:40s}  w={w:.4f}")
    sc_val_logits  = weighted_average(sc_val,  sc_weights)
    sc_test_logits = weighted_average(sc_test, sc_weights)
    sc_val_acc = np.mean(np.argmax(sc_val_logits, axis=1) == val_labels)
    print(f"  Sidecar ensemble val acc: {sc_val_acc:.4f}")

    # ── 7. Alpha sweep ───────────────────────────────────────────────────────
    print(f"\n=== Alpha sweep (base={args.base}, sidecar={args.sidecar}) ===")
    for alpha in args.alphas:
        blended_val  = (1 - alpha) * base_val_logits  + alpha * sc_val_logits
        blended_test = (1 - alpha) * base_test_logits + alpha * sc_test_logits
        val_acc  = np.mean(np.argmax(blended_val, axis=1) == val_labels)
        test_pred = np.argmax(blended_test, axis=1)
        fname = SUBS / f"blend_{tag}_alpha{int(alpha*100):02d}.csv"
        write_submission(video_names, test_pred, fname)
        print(f"  alpha={alpha:.2f}  val_acc={val_acc:.4f}  → {fname.name}")


if __name__ == "__main__":
    main()
