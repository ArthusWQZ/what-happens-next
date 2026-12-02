# Closed World track — VideoMAE from scratch

*Led by Arthus Wauquiez, with contributions from Aymeric Collin.*

**Rules:** only the competition clips may be used. No external data, no pretrained weights.
**Result:** 53.06 % top-1 on the private leaderboard (51.02 % public).

## Pipeline

```
 4 frames ──► 2×16×16 tubes ──► 392 tokens ──► ViT encoder ──► pooling head ──► 33 classes
                                                  ▲
           Phase 1: VideoMAE self-supervised pre-training (no labels)
           Phase 2: supervised fine-tuning, SWA, 10-view TTA, ensembling
```

### 1. Input

Each clip is reduced to **4 evenly spaced frames** at 224×224. A 3D convolution cuts it
into 2-frame × 16×16-pixel tubes, giving 2 time steps × 14×14 positions = **392 tokens**.
Positions are encoded with fixed 3D sinusoidal embeddings.

### 2. Self-supervised pre-training (VideoMAE)

[`models/video_mae.py`](src/models/video_mae.py), [`pretrain.py`](src/pretrain.py)

- **Tube masking:** a random 75 % or 90 % of the 196 spatial positions are hidden at *both*
  time steps, so the network cannot copy the missing patch from the neighbouring frame.
  The encoder only sees the visible tokens (98 or 38 of 392).
- **Encoder:** ViT-S (384-d, 6 heads) or ViT-B (768-d, 12 heads), 12 pre-norm blocks.
- **Decoder:** 4 lightweight blocks (half the encoder width) that predict the pixels of the
  hidden tubes. The loss is the MSE on per-patch-normalised pixels, masked tokens only.
- **Optimiser:** AdamW (β = 0.9, 0.95), lr 1.5e-4, weight decay 0.05, cosine schedule with
  10 % warm-up, mixed precision.

| Backbone | Config | Epochs | Mask | Clips |
|---|---|---|---|---|
| ViT-S | `video_mae_pretrain` | 400 | 75 % | train |
| ViT-B v1 | `vit_b_pretrain` | 400 | 75 % | train (45.0K) |
| ViT-B v2 | `video_mae_b_pretrain_v2` | 800 | 90 % | train + val + test frames (58.7K) |
| ViT-B v3 | `video_mae_b_pretrain_v3` | 800 | 75 % | train + val + test frames (58.7K) |

Pre-training uses no labels, so the validation and test *frames* are legitimate
pre-training data. The ViT-S run was distributed over 4 machines with `torchrun`
([`scripts/launch_pretrain_ddp.sh`](scripts/launch_pretrain_ddp.sh)).

### 3. Fine-tuning

[`train.py`](src/train.py) loads the pre-trained encoder, drops the decoder and adds a head:

- **Encoder attention:** plain (all 392 tokens attend to each other) or
  **divided space-time** (TimeSformer-style: blocks alternate between attention within a
  time step and attention across time steps at the same position).
- **Pooling head:** mean pool, single-query attention pool, or a **Perceiver head**
  (8 or 16 learned queries cross-attend to all tokens, followed by 4 self-attention blocks).
- **Recipe:** AdamW, layer-wise LR decay (0.75–0.85), DropPath, label smoothing 0.1,
  class-weighted cross-entropy, gradient clipping, mixed precision.
- **Augmentation**, identical across the 4 frames of a clip: random resized crop
  (scale 0.7–1.0), colour jitter, RandAugment, Random Erasing, and a **label-aware horizontal
  flip** that swaps the two mirrored classes (018 ↔ 019) instead of corrupting them.
- **Stochastic Weight Averaging** over the last 25–50 % of epochs, kept only when it beats
  the best epoch.

### 4. Inference and ensembling

- **10-view TTA** ([`utils.py`](src/utils.py)): 5 crops × horizontal flip, averaged
  probabilities, with the 018/019 scores swapped on flipped views.
- **Ensemble:** the probabilities of 15 models are averaged with equal weights. Tuning the
  weights on validation accuracy brought nothing: the objective is piecewise constant, so
  the optimiser barely moves from its starting point.
- **Sidecars:** six ViT-B models re-trained on train + val with the same recipe
  (`*_sidecar` configs). Their averaged probabilities are blended with the base ensemble:
  `p = (1 − α) · base + α · sidecars`. The official score used α = 0.50.

## Results

### Single models (validation, top-1 %)

| Model | Backbone | Attention + head | Single view | 10-view TTA |
|---|---|---|---|---|
| TSM-ResNet18, from scratch | — | temporal shift | 29.5 | — |
| ViT-S (best of 5) | ViT-S | plain + attention pool | 42.3 | — |
| `video_mae_b_finetune` | v1 | divided + Perceiver (8 q) | 42.3 | 43.3 |
| `video_mae_b_finetune_v2` | v1 | plain + mean pool | 45.7 | **46.4** |
| `video_mae_b_finetune_v8` | v2 | divided + Perceiver (16 q) | 44.5 | 46.1 |
| `video_mae_b_finetune_v8c` | v3 | divided + Perceiver (16 q) | **46.0** | 46.3 |

Across the ten ViT-B ensemble members, SWA added +0.65 pp and TTA +1.1 pp on average.

### Ensembles

| Ensemble | Models | Val top-1 | Val top-5 |
|---|---|---|---|
| ViT-S only | 5 | 46.2 | 75.6 |
| ViT-B, v1 backbone | 3 | 48.2 | 73.6 |
| ViT-B, v2/v3 backbones | 7 | 50.0 | 78.3 |
| All ViT-B | 10 | 50.1 | 78.4 |
| **All 15** | 15 | **50.7** | **79.4** |

### Leaderboard

| Submission | Val | Public | Private |
|---|---|---|---|
| 8 models (weights tuned on val) | 49.6 | 49.20 | 50.95 |
| 8 models + 1 sidecar, α = 0.30 | — | 50.41 | 51.53 |
| 15 models | 50.7 | 49.49 | 52.08 |
| 15 models + 6 sidecars, α = 0.30 | — | **51.02** | 52.83 |
| **15 models + 6 sidecars, α = 0.50** (official) | — | 50.91 | **53.06** |

Sidecar blends cannot be scored on validation, since the sidecars were trained on it.

### What mattered

1. **Pre-trained ViTs reached 42–46 %**, against 29.5 % for the best model trained from
   scratch (a CNN). The comparison also changes the architecture: a ViT fine-tuned without
   pre-training would isolate the effect of pre-training.
2. **Ensembling** added +4.3 pp on validation, and diversity mattered more than individual
   quality: the 5 weaker ViT-S models still improved the ViT-B ensemble.
3. **Sidecars** added about +1 pp on the private leaderboard.
4. **Divided space-time attention did not clearly beat plain attention.** With only 2 time
   steps, the temporal blocks attend over 2 tokens each, and the encoder was pre-trained
   with plain attention. Comparisons are confounded (backbone, recipe and head changed
   together).

### Known quirk

`pretrain.py` normalises frames with ImageNet statistics, while `train.py` and inference
use mean = std = 0.5. All results above were obtained with this mismatch, and the code is
kept as is so that they stay reproducible.

## The 15 ensemble members

| Group | Configs |
|---|---|
| ViT-S (5) | `video_mae_finetune` and four variants (see below) |
| ViT-B, v1 backbone (3) | `video_mae_b_finetune`, `_v2`, `_v3` |
| ViT-B, v2/v3 backbones (7) | `video_mae_b_finetune_v7`, `_v7c`, `_v7d`, `_v8`, `_v8b`, `_v8c`, `_v8d` |
| Sidecars (6) | `video_mae_b_finetune_v7_sidecar`, `_v7b_sidecar`, `_v7c_sidecar`, `_v7d_sidecar`, `_v8_sidecar`, `_v8c_sidecar` |

The ViT-S variants were launched from `video_mae_finetune` with command-line overrides:

```bash
# video_mae_v2
python train.py experiment=video_mae_finetune training.checkpoint_path=../checkpoints/video_mae_v2.pt \
  model.use_attn_pool=false model.drop_path_rate=0.15 model.dropout_rate=0.1 training.lr=5e-4
# video_mae_v3 (8 frozen blocks); v5 and v6 use num_frozen_layers=10
python train.py experiment=video_mae_finetune training.checkpoint_path=../checkpoints/video_mae_v3.pt \
  model.use_attn_pool=false model.num_frozen_layers=8 model.drop_path_rate=0.2 model.dropout_rate=0.2 \
  model.attn_dropout=0.2 training.lr=5e-4 training.epochs=60 training.warmup_epochs=5 \
  training.weight_decay=0.1 training.swa_start_fraction=0.5
```

## Reproducing

From `closed_world/src/`:

```bash
# 1. Pre-train a backbone (single GPU, or multi-node with ../scripts/launch_pretrain_ddp.sh)
python pretrain.py experiment=video_mae_b_pretrain_v3

# 2. Fine-tune ensemble members and sidecars
python train.py experiment=video_mae_b_finetune_v8c
python train.py experiment=video_mae_b_finetune_v8c_sidecar

# 3. Cache validation and test outputs next to each checkpoint
#    (ViT-B with TTA, ViT-S without; test outputs are cached when --submission-output is set)
python ensemble.py --tta --submission-output ../submissions/vit_b.csv \
  --checkpoints ../checkpoints/video_mae_b_v8c.pt ../checkpoints/video_mae_b_v8c_sidecar.pt
python ensemble.py --submission-output ../submissions/vit_s.csv \
  --checkpoints ../checkpoints/video_mae.pt ../checkpoints/video_mae_v2.pt

# 4. Build the final submission from the caches
python reproduce_final_submission.py --alphas 0.30 0.50
```

Given the cached outputs of the 21 models, step 4 rebuilds the submitted files exactly.
`train.sh` / `pretrain.sh` in [`scripts/`](scripts/) run a job in a detached tmux session,
and `train.py` / `pretrain.py` resume from their last checkpoint with `training.resume=true`.

## Code map

| File | Role |
|---|---|
| `src/models/video_mae.py` | Tube embedding, ViT encoder (plain or divided attention), VideoMAE pre-trainer, Perceiver and attention-pool heads |
| `src/pretrain.py` | Masked-autoencoder pre-training (single GPU or DDP) |
| `src/train.py` | Fine-tuning with LLRD, SWA, class weights, resumable checkpoints |
| `src/utils.py` | Clip-consistent augmentations, label-aware flip, TTA, atomic checkpoint saving |
| `src/ensemble.py` | Inference with logit caching, ensemble evaluation, submission writing |
| `src/blend_submissions.py` | Base ensemble + sidecar blending sweeps used during the challenge |
| `src/reproduce_final_submission.py` | Rebuilds the final submission from cached outputs |
| `src/models/tsm_resnet.py`, `cnn_*`, `diff_trans.py`, `tsm_former.py` | From-scratch CNN baselines explored before VideoMAE |
