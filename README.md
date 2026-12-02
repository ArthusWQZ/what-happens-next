# What Happens Next? — Action anticipation on Something-Something V2

Given only the **first frames** of a video, predict which of 33 actions is about to happen.
This repository contains our two solutions to the *What Happens Next?* challenge of the
École polytechnique course **CSC_43M04_EP — Deep Learning in Computer Vision** (2026):

| Track | Rules | Approach | Private leaderboard (top-1) |
|---|---|---|---|
| [**Closed World**](closed_world/) | No external data, no pretrained weights | Self-supervised **VideoMAE** pre-training on the ~59K competition clips, ViT-S/ViT-B fine-tuning, SWA, 10-view TTA, 15-model ensemble + train+val "sidecars" | **53.06 %** |
| [**Open World**](open_world/) | Anything goes | Fine-tuning **V-JEPA 2 ViT-L** (already fine-tuned on the full SSv2) in two phases with layer-wise LR decay, 3-model ensemble | **68.0 %** |

The Closed World track is the core of this project: every weight was learned from the
competition data alone, starting from random initialisation.

## The task

- **Data:** a 33-class subset of [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)
  (e.g. *Pretending to put something into something*, *Moving something from left to right*),
  given as pre-extracted JPEG frames. Only the beginning of each clip is provided.
- **Splits:** 44,993 training clips, 6,745 validation clips, 6,913 test clips (58,651 in total).
  Class 027 never appears.
- **Metric:** top-1 accuracy on a hidden test set (public / private split).

SSv2 is hard because classes are defined by *motion and intent*, not by objects:
the same hand and the same cup appear in "putting", "pretending to put" and "taking".
Some classes are also mirror images of each other (left-to-right vs right-to-left),
so a naive horizontal flip silently corrupts labels.

## Closed World highlights

- **VideoMAE pre-training from scratch.** Tube masking (75 % or 90 %) on 4-frame clips, ViT-S and
  ViT-B encoders, three pre-training runs of 400–800 epochs. The pre-trained ViTs reach
  **42–46 %**, against **29.5 %** for a TSM-ResNet18 trained from scratch. No ViT was trained
  without pre-training, so this gap mixes the effects of pre-training and architecture.
- **Fine-tuning study.** Plain vs divided space-time attention (TimeSformer-style), mean /
  attention / Perceiver pooling heads, layer-wise LR decay, RandAugment, Random Erasing and a
  label-aware flip that swaps the mirrored classes.
- **Inference.** Stochastic Weight Averaging (+0.65 pp on average) and 10-view test-time
  augmentation (+1.1 pp on average, with label swapping on flipped views).
- **Ensembling.** A uniform average of 15 models reaches 50.7 % top-1 on validation
  (vs 46.4 % for the best single model). Blending in six models re-trained on train + val
  gives the final **53.06 %**. The exact submission can be rebuilt from cached model outputs
  with [`reproduce_final_submission.py`](closed_world/src/reproduce_final_submission.py).
- **Infrastructure.** Hydra configs for every experiment, resumable training, multi-node
  DDP pre-training with `torchrun` over SSH. Most jobs ran on a single RTX 3090.

See [`closed_world/README.md`](closed_world/README.md) for the full method and results.

## Repository layout

```
.
├── closed_world/          # Track A — everything trained from scratch
│   ├── src/               # pretrain.py, train.py, ensemble.py, models/, configs/ ...
│   └── scripts/           # tmux and multi-node DDP launchers
├── open_world/            # Track B — V-JEPA 2 fine-tuning
│   └── src/
├── pyproject.toml
└── data/                  # (not versioned) train/ val/ test/ frame folders
```

## Setup

```bash
uv sync                      # closed world dependencies
uv sync --extra open-world   # + Hugging Face transformers for the open world track
```

Place the frames under `data/` (or point `SSV2_DATA_ROOT` at them):

```
data/
├── train/<NNN_class_name>/video_<id>/frame_*.jpg
├── val/<NNN_class_name>/video_<id>/frame_*.jpg
└── test/video_<id>/frame_*.jpg
```

All scripts are run from the track's `src/` folder, for example:

```bash
cd closed_world/src
python pretrain.py experiment=video_mae_b_pretrain_v3
python train.py experiment=video_mae_b_finetune_v8c
```

Checkpoints are written to `<track>/checkpoints/` and submissions to `<track>/submissions/`
(both ignored by git).

## Credits

- Team of two: the **Closed World** track was led by Arthus Wauquiez and the **Open World**
  track by Aymeric Collin; each contributed to the other's track.
- The training skeleton (Hydra layout, data loader, CNN baselines) comes from the course
  starter code; everything else was written for the challenge.
- Methods build on VideoMAE (Tong et al., 2022), TimeSformer (Bertasius et al., 2021),
  Perceiver (Jaegle et al., 2021), TSM (Lin et al., 2019), SWA (Izmailov et al., 2018) and
  V-JEPA 2 (Assran et al., 2025).
- The dataset is not redistributed here. Something-Something V2 is © Qualcomm and subject
  to its own licence.
