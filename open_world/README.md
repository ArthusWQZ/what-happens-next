# Open World track — fine-tuning V-JEPA 2

*Led by Aymeric Collin, with contributions from Arthus Wauquiez.*

**Rules:** external data and pretrained models allowed.
**Result:** 68.0 % top-1 on the private leaderboard.

## Approach

### Backbone choice

Three video transformers already fine-tuned on the full Something-Something V2 (174 classes)
were adapted to the 33-class subset:

| Backbone | Hugging Face checkpoint | Val top-1 |
|---|---|---|
| TimeSformer-Base | `facebook/timesformer-base-finetuned-ssv2` | 54.3 % |
| VideoMAE-Base | `MCG-NJU/videomae-base-finetuned-ssv2` | 54.3 % |
| **V-JEPA 2 ViT-L** | `facebook/vjepa2-vitl-fpc16-256-ssv2` | **66.8–67.6 %** |

V-JEPA 2 is pre-trained by predicting the *latent representations* of masked regions rather
than their pixels. Its ViT-L encoder (24 blocks, ~300M parameters) beat the two Base models
by more than 12 pp, a gap that no regularisation or ensembling of the weaker models closed.
ViViT, EfficientNet-GRU and a V-JEPA 2 ViT-g configuration are also in the code but were not
part of the final results.

### Fine-tuning recipe ([`configs/train/vjepa2.yaml`](src/configs/train/vjepa2.yaml))

- **Input:** 16 frames at 256×256, matching the V-JEPA 2 checkpoint. The clips only provide
  4 real frames, so each is repeated (linspace sampling).
- **Head:** the 174-class linear classifier is replaced by a new 33-class one. The
  checkpoint's attentive pooler is kept and retrained with it.
- **Phase 1 (3 epochs):** backbone frozen, only the pooler and classifier train (lr 1e-4).
- **Phase 2 (9 epochs):** full fine-tuning with layer-wise LR decay, from 2e-5 for the top
  block down by ×0.75 per block, cosine schedule with 2 warm-up epochs, weight decay 0.1.
- **Regularisation:** random crop (256 from 292) and colour jitter, MixUp (α = 0.4), label
  smoothing 0.1, class-balanced sampling. No horizontal flip.
- **Memory:** gradient checkpointing and fp16 mixed precision make ViT-L fit on one 24 GB GPU.

### Hard classes ([`vjepa2_balanced`](src/configs/experiment/vjepa2_balanced_ssv2.yaml))

[`analyze_per_class.py`](src/analyze_per_class.py) showed that the *Pretending to…* classes
lagged far behind (19 % for *Pretending to put something into something*). The balanced
variant adds focal loss (γ = 2) and oversamples the weakest classes by ×1.3 to ×3.

### Ensemble ([`ensemble.py`](src/ensemble.py))

Weighted average of the softmax outputs of three V-JEPA 2 runs:

| Run | Config | Val top-1 | Weight |
|---|---|---|---|
| Balanced | `vjepa2_balanced_ssv2` | 67.59 % | 1.0 |
| Standard | `vjepa2_ssv2` | 66.82 % | 0.9 |
| Replicate | `vjepa2_ssv2`, independent run | 67.49 % | 0.7 |

## Results

| Submission | Private leaderboard |
|---|---|
| **3 × V-JEPA 2 ViT-L** | **68.0 %** |
| 3 × V-JEPA 2 + VideoMAE-Base | 67.8 % |

Adding the much weaker VideoMAE-Base model hurt: its errors outweighed the extra diversity.

**Caveat:** every backbone in this track was fine-tuned with labels on the full SSv2. SSv2's
test labels were never released, so the competition clips most likely come from its labelled
splits and may overlap the backbones' training data; these scores are probably optimistic.
The Closed World track is not affected: all its weights were learned from the competition
clips alone.

## Reproducing

From `open_world/src/` (requires `uv sync --extra open-world`):

```bash
python train.py experiment=vjepa2_ssv2
python train.py experiment=vjepa2_balanced_ssv2
python train.py experiment=vjepa2_ssv2 \
  training.checkpoint_path=../checkpoints/vjepa2_replicate/best_model.pt \
  training.resume_path=../checkpoints/vjepa2_replicate/latest_checkpoint.pt

python ensemble.py      # writes ../submissions/submission_ensemble.csv
```

Set `wandb.enabled=true` to log runs to Weights & Biases (requires `uv sync --extra wandb`).
