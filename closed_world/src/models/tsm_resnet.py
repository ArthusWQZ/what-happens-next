"""
Temporal Shift Module (TSM) on ResNet-18 or ResNet-50, with optional
Temporal Difference Attention (TDA).

TSM inserts a zero-cost channel-shift before each residual block so that 2D
convolutions implicitly learn temporal relationships.

TDA replaces naive mean pooling: it computes inter-frame feature differences
(local + global), derives SE-style channel attention from the motion context,
and applies it to the temporal mean — explicitly modeling action direction
(critical for SSv2's direction-sensitive classes).

Forward:
    Input:  (B, T, C, H, W)
    Reshape: (B*T, C, H, W)
    At each residual block: shift 1/fold_div channels from t-1→t (look back)
                            shift 1/fold_div channels from t+1→t (look forward)
    Backbone: ResNet up to global average pool → (B*T, D)
    Reshape: (B, T, D)
    TDA (optional): motion-weighted pooling → (B, D)
    Mean pool (default): (B, D)
    Linear classifier: (B, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _temporal_shift(x: torch.Tensor, n_segment: int, fold_div: int) -> torch.Tensor:
    nt, c, h, w = x.size()
    n_batch = nt // n_segment
    x = x.view(n_batch, n_segment, c, h, w)

    fold = c // fold_div
    out = x.clone()
    # Channels 0..fold-1: shift backward (t receives from t-1, i.e. look at past)
    out[:, 1:, :fold] = x[:, :-1, :fold]
    out[:, 0, :fold] = 0
    # Channels fold..2*fold-1: shift forward (t receives from t+1, i.e. look at future)
    out[:, :-1, fold : 2 * fold] = x[:, 1:, fold : 2 * fold]
    out[:, -1, fold : 2 * fold] = 0
    # Remaining channels: unchanged

    return out.view(nt, c, h, w)


class TemporalShift(nn.Module):
    """Wraps an existing nn.Module and applies a temporal channel shift before it."""

    def __init__(self, net: nn.Module, n_segment: int, fold_div: int = 8) -> None:
        super().__init__()
        self.net = net
        self.n_segment = n_segment
        self.fold_div = fold_div

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _temporal_shift(x, self.n_segment, self.fold_div)
        return self.net(x)


class TemporalDifferenceAttention(nn.Module):
    """TDN-lite: SE-style channel attention derived from inter-frame feature differences.

    Given per-frame GAP features (B, T, C), computes T-1 local diffs + 1 global diff,
    aggregates them into a motion context vector, then uses a 2-layer SE bottleneck to
    produce channel attention weights applied to the temporal mean pool.

    For T=4: 3 local diffs + 1 global diff = 4 difference vectors → one motion context.
    """

    def __init__(self, feature_dim: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(feature_dim // reduction, 32)
        self.se = nn.Sequential(
            nn.Linear(feature_dim, mid, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(mid, feature_dim, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, T, C)
        local_diffs = feats[:, 1:, :] - feats[:, :-1, :]    # (B, T-1, C)
        global_diff = feats[:, -1:, :] - feats[:, :1, :]    # (B, 1, C)
        motion_ctx = torch.cat([local_diffs, global_diff], dim=1).mean(dim=1)  # (B, C)
        attention = self.se(motion_ctx)                       # (B, C)
        mean_pool = feats.mean(dim=1)                         # (B, C)
        return mean_pool * (1.0 + attention)                  # (B, C): residual skip, init ≈ 1.5x


class TSMResNet(nn.Module):
    """TSM on ResNet-18 or ResNet-50, with optional Temporal Difference Attention.

    Works identically for BasicBlock (ResNet-18) and Bottleneck (ResNet-50):
    TemporalShift wraps each block as an nn.Module and shifts the block's input
    channels at runtime — no hardcoded channel counts.
    """

    _BACKBONES = {
        "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
    }

    def __init__(
        self,
        num_classes: int,
        num_frames: int = 4,
        pretrained: bool = False,
        fold_div: int = 8,
        backbone: str = "resnet18",
        use_tda: bool = False,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if backbone not in self._BACKBONES:
            raise ValueError(
                f"backbone must be one of {list(self._BACKBONES)}, got {backbone!r}"
            )

        factory, weights_enum = self._BACKBONES[backbone]
        weights = weights_enum if pretrained else None
        # zero_init_residual: last BN gamma in each residual block → 0, making each
        # block an identity map at init. Gradients flow cleanly from the first step.
        # Has no effect when pretrained weights are loaded (they overwrite init).
        backbone_net = factory(weights=weights, zero_init_residual=not pretrained)

        feature_dim = backbone_net.fc.in_features  # 512 (resnet18) or 2048 (resnet50)
        backbone_net.fc = nn.Identity()

        for layer_name in ("layer1", "layer2", "layer3", "layer4"):
            layer = getattr(backbone_net, layer_name)
            for i in range(len(layer)):
                layer[i] = TemporalShift(layer[i], n_segment=num_frames, fold_div=fold_div)

        self.backbone = backbone_net
        self.num_frames = num_frames
        self.tda = TemporalDifferenceAttention(feature_dim) if use_tda else None
        self.bn_head = nn.BatchNorm1d(feature_dim)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(feature_dim, num_classes)

        # Near-zero classifier init: initial logits ≈ 0 → near-uniform softmax at epoch 0.
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        """
        video_batch: (batch_size, T, C, H, W)
        returns logits: (batch_size, num_classes)
        """
        B, T, C, H, W = video_batch.shape

        # (B*T, C, H, W) — TSM shifts happen inside the backbone blocks
        frames = video_batch.reshape(B * T, C, H, W)

        frame_features = torch.flatten(self.backbone(frames), start_dim=1)  # (B*T, D)
        sequence = frame_features.view(B, T, -1)                            # (B, T, D)

        if self.tda is not None:
            pooled = self.tda(sequence)          # (B, D) — motion-attended
        else:
            pooled = sequence.mean(dim=1)        # (B, D) — plain mean pool

        return self.classifier(self.dropout(self.bn_head(pooled)))


# Backward-compatible alias — existing code importing TSMResNet18 continues to work.
TSMResNet18 = TSMResNet
