"""
DiffTransNet: Two-stream (appearance + pixel-level motion) + Temporal Transformer.

Appearance stream: ResNet18 per-frame features (512-dim).
Motion stream:     small ConvNet on signed frame differences (pixel-level optical flow
                   approximation) → compact direction-sensitive features (128-dim).
Temporal head:     Transformer encoder (2 layers, 4 heads) over T tokens with
                   learnable positional embeddings — captures full temporal order.

Input:  (B, T, C, H, W)
Output: (B, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _make_motion_net() -> nn.Sequential:
    """Small ConvNet: (3, 224, 224) → (128,) via 4 stride-2 convolutions + GAP."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(1),
    )


class DiffTransNet(nn.Module):
    """Two-stream Temporal Transformer for direction-sensitive video recognition.

    Combines appearance (per-frame ResNet18) with pixel-level motion (signed
    inter-frame differences) and aggregates via full temporal self-attention.
    """

    def __init__(
        self,
        num_classes: int,
        num_frames: int = 4,
        pretrained: bool = False,
        d_model: int = 512,
        nhead: int = 4,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 1024,
        transformer_dropout: float = 0.1,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if num_frames < 2:
            raise ValueError(f"num_frames must be ≥ 2 (motion stream needs ≥ 1 difference); got {num_frames}")
        self.num_frames = num_frames

        # Appearance stream: ResNet18 backbone (no FC, no TSM shifts)
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights, zero_init_residual=not pretrained)
        appearance_dim = backbone.fc.in_features  # 512
        backbone.fc = nn.Identity()
        self.appearance = backbone

        # Motion stream: small ConvNet on pixel-level signed frame differences
        motion_dim = 128
        self.motion = _make_motion_net()

        # Fuse appearance (512) + motion (128) → d_model tokens
        self.proj = nn.Sequential(
            nn.Linear(appearance_dim + motion_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # Learnable temporal positional embeddings — encode frame order
        self.pos_embed = nn.Parameter(torch.zeros(1, num_frames, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Temporal Transformer: pre-norm for stable from-scratch training
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=True,  # pre-norm avoids gradient explosion at init
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        self.bn_head = nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        # Projection layer
        nn.init.trunc_normal_(self.proj[0].weight, std=0.02)
        nn.init.zeros_(self.proj[0].bias)

        # Transformer layers: trunc_normal for all Linear weights
        for m in self.transformer.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Zero-init output paths so each Transformer block starts as identity
        for layer in self.transformer.layers:
            nn.init.zeros_(layer.self_attn.out_proj.weight)
            nn.init.zeros_(layer.linear2.weight)

        # Near-zero classifier init: near-uniform predictions at epoch 0
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        """video_batch: (B, T, C, H, W) → logits: (B, num_classes)"""
        B, T, C, H, W = video_batch.shape

        # --- Appearance stream ---
        frames = video_batch.reshape(B * T, C, H, W)
        app_feats = self.appearance(frames)           # (B*T, 512)
        app_feats = app_feats.view(B, T, -1)          # (B, T, 512)

        # --- Motion stream ---
        # Signed pixel-level differences: direct optical-flow approximation.
        # Captures direction from epoch 1, even with random backbone weights.
        diffs = video_batch[:, 1:] - video_batch[:, :-1]   # (B, T-1, C, H, W)
        diffs_flat = diffs.reshape(B * (T - 1), C, H, W)
        mot_feats = self.motion(diffs_flat).flatten(1)      # (B*(T-1), 128)
        mot_feats = mot_feats.view(B, T - 1, -1)           # (B, T-1, 128)
        # Zero-pad last frame: no future frame exists, model learns "zero = static"
        mot_feats = F.pad(mot_feats, (0, 0, 0, 1))         # (B, T, 128)

        # --- Fusion ---
        combined = torch.cat([app_feats, mot_feats], dim=-1)  # (B, T, 640)
        tokens = self.proj(combined)                           # (B, T, d_model)

        # --- Temporal Transformer ---
        tokens = tokens + self.pos_embed     # inject temporal order
        tokens = self.transformer(tokens)    # (B, T, d_model)

        pooled = tokens.mean(dim=1)          # (B, d_model)
        return self.classifier(self.dropout(self.bn_head(pooled)))
