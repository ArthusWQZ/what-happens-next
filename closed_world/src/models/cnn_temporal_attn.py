"""
CNN + Temporal Self-Attention with multiple backbone options.

Three paths depending on backbone:

  resnet18 / resnet34  (2D, per-frame):
    (B, T, C, H, W) -> CNN per frame -> (B, T, feat)
    -> CLS + T tokens -> Transformer -> CLS -> classifier

  mc3_18  (3D mixed convs, T preserved throughout):
    (B, T, C, H, W) -> 3D CNN (B, C, T, H, W) -> AdaptivePool3d(T,1,1)
    -> (B, T, 512) -> Transformer -> CLS -> classifier
    Best fit for SSv2: 3D CNN bakes motion features into each token,
    then attention reasons over the temporal sequence.

  r2plus1d_18  (factorised 3D, T collapses to 1 by layer3 for T=4):
    (B, T, C, H, W) -> 3D CNN -> global pool -> (B, 512) -> classifier
    Temporal modelling happens inside the backbone; no head needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.models.video as video_models


# ── backbone helpers ──────────────────────────────────────────────────────────

def _build_2d_backbone(name: str, pretrained: bool) -> tuple[nn.Module, int]:
    if name == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
    elif name == "resnet34":
        w = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet34(weights=w)
    else:
        raise ValueError(name)
    feat_dim = m.fc.in_features
    m.fc = nn.Identity()
    return m, feat_dim


class _MC3TemporalExtractor(nn.Module):
    """MC3-18 up to layer4, then AdaptiveAvgPool3d(T,1,1) → (B, T, 512)."""

    def __init__(self, num_frames: int) -> None:
        super().__init__()
        m = video_models.mc3_18(weights=None)
        self.stem = m.stem
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4
        self.pool = nn.AdaptiveAvgPool3d((num_frames, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        x = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        x = self.pool(x)                              # (B, 512, T, 1, 1)
        return x.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # (B, T, 512)


# ── main model ────────────────────────────────────────────────────────────────

_2D_BACKBONES = {"resnet18", "resnet34"}
_3D_TEMPORAL = {"mc3_18"}       # T preserved → use temporal attention head
_3D_GLOBAL = {"r2plus1d_18"}    # T collapses → global pool + direct classify


class CNNTemporalAttn(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_frames: int = 4,
        pretrained: bool = False,
        backbone: str = "resnet18",
        d_model: int = 512,
        nhead: int = 8,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone

        if backbone in _2D_BACKBONES:
            self.backbone, feat_dim = _build_2d_backbone(backbone, pretrained)
            self._use_attn = True
        elif backbone in _3D_TEMPORAL:
            self.backbone = _MC3TemporalExtractor(num_frames)
            feat_dim = 512
            self._use_attn = True
        elif backbone in _3D_GLOBAL:
            m = video_models.r2plus1d_18(weights=None)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
            self._use_attn = False
        else:
            raise ValueError(f"Unknown backbone: {backbone!r}")

        if self._use_attn:
            self.proj = nn.Linear(feat_dim, d_model) if d_model != feat_dim else nn.Identity()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos_embed = nn.Parameter(torch.zeros(1, num_frames + 1, d_model))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)
            self.norm = nn.LayerNorm(d_model)
            self.drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(d_model, num_classes)
            nn.init.trunc_normal_(self.cls_token, std=0.02)
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        else:
            self.drop = nn.Dropout(dropout)
            self.classifier = nn.Linear(feat_dim, num_classes)

        nn.init.trunc_normal_(self.classifier.weight, std=0.02)

    def forward(self, video_batch: torch.Tensor) -> torch.Tensor:
        """video_batch: (B, T, C, H, W) -> logits: (B, num_classes)"""
        B, T, C, H, W = video_batch.shape

        if self.backbone_name in _3D_GLOBAL:
            # R2+1D: temporal collapses inside backbone → global feature
            feat = self.backbone(video_batch.permute(0, 2, 1, 3, 4))  # (B, 512)
            return self.classifier(self.drop(feat))

        if self.backbone_name in _3D_TEMPORAL:
            # MC3: per-timestep 3D features
            feat = self.backbone(video_batch.permute(0, 2, 1, 3, 4))  # (B, T, 512)
        else:
            # 2D: per-frame features
            frames = video_batch.reshape(B * T, C, H, W)
            feat = torch.flatten(self.backbone(frames), 1).view(B, T, -1)  # (B, T, feat)

        feat = self.proj(feat)                                # (B, T, d_model)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, feat], dim=1) + self.pos_embed
        tokens = self.transformer(tokens)
        cls_out = self.norm(tokens[:, 0])
        return self.classifier(self.drop(cls_out))
