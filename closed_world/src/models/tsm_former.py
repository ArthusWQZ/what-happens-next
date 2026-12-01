"""
TSMFormer: ResNet50 with Temporal Shift Module + 2-layer Transformer temporal head.

Combines TSM's proven local temporal channel-shifts with a Transformer that learns
which of the T=4 temporal positions is most informative for action anticipation.
Unlike mean pooling (equal weight on all frames), the Transformer can learn that
later frames (showing the action further along) are more predictive than the first frame.

Forward:
    Input:  (B, T, C, H, W)
    Reshape: (B*T, C, H, W)
    ResNet50 with TSM at every block (fold_div=4 → 25% channel shift, good for T=4)
    Reshape: (B, T, 2048)
    Linear(2048 → d_model) + LayerNorm + learned pos embedding
    2-layer pre-norm TransformerEncoder (nhead=4, dim_ff=1024)
    Mean pool: (B, d_model)
    BatchNorm1d → Dropout → Linear → (B, num_classes)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from models.tsm_resnet import TemporalShift


class TSMFormer(nn.Module):
    def __init__(
        self,
        num_classes: int,
        num_frames: int = 4,
        pretrained: bool = False,
        fold_div: int = 4,
        d_model: int = 512,
        nhead: int = 4,
        num_transformer_layers: int = 2,
        dim_feedforward: int = 1024,
        transformer_dropout: float = 0.1,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_frames = num_frames

        if pretrained:
            backbone_net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        else:
            # zero_init_residual: last BN gamma per residual block → 0 (identity at init)
            backbone_net = models.resnet50(weights=None, zero_init_residual=True)

        feature_dim = backbone_net.fc.in_features  # 2048
        backbone_net.fc = nn.Identity()

        # Wrap every residual block with TSM. fold_div=4 shifts 25% of channels —
        # more temporal mixing than the default fold_div=8, appropriate for T=4.
        for layer in [
            backbone_net.layer1,
            backbone_net.layer2,
            backbone_net.layer3,
            backbone_net.layer4,
        ]:
            for i, block in enumerate(layer):
                layer[i] = TemporalShift(block, n_segment=num_frames, fold_div=fold_div)

        self.backbone = backbone_net

        # Project backbone features to Transformer dimension
        self.proj = nn.Linear(feature_dim, d_model)
        self.proj_norm = nn.LayerNorm(d_model)

        # Learned positional embedding: (1, T, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_frames, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Temporal Transformer (pre-norm for stable from-scratch training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=transformer_dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_transformer_layers)

        # Classifier head (BN → Dropout → Linear, same as other models in this repo)
        self.bn_head = nn.BatchNorm1d(d_model)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()
        self.classifier = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        # Projection layer: trunc_normal instead of Kaiming uniform
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

        # Transformer layers: trunc_normal for all Linear weights
        for m in self.transformer.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Zero-init the output paths so each Transformer block starts as identity:
        #   - attention output projection (W_o)
        #   - FFN second linear (the one that writes back to the residual stream)
        for layer in self.transformer.layers:
            nn.init.zeros_(layer.self_attn.out_proj.weight)
            nn.init.zeros_(layer.linear2.weight)

        # Near-zero classifier init: initial logits ≈ 0 → near-uniform softmax at epoch 0
        nn.init.normal_(self.classifier.weight, std=0.01)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape

        # Per-frame features via ResNet50+TSM
        x = x.reshape(B * T, C, H, W)
        x = self.backbone(x)          # (B*T, 2048)
        x = x.reshape(B, T, -1)       # (B, T, 2048)

        # Project to Transformer dimension
        x = self.proj(x)              # (B, T, d_model)
        x = self.proj_norm(x)

        # Add positional embedding
        x = x + self.pos_embed        # (B, T, d_model)

        # Temporal self-attention
        x = self.transformer(x)       # (B, T, d_model)

        # Mean pool over temporal dimension
        x = x.mean(dim=1)             # (B, d_model)

        return self.classifier(self.dropout(self.bn_head(x)))
