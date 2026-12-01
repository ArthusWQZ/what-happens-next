"""
VideoMAE: Masked Autoencoder for video, ViT-Small or ViT-B backbone.

Two exported classes:
  VideoMAEPretrainer  — encoder + decoder for self-supervised pre-training.
  VideoMAEClassifier  — encoder + head for supervised fine-tuning.

Architecture (T=4 frames, temporal stride 2):
  Patch tokenization: 2×16×16 tubes → 2×14×14 = 392 tokens per clip.
  Encoder:  ViT (d=384/768, 12 layers, 6/12 heads, pre-norm).
  Decoder:  4 lightweight layers (d=192/384, 3/6 heads) for pre-training only.
  Masking:  tube masking — same 75% of spatial positions masked across both
            temporal steps → ~98 visible tokens for the encoder.

Position embedding: fixed 3D sinusoidal (no gradient).

Fine-tuning extensions (exp4a recipe):
  use_divided_st    — alternate spatial/temporal attention (TimeSformer DST style)
  use_perceiver_head — cross-attn from learned queries to full token set, then self-attn
  use_pair_aux      — direction binary head for SSv2 mirror class pairs (018↔019)
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_3d_sinusoidal_pos_embed(d_model: int, T: int, H: int, W: int) -> torch.Tensor:
    """
    Build a fixed 3D sinusoidal position embedding of shape (T*H*W, d_model).

    The d_model dimension is split into three equal parts (temporal, row, col).
    Any remainder from the split goes to the column dimension.

    Token ordering matches TubeEmbed: index = t*H*W + h*W + w.
    """
    d_t = d_model // 3
    d_h = d_model // 3
    d_w = d_model - d_t - d_h  # absorbs remainder when d_model not divisible by 3

    def _sin1d(n: int, d: int) -> torch.Tensor:
        """Sinusoidal embedding table: (n, d)."""
        if d == 0:
            return torch.zeros(n, 0)
        pos = torch.arange(n, dtype=torch.float).unsqueeze(1)  # (n, 1)
        i = torch.arange(0, d, 2, dtype=torch.float)  # even indices
        div = torch.exp(-i * (math.log(10000.0) / d))  # (d//2,)
        pe = torch.zeros(n, d)
        pe[:, 0::2] = torch.sin(pos * div)
        cos_cols = pe[:, 1::2]
        cos_cols[:] = torch.cos(pos * div[: cos_cols.shape[1]])
        return pe

    t_pe = _sin1d(T, d_t)  # (T, d_t)
    h_pe = _sin1d(H, d_h)  # (H, d_h)
    w_pe = _sin1d(W, d_w)  # (W, d_w)

    # Broadcast to full 3D grid (T, H, W, d_model)
    t_exp = t_pe.view(T, 1, 1, d_t).expand(T, H, W, d_t)
    h_exp = h_pe.view(1, H, 1, d_h).expand(T, H, W, d_h)
    w_exp = w_pe.view(1, 1, W, d_w).expand(T, H, W, d_w)

    pos_embed = torch.cat([t_exp, h_exp, w_exp], dim=-1)  # (T, H, W, d_model)
    return pos_embed.reshape(T * H * W, d_model)


class DropPath(nn.Module):
    """Stochastic depth: zero entire residual branches at random during training."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device).floor_().add_(keep).clamp_(max=1.0)
        return x * mask / keep


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------

class TubeEmbed(nn.Module):
    """
    Project spatio-temporal tubes to d_model vectors via 3-D convolution.

    Kernel and stride: (t_stride, patch_size, patch_size).
    Input  (B, T, C, H, W) → output (B, T_out*H_out*W_out, d_model).
    Token order: index = t * H_out * W_out + h * W_out + w.
    """

    def __init__(
        self, d_model: int = 384, patch_size: int = 16, t_stride: int = 2
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.t_stride = t_stride
        self.proj = nn.Conv3d(
            3, d_model,
            kernel_size=(t_stride, patch_size, patch_size),
            stride=(t_stride, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C, H, W)
        x = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        x = self.proj(x)               # (B, D, T_out, H_out, W_out)
        x = x.flatten(2).transpose(1, 2)  # (B, N, D)
        return x


class ViTBlock(nn.Module):
    """Transformer block with pre-LayerNorm, optional drop-path, and attention type.

    attn_type controls which tokens participate in each attention computation:
      "full"     — all N tokens attend to each other (standard joint space-time ViT)
      "spatial"  — tokens within each temporal step attend among themselves
                   (T independent groups of N_spatial tokens)
      "temporal" — tokens at the same spatial position attend across temporal steps
                   (N_spatial independent groups of T tokens)

    "spatial" and "temporal" together implement TimeSformer Divided Space-Time attention.
    Pretrained weights from full-attention models can warm-start spatial blocks directly.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        mlp_ratio: int = 4,
        attn_dropout: float = 0.0,
        drop_path: float = 0.0,
        attn_type: str = "full",
        T: int = 2,
        N_spatial: int = 196,
    ) -> None:
        super().__init__()
        self.attn_type = attn_type
        self.T = T
        self.N_spatial = N_spatial
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=attn_dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        dim_ff = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Linear(dim_ff, d_model),
        )
        self.dp = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, D = x.shape
        h = self.norm1(x)
        if self.attn_type == "spatial":
            # Each temporal step attends within its own N_spatial tokens.
            h = h.view(B * self.T, self.N_spatial, D)
            h, _ = self.attn(h, h, h, need_weights=False)
            h = h.reshape(B, N, D)
        elif self.attn_type == "temporal":
            # Each spatial position attends across T temporal steps.
            # Token layout: index = t * N_spatial + s → reshape (B, T, N_spatial, D).
            h = h.reshape(B, self.T, self.N_spatial, D)
            h = h.permute(0, 2, 1, 3).reshape(B * self.N_spatial, self.T, D)
            h, _ = self.attn(h, h, h, need_weights=False)
            h = h.reshape(B, self.N_spatial, self.T, D).permute(0, 2, 1, 3).reshape(B, N, D)
        else:  # "full"
            h, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.dp(h)
        x = x + self.dp(self.mlp(self.norm2(x)))
        return x


class VideoMAEEncoder(nn.Module):
    """ViT encoder: num_layers pre-norm transformer blocks + final LayerNorm.

    use_divided_st: when True, alternates spatial/temporal attention blocks
    (blocks 0,2,4,... are spatial; 1,3,5,... are temporal).
    Compatible with standard ViT pretrained weights as warm initialization —
    the QKV projection structure is identical; only the attention pattern differs.
    """

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 6,
        num_layers: int = 12,
        mlp_ratio: int = 4,
        drop_path_rate: float = 0.0,
        attn_dropout: float = 0.0,
        use_divided_st: bool = False,
        T: int = 2,
        N_spatial: int = 196,
    ) -> None:
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0.0, drop_path_rate, num_layers)]
        blocks = []
        for i in range(num_layers):
            attn_type = ("spatial" if i % 2 == 0 else "temporal") if use_divided_st else "full"
            blocks.append(ViTBlock(
                d_model, nhead, mlp_ratio, attn_dropout, dpr[i],
                attn_type=attn_type, T=T, N_spatial=N_spatial,
            ))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# Pre-training model
# ---------------------------------------------------------------------------

class VideoMAEPretrainer(nn.Module):
    """
    VideoMAE masked autoencoder for self-supervised pre-training.

    forward(x) applies tube masking, encodes visible tokens, reconstructs
    masked patches via a lightweight decoder, and returns the MSE loss on
    per-patch-normalised pixel values.

    After pre-training, save this model's state_dict. VideoMAEClassifier
    will load tube_embed + encoder weights from it.
    """

    def __init__(
        self,
        num_frames: int = 4,
        d_model: int = 384,
        nhead: int = 6,
        num_encoder_layers: int = 12,
        d_decoder: int = 192,
        num_decoder_layers: int = 4,
        mask_ratio: float = 0.75,
        patch_size: int = 16,
        t_stride: int = 2,
    ) -> None:
        super().__init__()

        self.mask_ratio = mask_ratio
        self.patch_size = patch_size
        self.t_stride = t_stride
        self.T_out = num_frames // t_stride   # 2
        self.H_out = 224 // patch_size        # 14
        self.W_out = 224 // patch_size        # 14
        self.N = self.T_out * self.H_out * self.W_out  # 392
        self.N_spatial = self.H_out * self.W_out        # 196

        # --- Encoder ---
        self.tube_embed = TubeEmbed(d_model, patch_size, t_stride)
        self.encoder = VideoMAEEncoder(d_model, nhead, num_encoder_layers)

        pos_embed = build_3d_sinusoidal_pos_embed(d_model, self.T_out, self.H_out, self.W_out)
        self.register_buffer("pos_embed", pos_embed)  # (N, d_model)

        # --- Decoder ---
        self.decoder_embed = nn.Linear(d_model, d_decoder, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_decoder))

        dec_pos_embed = build_3d_sinusoidal_pos_embed(d_decoder, self.T_out, self.H_out, self.W_out)
        self.register_buffer("dec_pos_embed", dec_pos_embed)  # (N, d_decoder)

        dec_nhead = max(1, d_decoder // 64)
        self.decoder_blocks = nn.ModuleList(
            [ViTBlock(d_decoder, nhead=dec_nhead, mlp_ratio=4) for _ in range(num_decoder_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_decoder)

        patch_pixels = t_stride * patch_size * patch_size * 3  # 1536
        self.decoder_pred = nn.Linear(d_decoder, patch_pixels, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.tube_embed.proj.weight, std=0.02)
        nn.init.zeros_(self.tube_embed.proj.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init attention output projections and FFN output paths → identity at start
        for block in list(self.encoder.blocks) + list(self.decoder_blocks):
            nn.init.zeros_(block.attn.out_proj.weight)
            nn.init.zeros_(block.mlp[-1].weight)  # last Linear in mlp Sequential

    def _tube_mask(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate tube masking indices (same spatial positions masked across all T_out steps).

        Returns:
            ids_keep : (n_keep * T_out,) — indices of visible tokens
            ids_mask : (n_mask * T_out,) — indices of masked tokens
        """
        n_keep = int(self.N_spatial * (1.0 - self.mask_ratio))
        ids_shuffle = torch.rand(self.N_spatial, device=device).argsort()
        ids_keep_sp = ids_shuffle[:n_keep]   # (n_keep,)
        ids_mask_sp = ids_shuffle[n_keep:]   # (N_spatial - n_keep,)

        # Token index for spatial s at temporal step t: t * N_spatial + s
        t_offsets = torch.arange(self.T_out, device=device) * self.N_spatial  # (T_out,)
        ids_keep = (ids_keep_sp.unsqueeze(1) + t_offsets.unsqueeze(0)).reshape(-1)
        ids_mask = (ids_mask_sp.unsqueeze(1) + t_offsets.unsqueeze(0)).reshape(-1)
        return ids_keep, ids_mask

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract tube patches from a video tensor in the same order as TubeEmbed.

        x : (B, T, C, H, W)
        Returns (B, N, patch_pixels) where patch_pixels = t_stride * C * p * p.
        """
        B, T, C, H, W = x.shape
        p, ts = self.patch_size, self.t_stride
        T_out = T // ts
        H_out = H // p
        W_out = W // p
        # (B, T_out, ts, C, H_out, p, W_out, p)
        x = x.reshape(B, T_out, ts, C, H_out, p, W_out, p)
        # Reorder to (B, T_out, H_out, W_out, ts, C, p, p) then flatten
        x = x.permute(0, 1, 4, 6, 2, 3, 5, 7).contiguous()
        x = x.reshape(B, T_out * H_out * W_out, ts * C * p * p)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, T, C, H, W) — normalised video frames
        Returns scalar MAE reconstruction loss.
        """
        B = x.shape[0]

        # Tokenise + add position embedding
        tokens = self.tube_embed(x)                       # (B, N, d_model)
        tokens = tokens + self.pos_embed.unsqueeze(0)     # broadcast over batch

        # Tube masking
        ids_keep, ids_mask = self._tube_mask(x.device)

        # Encode only visible tokens
        visible = tokens[:, ids_keep]                     # (B, n_vis, d_model)
        encoded = self.encoder(visible)                   # (B, n_vis, d_model)

        # Project to decoder dimension
        enc_dec = self.decoder_embed(encoded)             # (B, n_vis, d_dec)

        # Build full decoder input: encoder outputs at visible, mask tokens elsewhere
        dec_in = self.mask_token.expand(B, self.N, -1).clone()  # (B, N, d_dec)
        dec_in[:, ids_keep] = enc_dec.to(dec_in.dtype)

        # Add decoder position embedding
        dec_in = dec_in + self.dec_pos_embed.unsqueeze(0)

        # Decode all positions
        for blk in self.decoder_blocks:
            dec_in = blk(dec_in)
        dec_in = self.decoder_norm(dec_in)

        # Predict pixel values
        pred = self.decoder_pred(dec_in)                  # (B, N, patch_pixels)

        # Per-patch normalised reconstruction target
        target = self._patchify(x)                        # (B, N, patch_pixels)
        mean = target.mean(dim=-1, keepdim=True)
        std = target.std(dim=-1, keepdim=True).clamp(min=1e-6)
        target = (target - mean) / std

        # MSE only on masked patches
        loss = F.mse_loss(pred[:, ids_mask], target[:, ids_mask])
        return loss


# ---------------------------------------------------------------------------
# Perceiver classification head
# ---------------------------------------------------------------------------

class PerceiverHead(nn.Module):
    """Cross-attention from learned queries to full encoder token set, then self-attention.

    Implements the "full-token Perceiver" head from the exp4a recipe:
      1. Cross-attention: num_queries learned vectors attend to all 392 encoder tokens.
      2. Self-attention: num_layers ViTBlocks refine the query representations.
      3. Mean-pool queries → (B, d_model) feature vector.

    The classifier linear (self.head in VideoMAEClassifier) is applied afterward.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_queries: int = 8,
        num_layers: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, num_queries, d_model))
        self.cross_kv_norm = nn.LayerNorm(d_model)        # pre-norm on K/V
        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=0.0, batch_first=True
        )
        self.cross_q_norm = nn.LayerNorm(d_model)         # post-residual norm on queries
        self.self_blocks = nn.ModuleList(
            [ViTBlock(d_model, nhead) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens : (B, N, d_model) → pooled (B, d_model)"""
        B = tokens.shape[0]
        q = self.queries.expand(B, -1, -1)           # (B, Q, D)
        kv = self.cross_kv_norm(tokens)              # normalize K/V (pre-norm style)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        q = self.cross_q_norm(q + attn_out)          # residual + norm
        for block in self.self_blocks:
            q = block(q)
        return self.dropout(self.norm(q).mean(dim=1))  # (B, D)


# ---------------------------------------------------------------------------
# Fine-tuning model
# ---------------------------------------------------------------------------

class AttentionPool(nn.Module):
    """
    Single-query learned attention pooling over token sequence.

    Learns a scalar score per token, normalises with softmax, then returns
    the weighted sum.  For action anticipation the model can learn to weight
    later-frame / motion-rich tokens more heavily than early static ones.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.q = nn.Linear(d_model, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, d_model) → (B, d_model)
        w = torch.softmax(self.q(x), dim=1)  # (B, N, 1)
        return (w * x).sum(dim=1)            # (B, d_model)


class VideoMAEClassifier(nn.Module):
    """
    VideoMAE encoder + classification head for fine-tuning.

    Pooling options (mutually exclusive, in priority order):
      use_perceiver_head — PerceiverHead: cross-attn queries → self-attn → mean pool
      use_attn_pool      — lightweight single-query attention pooling
      default            — mean pooling over all tokens

    Attention mode:
      use_divided_st — alternate spatial/temporal attention in encoder (TimeSformer DST).
        Compatible with standard ViT pretrained weights: same QKV structure, different
        attention pattern.  Warm-starts all blocks from the pretrain checkpoint.

    Direction auxiliary loss:
      use_pair_aux — adds a binary head for SSv2 direction pairs ({18: right, 19: left}).
        After each training forward pass, pooled features are cached in self._last_pooled
        for the training loop to compute the aux cross-entropy loss.

    If pretrain_checkpoint is provided, loads tube_embed + encoder weights
    from a VideoMAEPretrainer checkpoint (strict=False, new heads are randomly init).
    """

    # SSv2 direction-sensitive pairs in the 33-class subset.
    # Key = class index, value = binary direction label within the pair.
    _PAIR_MAP: Dict[int, int] = {18: 0, 19: 1}

    def __init__(
        self,
        num_classes: int = 33,
        num_frames: int = 4,
        d_model: int = 384,
        nhead: int = 6,
        num_encoder_layers: int = 12,
        dropout_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        attn_dropout: float = 0.0,
        num_frozen_layers: int = 0,
        patch_size: int = 16,
        t_stride: int = 2,
        use_attn_pool: bool = False,
        use_divided_st: bool = False,
        use_perceiver_head: bool = False,
        num_perceiver_queries: int = 8,
        num_perceiver_layers: int = 4,
        use_pair_aux: bool = False,
        pretrain_checkpoint: Optional[str] = None,
    ) -> None:
        super().__init__()

        self.T_out = num_frames // t_stride
        self.H_out = 224 // patch_size
        self.W_out = 224 // patch_size
        self.N_spatial = self.H_out * self.W_out
        self.use_attn_pool = use_attn_pool
        self.use_perceiver_head = use_perceiver_head
        self._use_pair_aux = use_pair_aux

        self.tube_embed = TubeEmbed(d_model, patch_size, t_stride)
        self.encoder = VideoMAEEncoder(
            d_model, nhead, num_encoder_layers,
            drop_path_rate=drop_path_rate,
            attn_dropout=attn_dropout,
            use_divided_st=use_divided_st,
            T=self.T_out,
            N_spatial=self.N_spatial,
        )

        pos_embed = build_3d_sinusoidal_pos_embed(d_model, self.T_out, self.H_out, self.W_out)
        self.register_buffer("pos_embed", pos_embed)

        # --- Pooling head ---
        if use_perceiver_head:
            self.perceiver_head = PerceiverHead(
                d_model, nhead, num_perceiver_queries, num_perceiver_layers, dropout_rate
            )
        elif use_attn_pool:
            self.attn_pool = AttentionPool(d_model)

        self.dropout = nn.Dropout(dropout_rate)
        self.head = nn.Linear(d_model, num_classes)

        # --- Optional direction auxiliary head ---
        if use_pair_aux:
            self.direction_head = nn.Linear(d_model, 2)
        else:
            self.direction_head = None

        self._init_weights()

        if pretrain_checkpoint is not None:
            self._load_pretrain(pretrain_checkpoint)

        if num_frozen_layers > 0:
            self._freeze_layers(num_frozen_layers)

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.tube_embed.proj.weight, std=0.02)
        nn.init.zeros_(self.tube_embed.proj.bias)
        for m in self.encoder.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Zero-init attention out_proj and FFN output → identity residuals at init
        for block in self.encoder.blocks:
            nn.init.zeros_(block.attn.out_proj.weight)
            nn.init.zeros_(block.mlp[-1].weight)
        # Same zero-init for perceiver self-attention blocks
        if self.use_perceiver_head:
            for block in self.perceiver_head.self_blocks:
                nn.init.zeros_(block.attn.out_proj.weight)
                nn.init.zeros_(block.mlp[-1].weight)
            nn.init.zeros_(self.perceiver_head.cross_attn.out_proj.weight)
        if self.use_attn_pool:
            nn.init.trunc_normal_(self.attn_pool.q.weight, std=0.02)
        # Small classifier init → near-zero logits → uniform softmax at epoch 0
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        if self.direction_head is not None:
            nn.init.normal_(self.direction_head.weight, std=0.01)
            nn.init.zeros_(self.direction_head.bias)

    def _freeze_layers(self, num_frozen: int) -> None:
        for p in self.tube_embed.parameters():
            p.requires_grad_(False)
        for block in self.encoder.blocks[:num_frozen]:
            for p in block.parameters():
                p.requires_grad_(False)
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[VideoMAEClassifier] Froze tube_embed + {num_frozen} encoder blocks. "
              f"Trainable params: {n_trainable / 1e6:.2f}M")

    def _load_pretrain(self, checkpoint_path: str) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = ckpt["model_state_dict"]
        # Keep only tube_embed, encoder, and pos_embed keys.
        # Divided ST blocks have the same QKV structure as standard blocks, so keys match.
        encoder_state = {
            k: v for k, v in state.items()
            if k.startswith("tube_embed.") or k.startswith("encoder.") or k == "pos_embed"
        }
        missing, unexpected = self.load_state_dict(encoder_state, strict=False)
        print(
            f"[VideoMAEClassifier] Loaded {len(encoder_state)} tensors from {checkpoint_path}. "
            f"Missing: {len(missing)}, Unexpected: {len(unexpected)}."
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, C, H, W) → logits (B, num_classes)"""
        tokens = self.tube_embed(x)                    # (B, N, d_model)
        tokens = tokens + self.pos_embed.unsqueeze(0)
        tokens = self.encoder(tokens)                  # (B, N, d_model)

        if self.use_perceiver_head:
            pooled = self.perceiver_head(tokens)       # (B, d_model) — dropout inside
        elif self.use_attn_pool:
            pooled = self.dropout(self.attn_pool(tokens))
        else:
            pooled = self.dropout(tokens.mean(dim=1))

        # Cache pooled features so the training loop can compute the direction aux loss
        # without a second forward pass.  Only used when use_pair_aux=True.
        if self._use_pair_aux:
            self._last_pooled = pooled

        return self.head(pooled)
