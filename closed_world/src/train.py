"""
Train a video classifier on folders of frames.

Run from the ``src/`` directory (so ``configs/`` resolves)::

    python train.py
    python train.py experiment=cnn_lstm

Pick an **experiment** under ``configs/experiment/`` (each one selects a model and can
add more overrides). You can still override any key, e.g. ``model.pretrained=false``.

Training uses ``dataset.train_dir`` and ``split_train_val`` for an internal train/val
split; the dedicated ``dataset.val_dir`` is for ``evaluate.py`` only.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import hydra
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn

from dataset.video_dataset import VideoFrameDataset, collect_video_samples
from models.cnn_baseline import CNNBaseline
from models.cnn_lstm import CNNLSTM
from models.cnn_temporal_attn import CNNTemporalAttn
from models.diff_trans import DiffTransNet
from models.tsm_former import TSMFormer
from models.tsm_resnet import TSMResNet
from models.video_mae import VideoMAEClassifier
from utils import ConsistentVideoTransform, build_transforms, safe_save_checkpoint, set_seed, split_train_val

# SSv2 classes that are mirrors of each other under horizontal flip.
# 018 = Pulling something from left to right
# 019 = Pulling something from right to left
_SSV2_FLIP_LABEL_MAP: Dict[int, int] = {18: 19, 19: 18}


def _unwrap(model: nn.Module) -> nn.Module:
    """Strip DDP and torch.compile wrappers, return raw nn.Module."""
    m = model.module if isinstance(model, DDP) else model
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def _rescale_lr(
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scale: float,
) -> None:
    """Multiply all optimizer LRs and scheduler base_lrs by scale.

    Used when resuming with a different world_size than the checkpoint was saved with.
    """
    for pg in optimizer.param_groups:
        pg["lr"] *= scale
        if "initial_lr" in pg:
            pg["initial_lr"] *= scale

    def _rescale_sched(sched: torch.optim.lr_scheduler.LRScheduler) -> None:
        if hasattr(sched, "base_lrs"):
            sched.base_lrs = [lr * scale for lr in sched.base_lrs]
        if hasattr(sched, "_schedulers"):
            for s in sched._schedulers:
                _rescale_sched(s)

    if scheduler is not None:
        _rescale_sched(scheduler)


def build_model(cfg: DictConfig) -> nn.Module:
    """Create the model described by cfg.model.name."""
    name = cfg.model.name
    num_classes = cfg.model.num_classes
    pretrained = cfg.model.pretrained

    if name == "cnn_baseline":
        return CNNBaseline(num_classes=num_classes, pretrained=pretrained)
    if name == "cnn_lstm":
        hidden = cfg.model.get("lstm_hidden_size", 512)
        return CNNLSTM(
            num_classes=num_classes,
            pretrained=pretrained,
            lstm_hidden_size=int(hidden),
        )
    if name == "tsm_resnet":
        return TSMResNet(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            pretrained=pretrained,
            fold_div=int(cfg.model.get("fold_div", 8)),
            backbone=str(cfg.model.get("backbone", "resnet18")),
            use_tda=bool(cfg.model.get("use_tda", False)),
            dropout_rate=float(cfg.model.get("dropout_rate", 0.0)),
        )

    if name == "cnn_temporal_attn":
        return CNNTemporalAttn(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            pretrained=pretrained,
            backbone=str(cfg.model.get("backbone", "resnet18")),
            d_model=int(cfg.model.get("d_model", 512)),
            nhead=int(cfg.model.get("nhead", 8)),
            num_transformer_layers=int(cfg.model.get("num_transformer_layers", 2)),
            dim_feedforward=int(cfg.model.get("dim_feedforward", 1024)),
            dropout=float(cfg.model.get("dropout", 0.1)),
        )

    if name == "diff_trans":
        return DiffTransNet(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            pretrained=pretrained,
            d_model=int(cfg.model.get("d_model", 512)),
            nhead=int(cfg.model.get("nhead", 4)),
            num_transformer_layers=int(cfg.model.get("num_transformer_layers", 2)),
            dim_feedforward=int(cfg.model.get("dim_feedforward", 1024)),
            transformer_dropout=float(cfg.model.get("transformer_dropout", 0.1)),
            dropout_rate=float(cfg.model.get("dropout_rate", 0.0)),
        )

    if name == "tsm_former":
        return TSMFormer(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            pretrained=pretrained,
            fold_div=int(cfg.model.get("fold_div", 4)),
            d_model=int(cfg.model.get("d_model", 512)),
            nhead=int(cfg.model.get("nhead", 4)),
            num_transformer_layers=int(cfg.model.get("num_transformer_layers", 2)),
            dim_feedforward=int(cfg.model.get("dim_feedforward", 1024)),
            transformer_dropout=float(cfg.model.get("transformer_dropout", 0.1)),
            dropout_rate=float(cfg.model.get("dropout_rate", 0.0)),
        )

    if name == "video_mae":
        pretrain_ckpt = cfg.model.get("pretrain_checkpoint", None)
        return VideoMAEClassifier(
            num_classes=num_classes,
            num_frames=int(cfg.dataset.num_frames),
            d_model=int(cfg.model.get("d_model", 384)),
            nhead=int(cfg.model.get("nhead", 6)),
            num_encoder_layers=int(cfg.model.get("num_encoder_layers", 12)),
            dropout_rate=float(cfg.model.get("dropout_rate", 0.0)),
            drop_path_rate=float(cfg.model.get("drop_path_rate", 0.0)),
            attn_dropout=float(cfg.model.get("attn_dropout", 0.0)),
            num_frozen_layers=int(cfg.model.get("num_frozen_layers", 0)),
            use_attn_pool=bool(cfg.model.get("use_attn_pool", False)),
            use_divided_st=bool(cfg.model.get("use_divided_st", False)),
            use_perceiver_head=bool(cfg.model.get("use_perceiver_head", False)),
            num_perceiver_queries=int(cfg.model.get("num_perceiver_queries", 8)),
            num_perceiver_layers=int(cfg.model.get("num_perceiver_layers", 4)),
            use_pair_aux=bool(cfg.model.get("use_pair_aux", False)),
            pretrain_checkpoint=str(pretrain_ckpt) if pretrain_ckpt is not None else None,
        )

    raise ValueError(f"Unknown model.name: {name}")


def _build_layerwise_optimizer(cfg: DictConfig, model: VideoMAEClassifier) -> torch.optim.Optimizer:
    """AdamW with layer-wise LR decay and no weight-decay on 1-D params."""
    base_lr     = float(cfg.training.lr)
    wd          = float(cfg.training.get("weight_decay", 0.05))
    layer_decay = float(cfg.training.layer_decay)
    num_layers  = len(model.encoder.blocks)

    def _no_wd(name: str, param: torch.Tensor) -> bool:
        return param.ndim == 1 or name.endswith(".bias")

    param_groups: list = []
    seen: set = set()

    def _add(named_params, lr_scale: float) -> None:
        wd_p   = [p for n, p in named_params if p.requires_grad and not _no_wd(n, p) and id(p) not in seen]
        nowd_p = [p for n, p in named_params if p.requires_grad and     _no_wd(n, p) and id(p) not in seen]
        for p in wd_p + nowd_p:
            seen.add(id(p))
        if wd_p:
            param_groups.append({"params": wd_p,   "lr": base_lr * lr_scale, "weight_decay": wd})
        if nowd_p:
            param_groups.append({"params": nowd_p, "lr": base_lr * lr_scale, "weight_decay": 0.0})

    # Classification head, optional pooling heads, direction aux head: full LR
    _add([(n, p) for n, p in model.named_parameters()
          if n.startswith("head.") or n.startswith("attn_pool.")
          or n.startswith("perceiver_head.") or n.startswith("direction_head.")], 1.0)

    # Encoder final norm: decay^1
    _add([(n, p) for n, p in model.named_parameters()
          if n.startswith("encoder.norm.")], layer_decay)

    # Encoder blocks (last→first): block i gets decay^(num_layers - i)
    for i in range(num_layers - 1, -1, -1):
        scale = layer_decay ** (num_layers - i)
        _add([(n, p) for n, p in model.named_parameters()
              if n.startswith(f"encoder.blocks.{i}.")], scale)

    # Stem (tube_embed): decay^(num_layers + 1) — smallest LR
    _add([(n, p) for n, p in model.named_parameters()
          if n.startswith("tube_embed.")], layer_decay ** (num_layers + 1))

    # Catch-all for any remaining params
    remaining = [(n, p) for n, p in model.named_parameters() if id(p) not in seen and p.requires_grad]
    if remaining:
        _add(remaining, 1.0)

    return torch.optim.AdamW(param_groups, lr=base_lr, weight_decay=wd, betas=(0.9, 0.999))


def _build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer:
    if cfg.training.get("layer_decay") is not None and isinstance(model, VideoMAEClassifier):
        return _build_layerwise_optimizer(cfg, model)
    lr = float(cfg.training.lr)
    wd = float(cfg.training.get("weight_decay", 0.0))
    opt_name = str(cfg.training.get("optimizer", "adam")).lower()
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
    if opt_name == "adamw":
        # betas=(0.9, 0.999) for fine-tuning; weight_decay default 0.05 for ViT
        wd_eff = wd if wd > 0.0 else 0.05
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd_eff, betas=(0.9, 0.999))
    return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)


def _build_scheduler(
    cfg: DictConfig, optimizer: torch.optim.Optimizer
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    scheduler_name = cfg.training.get("scheduler")
    if not scheduler_name:
        return None
    total_epochs = int(cfg.training.epochs)
    warmup_epochs = int(cfg.training.get("warmup_epochs", 0))
    if str(scheduler_name).lower() == "cosine":
        cosine = CosineAnnealingLR(
            optimizer, T_max=max(1, total_epochs - warmup_epochs), eta_min=1e-6
        )
        if warmup_epochs > 0:
            warmup = LinearLR(
                optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
            )
            return SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
        return cosine
    raise ValueError(f"Unknown scheduler: {scheduler_name}")


AMP_DTYPE = torch.float16  # set from the config in main()


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    grad_clip: Optional[float] = None,
    aux_loss_weight: float = 0.0,
) -> Tuple[float, float]:
    """Returns (average loss, top-1 accuracy) on the training set for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    use_amp = scaler is not None
    raw = _unwrap(model)
    _has_aux = aux_loss_weight > 0 and getattr(raw, "direction_head", None) is not None

    for video_batch, labels in data_loader:
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=use_amp):
            logits = model(video_batch)
            loss = loss_fn(logits, labels)
            if _has_aux:
                # Direction auxiliary loss: binary classification within direction-sensitive pairs.
                # Only applies to samples whose class label is in _PAIR_MAP (classes 18 and 19).
                pooled = raw._last_pooled
                pair_mask = torch.tensor(
                    [l.item() in VideoMAEClassifier._PAIR_MAP for l in labels],
                    dtype=torch.bool, device=device,
                )
                if pair_mask.any():
                    dir_targets = torch.tensor(
                        [VideoMAEClassifier._PAIR_MAP[l.item()]
                         for l in labels if l.item() in VideoMAEClassifier._PAIR_MAP],
                        dtype=torch.long, device=device,
                    )
                    dir_logits = raw.direction_head(pooled[pair_mask])
                    loss = loss + aux_loss_weight * F.cross_entropy(dir_logits, dir_targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        running_loss += float(loss.item()) * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[float, float]:
    """Returns (average loss, top-1 accuracy) on the validation loader."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for video_batch, labels in data_loader:
        video_batch = video_batch.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=AMP_DTYPE, enabled=use_amp):
            logits = model(video_batch)
            loss = loss_fn(logits, labels)

        running_loss += float(loss.item()) * labels.size(0)
        predictions = logits.argmax(dim=1)
        correct += int((predictions == labels).sum().item())
        total += labels.size(0)

    average_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return average_loss, accuracy


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank       = int(os.environ.get("RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_dist    = world_size > 1

    if is_dist:
        dist.init_process_group(backend="nccl")

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = True
    else:
        device = torch.device("cpu")

    if rank == 0:
        print(OmegaConf.to_yaml(cfg))

    set_seed(int(cfg.dataset.seed))

    train_dir = Path(cfg.dataset.train_dir).resolve()
    all_samples = collect_video_samples(train_dir)

    max_samples = cfg.dataset.get("max_samples")
    if max_samples is not None:
        all_samples = all_samples[: int(max_samples)]

    use_external_val = bool(cfg.dataset.get("use_external_val", False))
    if use_external_val:
        # Train on ALL of train_dir; validate on the official val_dir.
        # This eliminates the inflated held-out metric (train holdout shares the same
        # distribution as training), gives 20-25% more training data, and makes the
        # per-epoch val accuracy a reliable predictor of test performance.
        train_samples = all_samples
        val_dir_path = Path(cfg.dataset.val_dir).resolve()
        val_samples = collect_video_samples(val_dir_path)
        val_root = val_dir_path
    else:
        train_samples, val_samples = split_train_val(
            all_samples,
            val_ratio=float(cfg.dataset.val_ratio),
            seed=int(cfg.dataset.seed),
        )
        val_root = train_dir

    # Sidecar mode: append val_dir samples to training so the model sees all
    # labelled data.  Requires use_external_val: true (val_dir must already be
    # loaded).  Val metric becomes inflated — use a fixed epoch count instead of
    # early stopping; checkpoint at SWA completion only.
    if bool(cfg.dataset.get("sidecar_use_val", False)):
        if not use_external_val:
            raise ValueError(
                "sidecar_use_val requires use_external_val: true so that val_dir "
                "is already resolved.  Set both flags together."
            )
        train_samples = train_samples + val_samples
        # Keep val_samples / val_root as-is so loss curves remain visible
        # (metric will be inflated; treat it as a training sanity check only).

    # Match normalization to pretrained flag (ImageNet stats when using pretrained weights).
    use_imagenet_norm = bool(cfg.model.pretrained)
    use_random_crop = bool(cfg.dataset.get("use_random_crop", False))
    use_color_jitter = bool(cfg.dataset.get("use_color_jitter", False))
    use_label_aware_flip = bool(cfg.dataset.get("use_label_aware_flip", False))
    include_hflip = not use_label_aware_flip
    use_rand_augment = bool(cfg.dataset.get("use_rand_augment", False))
    rand_augment_n = int(cfg.dataset.get("rand_augment_n", 2))
    rand_augment_m = int(cfg.dataset.get("rand_augment_m", 9))
    use_random_erasing = bool(cfg.dataset.get("use_random_erasing", False))
    random_erasing_p = float(cfg.dataset.get("random_erasing_p", 0.25))

    # Use clip-level ConsistentVideoTransform whenever any clip-consistent augmentation
    # is active (random crop, rand augment, or random erasing). Per-frame independent
    # transforms would break temporal coherence.
    need_clip_transform = use_random_crop or use_rand_augment or use_random_erasing
    if need_clip_transform:
        train_video_transform: Optional[ConsistentVideoTransform] = ConsistentVideoTransform(
            is_training=True,
            image_size=224,
            use_random_crop=use_random_crop,
            use_color_jitter=use_color_jitter,
            use_imagenet_norm=use_imagenet_norm,
            use_rand_augment=use_rand_augment,
            rand_augment_n=rand_augment_n,
            rand_augment_m=rand_augment_m,
            use_random_erasing=use_random_erasing,
            random_erasing_p=random_erasing_p,
        )
        train_frame_transform = None
    else:
        train_video_transform = None
        train_frame_transform = build_transforms(
            is_training=True,
            use_imagenet_norm=use_imagenet_norm,
            use_random_crop=False,
            use_color_jitter=use_color_jitter,
            include_hflip=include_hflip,
        )

    eval_transform = build_transforms(
        is_training=False, use_imagenet_norm=use_imagenet_norm
    )

    flip_label_map = _SSV2_FLIP_LABEL_MAP if use_label_aware_flip else None

    train_dataset = VideoFrameDataset(
        root_dir=train_dir,
        num_frames=int(cfg.dataset.num_frames),
        transform=train_frame_transform,
        sample_list=train_samples,
        flip_label_map=flip_label_map,
        video_transform=train_video_transform,
    )
    val_dataset = VideoFrameDataset(
        root_dir=val_root,
        num_frames=int(cfg.dataset.num_frames),
        transform=eval_transform,
        sample_list=val_samples,
    )

    num_workers = int(cfg.training.num_workers)
    pin_memory = device.type == "cuda"
    persistent = bool(cfg.training.get("persistent_workers", False)) and num_workers > 0
    prefetch = int(cfg.training.get("prefetch_factor", 2)) if num_workers > 0 else None

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_dist else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(cfg.training.batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )

    # Compute checkpoint paths early so we know whether we're resuming before
    # building the model (needed for the pretrain-checkpoint skip below).
    checkpoint_path = Path(cfg.training.checkpoint_path).resolve()
    resume_checkpoint_path = checkpoint_path.with_name(checkpoint_path.stem + "_resume.pt")
    # training.resume_dir: keep the large resume state (model + optimizer + SWA) elsewhere,
    # e.g. on a local disk, when the checkpoint folder has a small quota.
    if cfg.training.get("resume_dir"):
        resume_checkpoint_path = Path(str(cfg.training.resume_dir)) / resume_checkpoint_path.name
        resume_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    _will_resume = bool(cfg.training.get("resume", False)) and resume_checkpoint_path.exists()

    # When resuming, the full model state (including encoder weights) comes from
    # the resume checkpoint.  The pretrain_checkpoint in the experiment config is
    # not needed and may no longer exist.  Set it to null before build_model so
    # VideoMAEClassifier skips its _load_pretrain() call.
    if _will_resume and cfg.model.get("pretrain_checkpoint") is not None:
        with open_dict(cfg):
            cfg.model.pretrain_checkpoint = None

    model = build_model(cfg).to(device)

    if cfg.training.get("compile", False):
        print("Compiling model with torch.compile (first batch will be slow)...")
        model = torch.compile(model)

    if is_dist:
        model = DDP(model, device_ids=[local_rank])

    # All ranks announce themselves so every node's tmux session shows it's alive.
    print(f"[rank {rank}/{world_size}] ready on {device}", flush=True)

    raw_model = _unwrap(model)

    use_amp = bool(cfg.training.get("use_amp", False)) and device.type == "cuda"
    # training.amp_dtype: "float16" (default, the original recipe) or "bfloat16".
    # bf16 has the range of fp32, so it needs no loss scaling and does not overflow to NaN.
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if str(cfg.training.get("amp_dtype", "float16")) == "bfloat16" else torch.float16
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda", enabled=AMP_DTYPE == torch.float16) if use_amp else None
    )
    grad_clip_val = cfg.training.get("grad_clip")
    grad_clip: Optional[float] = float(grad_clip_val) if grad_clip_val is not None else None

    label_smoothing = float(cfg.training.get("label_smoothing", 0.0))

    # Weighted cross-entropy to counter class imbalance (optional).
    if cfg.dataset.get("use_class_weights", False):
        label_counts: Counter = Counter(lbl for _, lbl in train_samples)
        n_classes = int(cfg.model.num_classes)
        total_samples = sum(label_counts.values())
        # Weight = 0 for absent classes: a nonzero fallback (e.g. max(...,1)) would assign
        # an enormous weight to missing classes, inflating the label_smoothing term
        # sum_c(w_c * log_softmax_c) catastrophically and poisoning gradient direction.
        weights = torch.tensor(
            [total_samples / (n_classes * label_counts[i]) if label_counts.get(i, 0) > 0 else 0.0
             for i in range(n_classes)],
            dtype=torch.float,
        )
        loss_fn: nn.Module = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=label_smoothing)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    optimizer = _build_optimizer(cfg, raw_model)
    scheduler = _build_scheduler(cfg, optimizer)

    best_val_accuracy = 0.0
    start_epoch = 0

    # Checkpoint protection: if an existing best checkpoint is present and we are
    # NOT resuming, initialise best_val_accuracy from it so a fresh run cannot
    # silently overwrite a better checkpoint.
    if not cfg.training.get("resume", False) and checkpoint_path.exists():
        try:
            existing_ckpt = torch.load(checkpoint_path, map_location="cpu")
            existing_acc = float(existing_ckpt.get("val_accuracy", 0.0))
            if existing_acc > 0.0:
                best_val_accuracy = existing_acc
                print(
                    f"  Checkpoint protection: existing checkpoint has val_acc={existing_acc:.4f}. "
                    f"Will only overwrite when beaten."
                )
        except Exception as exc:
            print(f"  Could not read existing checkpoint val_accuracy ({exc}); starting unprotected.")

    if cfg.training.get("resume", False) and resume_checkpoint_path.exists():
        print(f"Resuming training from {resume_checkpoint_path} ...")
        resume_ckpt = torch.load(resume_checkpoint_path, map_location=device)
        raw_model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
        saved_world_size = int(resume_ckpt.get("world_size", world_size))
        if saved_world_size != world_size:
            scale = world_size / saved_world_size
            _rescale_lr(optimizer, scheduler, scale)
            print(f"  LR rescaled by {scale:.3f}× (world_size {saved_world_size} → {world_size})")
        start_epoch = int(resume_ckpt["epoch"])
        best_val_accuracy = float(resume_ckpt["best_val_accuracy"])
        print(f"  Resumed at epoch {start_epoch}, best val acc so far: {best_val_accuracy:.4f}")

    aux_loss_weight = float(cfg.training.get("aux_loss_weight", 0.0))

    use_swa = bool(cfg.training.get("use_swa", False))
    swa_start_epoch = int(float(cfg.training.get("swa_start_fraction", 0.75)) * int(cfg.training.epochs))
    swa_lr = float(cfg.training.get("swa_lr", 0.0005))
    swa_epochs_run = 0
    if use_swa:
        swa_model = AveragedModel(raw_model)
        swa_scheduler = SWALR(optimizer, swa_lr=swa_lr, anneal_epochs=5)

    for epoch in range(start_epoch, int(cfg.training.epochs)):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer, device,
            scaler=scaler, grad_clip=grad_clip, aux_loss_weight=aux_loss_weight,
        )

        # Aggregate train metrics so the printed values reflect the full dataset.
        if is_dist:
            train_stats = torch.tensor(
                [train_loss, train_acc], device=device, dtype=torch.float64
            )
            dist.all_reduce(train_stats, op=dist.ReduceOp.AVG)
            train_loss, train_acc = float(train_stats[0]), float(train_stats[1])

        val_loss, val_acc = 0.0, 0.0
        if rank == 0:
            val_loss, val_acc = evaluate_epoch(
                model, val_loader, loss_fn, device, use_amp=use_amp
            )
        if is_dist:
            dist.barrier()

        if rank == 0:
            print(
                f"Epoch {epoch + 1}/{cfg.training.epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.4f}"
            )

        if use_swa and epoch >= swa_start_epoch:
            swa_model.update_parameters(raw_model)
            swa_epochs_run += 1
            swa_scheduler.step()
        elif scheduler is not None:
            scheduler.step()

        if rank == 0:
            if val_acc > best_val_accuracy:
                best_val_accuracy = val_acc
                payload: Dict[str, Any] = {
                    "model_state_dict": raw_model.state_dict(),
                    "model_name": cfg.model.name,
                    "num_classes": int(cfg.model.num_classes),
                    "pretrained": bool(cfg.model.pretrained),
                    "num_frames": int(cfg.dataset.num_frames),
                    "val_accuracy": val_acc,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                }
                if cfg.model.name == "cnn_lstm":
                    payload["lstm_hidden_size"] = int(
                        cfg.model.get("lstm_hidden_size", 512)
                    )
                safe_save_checkpoint(payload, checkpoint_path)
                print(
                    f"  Saved new best model to {checkpoint_path} (val acc={val_acc:.4f})"
                )

            # Save full training state for resume (overwrites every epoch).
            resume_payload: Dict[str, Any] = {
                "epoch": epoch + 1,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_accuracy": best_val_accuracy,
                "world_size": world_size,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            if scheduler is not None:
                resume_payload["scheduler_state_dict"] = scheduler.state_dict()
            if scaler is not None:
                resume_payload["scaler_state_dict"] = scaler.state_dict()
            safe_save_checkpoint(resume_payload, resume_checkpoint_path)

    if use_swa and swa_epochs_run > 0 and rank == 0:
        print(f"Updating BatchNorm statistics for SWA model ({swa_epochs_run} epochs averaged)...")
        update_bn(train_loader, swa_model, device=device)
        _, swa_val_acc = evaluate_epoch(swa_model, val_loader, loss_fn, device, use_amp=use_amp)
        print(f"SWA val accuracy: {swa_val_acc:.4f} (best checkpoint so far: {best_val_accuracy:.4f})")
        if swa_val_acc > best_val_accuracy:
            best_val_accuracy = swa_val_acc
            payload: Dict[str, Any] = {
                "model_state_dict": swa_model.module.state_dict(),
                "model_name": cfg.model.name,
                "num_classes": int(cfg.model.num_classes),
                "pretrained": bool(cfg.model.pretrained),
                "num_frames": int(cfg.dataset.num_frames),
                "val_accuracy": swa_val_acc,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            if cfg.model.name == "cnn_lstm":
                payload["lstm_hidden_size"] = int(cfg.model.get("lstm_hidden_size", 512))
            safe_save_checkpoint(payload, checkpoint_path)
            print(f"  SWA model saved to {checkpoint_path} (val acc={swa_val_acc:.4f})")

    if rank == 0:
        print(f"Done. Best validation accuracy: {best_val_accuracy:.4f}")
        # Clean up the resume checkpoint — training is complete, no need to keep it.
        # Freeing ~1.4 GB per completed job avoids disk-quota creep.
        if resume_checkpoint_path.exists():
            try:
                resume_checkpoint_path.unlink()
                print(f"  Deleted resume checkpoint: {resume_checkpoint_path.name}")
            except OSError as exc:
                print(f"  Could not delete resume checkpoint: {exc}")

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
