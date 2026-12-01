"""
Self-supervised VideoMAE pre-training (masked autoencoder, no labels).

Run from the ``src/`` directory::

    python pretrain.py experiment=video_mae_pretrain

Multi-node DDP::

    torchrun --nnodes=N --nproc_per_node=1 --node_rank=K \\
             --rdzv_id=42 --rdzv_backend=c10d --rdzv_endpoint=MASTER_IP:29500 \\
             pretrain.py experiment=video_mae_pretrain training.lr=<base_lr * N>

Saves a checkpoint containing the full VideoMAEPretrainer state_dict to
``training.checkpoint_path``.  VideoMAEClassifier will load the encoder
weights (tube_embed + encoder) from this checkpoint for fine-tuning.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import hydra
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, DistributedSampler

from dataset.video_dataset import (
    VideoFrameDataset,
    collect_unlabeled_video_samples,
    collect_video_samples,
)
from models.video_mae import VideoMAEPretrainer
from utils import ConsistentVideoTransform, safe_save_checkpoint, set_seed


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


def _build_pretrain_model(cfg: DictConfig) -> VideoMAEPretrainer:
    return VideoMAEPretrainer(
        num_frames=int(cfg.dataset.num_frames),
        d_model=int(cfg.model.get("d_model", 384)),
        nhead=int(cfg.model.get("nhead", 6)),
        num_encoder_layers=int(cfg.model.get("num_encoder_layers", 12)),
        d_decoder=int(cfg.model.get("d_decoder", 192)),
        num_decoder_layers=int(cfg.model.get("num_decoder_layers", 4)),
        mask_ratio=float(cfg.model.get("mask_ratio", 0.75)),
    )


def _build_optimizer(cfg: DictConfig, model: nn.Module) -> torch.optim.Optimizer:
    lr = float(cfg.training.lr)
    wd = float(cfg.training.get("weight_decay", 0.05))
    opt_name = str(cfg.training.get("optimizer", "adamw")).lower()
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    # sgd fallback
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)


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
                optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
            )
            return SequentialLR(
                optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
            )
        return cosine
    raise ValueError(f"Unknown scheduler: {scheduler_name}")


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
    else:
        device = torch.device("cpu")

    if rank == 0:
        print(OmegaConf.to_yaml(cfg))

    set_seed(int(cfg.dataset.seed))

    checkpoint_path = Path(cfg.training.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    resume_path = checkpoint_path.with_stem(checkpoint_path.stem + "_resume")

    # ----- Model -----
    model = _build_pretrain_model(cfg).to(device)

    if bool(cfg.training.get("compile", False)) and device.type == "cuda":
        model = torch.compile(model)

    resume = bool(cfg.training.get("resume", False))

    if is_dist:
        model = DDP(model, device_ids=[local_rank])

    # All ranks print their identity so the user can confirm every node is alive.
    print(f"[rank {rank}/{world_size}] ready on {device}", flush=True)
    if rank == 0:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"VideoMAEPretrainer parameters: {n_params / 1e6:.1f}M")

    # ----- Dataset (labels ignored) -----
    use_imagenet_norm = not bool(cfg.model.get("pretrained", False))
    video_transform = ConsistentVideoTransform(
        is_training=True,
        image_size=224,
        use_random_crop=bool(cfg.dataset.get("use_random_crop", True)),
        use_color_jitter=bool(cfg.dataset.get("use_color_jitter", True)),
        use_imagenet_norm=use_imagenet_norm,
    )

    all_samples = collect_video_samples(Path(cfg.dataset.train_dir))
    n_train = len(all_samples)
    if bool(cfg.dataset.get("pretrain_use_val", False)):
        all_samples = all_samples + collect_video_samples(Path(cfg.dataset.val_dir))
    n_with_val = len(all_samples)
    if bool(cfg.dataset.get("pretrain_use_test", False)):
        all_samples = all_samples + collect_unlabeled_video_samples(Path(cfg.dataset.test_dir))
    n_with_test = len(all_samples)
    if rank == 0:
        print(
            f"Pre-train samples: train={n_train}, +val={n_with_val - n_train}, "
            f"+test={n_with_test - n_with_val}, total={n_with_test}"
        )
    dataset = VideoFrameDataset(
        root_dir=cfg.dataset.train_dir,
        num_frames=int(cfg.dataset.num_frames),
        video_transform=video_transform,
        sample_list=all_samples,
        flip_label_map=None,  # no label-aware flip during pre-training
    )

    num_workers = int(cfg.training.get("num_workers", 4))
    pin_memory = device.type == "cuda"
    persistent = bool(cfg.training.get("persistent_workers", False)) and num_workers > 0
    prefetch = int(cfg.training.get("prefetch_factor", 2)) if num_workers > 0 else None

    train_sampler = DistributedSampler(dataset, shuffle=True) if is_dist else None
    loader_kwargs: dict = dict(
        batch_size=int(cfg.training.batch_size),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )
    if prefetch is not None:
        loader_kwargs["prefetch_factor"] = prefetch

    loader = DataLoader(dataset, **loader_kwargs)
    if rank == 0:
        print(f"Pre-training dataset: {len(dataset)} videos, {len(loader)} batches/epoch")

    # ----- Optimizer + Scheduler -----
    optimizer = _build_optimizer(cfg, _unwrap(model))
    scheduler = _build_scheduler(cfg, optimizer)

    # ----- AMP -----
    use_amp = bool(cfg.training.get("use_amp", False)) and device.type == "cuda"
    scaler: Optional[torch.amp.GradScaler] = (
        torch.amp.GradScaler("cuda") if use_amp else None
    )

    grad_clip_val = cfg.training.get("grad_clip", None)
    grad_clip: Optional[float] = float(grad_clip_val) if grad_clip_val is not None else None

    total_epochs = int(cfg.training.epochs)

    # ----- Checkpoint protection -----
    # If an existing checkpoint is present and we are NOT resuming, initialise
    # best_loss from it so a fresh run cannot overwrite a better checkpoint.
    # (Broadcast to all ranks so the condition stays consistent in DDP.)
    best_loss = float("inf")
    if not resume and checkpoint_path.exists():
        try:
            existing_ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if "loss" in existing_ckpt:
                best_loss = float(existing_ckpt["loss"])
                if rank == 0:
                    print(f"  Checkpoint protection: existing checkpoint has loss={best_loss:.4f}. "
                          f"Will only overwrite when beaten.")
        except Exception as exc:
            if rank == 0:
                print(f"  Could not read existing checkpoint loss ({exc}); starting unprotected.")

    if is_dist:
        bl_tensor = torch.tensor([best_loss], dtype=torch.float64, device=device)
        dist.broadcast(bl_tensor, src=0)
        best_loss = float(bl_tensor[0])

    # ----- Resume -----
    start_epoch = 0
    if resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        _unwrap(model).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_loss = float(ckpt.get("loss", float("inf")))
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        saved_world_size = int(ckpt.get("world_size", world_size))
        if saved_world_size != world_size:
            scale = world_size / saved_world_size
            _rescale_lr(optimizer, scheduler, scale)
            if rank == 0:
                print(f"  LR rescaled by {scale:.3f}× (world_size {saved_world_size} → {world_size})")
        if rank == 0:
            print(f"Resumed pre-training from epoch {start_epoch}, best loss {best_loss:.4f}")

    # ----- Training loop -----
    for epoch in range(start_epoch, total_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        total = 0

        for video_batch, _ in loader:  # labels discarded
            video_batch = video_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(video_batch)

            if scaler is not None:
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            running_loss += float(loss.item()) * video_batch.shape[0]
            total += video_batch.shape[0]

        if scheduler is not None:
            scheduler.step()

        # Aggregate loss across all ranks so the printed value reflects the
        # full dataset, not just rank 0's shard.
        if is_dist:
            loss_tensor = torch.tensor(
                [running_loss, float(total)], device=device, dtype=torch.float64
            )
            dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
            running_loss, total = float(loss_tensor[0]), int(loss_tensor[1])

        epoch_loss = running_loss / max(total, 1)
        current_lr = optimizer.param_groups[0]["lr"]
        if rank == 0:
            print(f"Epoch {epoch + 1}/{total_epochs}  loss={epoch_loss:.4f}  lr={current_lr:.2e}")

        # Save best checkpoint (by lowest reconstruction loss)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            if rank == 0:
                safe_save_checkpoint({
                    "model_state_dict": _unwrap(model).state_dict(),
                    "epoch": epoch + 1,
                    "loss": best_loss,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                }, checkpoint_path)
                resume_payload = {
                    "model_state_dict": _unwrap(model).state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "loss": best_loss,
                    "world_size": world_size,
                    "config": OmegaConf.to_container(cfg, resolve=True),
                }
                if scheduler is not None:
                    resume_payload["scheduler_state_dict"] = scheduler.state_dict()
                if scaler is not None:
                    resume_payload["scaler_state_dict"] = scaler.state_dict()
                safe_save_checkpoint(resume_payload, resume_path)
                print(f"  Saved checkpoint (loss={best_loss:.4f}) → {checkpoint_path}")

        # Save resume checkpoint periodically (even when loss did not improve)
        save_every = int(cfg.training.get("save_every", 20))
        if rank == 0 and (epoch + 1) % save_every == 0:
            resume_payload = {
                "model_state_dict": _unwrap(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epoch": epoch + 1,
                "loss": best_loss,
                "world_size": world_size,
                "config": OmegaConf.to_container(cfg, resolve=True),
            }
            if scheduler is not None:
                resume_payload["scheduler_state_dict"] = scheduler.state_dict()
            if scaler is not None:
                resume_payload["scaler_state_dict"] = scaler.state_dict()
            safe_save_checkpoint(resume_payload, resume_path)

    if rank == 0:
        print(f"\nPre-training complete.  Best reconstruction loss: {best_loss:.4f}")
        print(f"Encoder weights saved to: {checkpoint_path}")
        print("Next step: run  python train.py experiment=video_mae_finetune")
        # Clean up the resume checkpoint — pretraining is complete.
        if resume_path.exists():
            try:
                resume_path.unlink()
                print(f"  Deleted resume checkpoint: {resume_path.name}")
            except OSError as exc:
                print(f"  Could not delete resume checkpoint: {exc}")

    if is_dist:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
