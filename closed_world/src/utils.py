"""
Small helpers: reproducibility, image transforms, and metric computation.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image

# SSv2 class pairs that are mirrors under horizontal flip.
# 018 = Pulling something from left to right
# 019 = Pulling something from right to left
SSV2_FLIP_PAIRS: List[Tuple[int, int]] = [(18, 19)]


def set_seed(seed: int) -> None:
    """Make runs reproducible (as far as CUDA allows)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(
    image_size: int = 224,
    is_training: bool = True,
    use_imagenet_norm: bool = True,
    use_random_crop: bool = False,
    use_color_jitter: bool = False,
    include_hflip: bool = True,
) -> transforms.Compose:
    """
    Standard torchvision pipeline for single RGB frames.

    use_imagenet_norm:
        True  -> mean/std from ImageNet (usual when pretrained=True)
        False -> still scale to [0,1]; you can swap norms if you prefer
    use_random_crop:
        True  -> RandomResizedCrop instead of plain Resize (better generalization)
    use_color_jitter:
        True  -> add ColorJitter (brightness/contrast/saturation/hue)
    include_hflip:
        False -> omit RandomHorizontalFlip; use when label-aware flip is handled
                 at the dataset level to avoid double-flipping.
    """
    if use_imagenet_norm:
        normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
    else:
        normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])

    if is_training:
        t: list = []
        if use_random_crop:
            t.append(transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)))
        else:
            t.append(transforms.Resize((image_size, image_size)))
        if include_hflip:
            t.append(transforms.RandomHorizontalFlip())
        if use_color_jitter:
            t.append(
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
                )
            )
        t.extend([transforms.ToTensor(), normalize])
        return transforms.Compose(t)

    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )


class ConsistentVideoTransform:
    """Clip-level transform: all random parameters are sampled once and applied to every frame.

    Unlike a per-frame Compose pipeline, RandomResizedCrop, ColorJitter, RandAugment, and
    RandomErasing share the same parameters across all T frames in a clip, so temporal
    differences are genuine motion signals rather than spatial/lighting noise.

    Args:
        is_training: If False, applies deterministic resize + ToTensor + Normalize.
        image_size: Target spatial size (square).
        use_random_crop: If True, apply RandomResizedCrop (scale 0.7–1.0); else Resize.
        use_color_jitter: If True, apply identical ColorJitter to all frames.
        use_imagenet_norm: ImageNet mean/std when True, 0.5 otherwise.
        use_rand_augment: If True, apply RandAugment with the same policy to all frames.
        rand_augment_n: Number of operations for RandAugment (num_ops).
        rand_augment_m: Magnitude for RandAugment.
        use_random_erasing: If True, randomly erase the same region across all frames.
        random_erasing_p: Probability of applying random erasing.
    """

    def __init__(
        self,
        is_training: bool,
        image_size: int = 224,
        use_random_crop: bool = False,
        use_color_jitter: bool = False,
        use_imagenet_norm: bool = True,
        use_rand_augment: bool = False,
        rand_augment_n: int = 2,
        rand_augment_m: int = 9,
        use_random_erasing: bool = False,
        random_erasing_p: float = 0.25,
    ) -> None:
        self.is_training = is_training
        self.image_size = image_size
        self.use_random_crop = use_random_crop
        self.use_color_jitter = use_color_jitter
        self.use_rand_augment = use_rand_augment
        self.use_random_erasing = use_random_erasing
        self.random_erasing_p = random_erasing_p

        if use_imagenet_norm:
            self.mean = [0.485, 0.456, 0.406]
            self.std = [0.229, 0.224, 0.225]
        else:
            self.mean = [0.5, 0.5, 0.5]
            self.std = [0.5, 0.5, 0.5]

        if use_color_jitter:
            # Store a ColorJitter to reuse its processed brightness/contrast/... ranges.
            self._jitter = transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            )

        if use_rand_augment:
            # RandAugment instance — we apply it with a shared seed for clip consistency.
            self._ra = transforms.RandAugment(num_ops=rand_augment_n, magnitude=rand_augment_m)

    def __call__(self, pil_frames: List[Image.Image]) -> torch.Tensor:
        """
        Args:
            pil_frames: List of T PIL images (flip already applied if needed).
        Returns:
            Tensor (T, C, H, W).
        """
        if not self.is_training:
            tensors = []
            for img in pil_frames:
                img = TF.resize(img, [self.image_size, self.image_size])
                t = TF.to_tensor(img)
                t = TF.normalize(t, self.mean, self.std)
                tensors.append(t)
            return torch.stack(tensors, dim=0)

        # Sample augmentation parameters once for the whole clip.
        if self.use_random_crop:
            crop_i, crop_j, crop_h, crop_w = transforms.RandomResizedCrop.get_params(
                pil_frames[0], scale=(0.7, 1.0), ratio=(3 / 4, 4 / 3)
            )

        if self.use_color_jitter:
            fn_idx, b_factor, c_factor, s_factor, h_factor = transforms.ColorJitter.get_params(
                self._jitter.brightness,
                self._jitter.contrast,
                self._jitter.saturation,
                self._jitter.hue,
            )

        # Sample a single seed for clip-consistent RandAugment.
        if self.use_rand_augment:
            ra_seed = random.randint(0, 2 ** 31 - 1)

        tensors = []
        for img in pil_frames:
            if self.use_random_crop:
                img = TF.resized_crop(
                    img, crop_i, crop_j, crop_h, crop_w, [self.image_size, self.image_size]
                )
            else:
                img = TF.resize(img, [self.image_size, self.image_size])

            if self.use_color_jitter:
                for fn_id in fn_idx.tolist():
                    if fn_id == 0 and b_factor is not None:
                        img = TF.adjust_brightness(img, b_factor)
                    elif fn_id == 1 and c_factor is not None:
                        img = TF.adjust_contrast(img, c_factor)
                    elif fn_id == 2 and s_factor is not None:
                        img = TF.adjust_saturation(img, s_factor)
                    elif fn_id == 3 and h_factor is not None:
                        img = TF.adjust_hue(img, h_factor)

            if self.use_rand_augment:
                # Re-seed before each frame so every frame gets the same operations.
                # Setting both random and torch seeds covers all RNG paths in torchvision.
                random.seed(ra_seed)
                torch.manual_seed(ra_seed)
                img = self._ra(img)

            t = TF.to_tensor(img)
            t = TF.normalize(t, self.mean, self.std)
            tensors.append(t)

        result = torch.stack(tensors, dim=0)  # (T, C, H, W)

        # RandomErasing: sample the erase region once and apply identically to all frames.
        if self.use_random_erasing and random.random() < self.random_erasing_p:
            _, H, W = result.shape[-3], result.shape[-2], result.shape[-1]
            area = H * W
            # Try up to 10 times to find a valid erase box.
            for _ in range(10):
                erase_area = area * random.uniform(0.02, 0.33)
                aspect = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
                erase_h = int(round(math.sqrt(erase_area * aspect)))
                erase_w = int(round(math.sqrt(erase_area / aspect)))
                if 0 < erase_h <= H and 0 < erase_w <= W:
                    top = random.randint(0, H - erase_h)
                    left = random.randint(0, W - erase_w)
                    result[:, :, top:top + erase_h, left:left + erase_w] = 0.0
                    break

        return result


@torch.no_grad()
def accuracy_topk(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: Tuple[int, ...] = (1, 5),
) -> Tuple[torch.Tensor, ...]:
    """
    Compute top-k correctness for each k in topk.

    logits: (batch_size, num_classes)
    targets: (batch_size,) integer class indices
    Returns a tuple of tensors, each shape (1,) with accuracy in [0, 1].
    """
    max_k = max(topk)
    batch_size = targets.size(0)

    # (batch_size, max_k) indices of top predictions
    _, predictions = logits.topk(max_k, dim=1, largest=True, sorted=True)
    predictions = predictions.t()  # (max_k, batch_size)
    correct = predictions.eq(targets.view(1, -1).expand_as(predictions))

    accuracies = []
    for k in topk:
        # Any hit in the top-k row slice counts
        accuracies.append(correct[:k].reshape(-1).float().sum() / batch_size)
    return tuple(accuracies)


def build_tta_transforms(use_imagenet_norm: bool = True, resize: int = 256) -> transforms.Compose:
    """Resize to 256 without cropping; tta_predict handles the spatial crops."""
    if use_imagenet_norm:
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    else:
        normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    return transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.ToTensor(),
        normalize,
    ])


def tta_predict(
    model: nn.Module,
    video_batch: torch.Tensor,
    crop_size: int = 224,
    flip_pairs: Optional[List[Tuple[int, int]]] = None,
) -> torch.Tensor:
    """5-crop × H-flip TTA (10 views). Returns averaged softmax probabilities (B, C).

    Crops: center + 4 corners (not 3-diagonal) from a square input (H = W >= crop_size,
    typically 256).  Each crop is run both normal and horizontally flipped, with
    direction-sensitive logit swapping for SSv2 (pass flip_pairs=SSV2_FLIP_PAIRS).

    10 views vs the old 6: adds top-right and bottom-left corner crops.
    """
    B, T, C, H, W = video_batch.shape
    margin_h = H - crop_size
    margin_w = W - crop_size
    # 5-crop positions: (y_offset, x_offset)
    crop_positions = [
        (0,            0),             # top-left
        (0,            margin_w),      # top-right
        (margin_h,     0),             # bottom-left
        (margin_h,     margin_w),      # bottom-right
        (margin_h // 2, margin_w // 2),# center
    ]

    all_probs: List[torch.Tensor] = []
    for (y, x) in crop_positions:
        crop = video_batch[:, :, :, y:y + crop_size, x:x + crop_size]
        all_probs.append(torch.softmax(model(crop), dim=1))

        flipped = torch.flip(crop, dims=[4])
        logits_flip = model(flipped)
        if flip_pairs:
            logits_flip = logits_flip.clone()
            for a, b in flip_pairs:
                tmp = logits_flip[:, a].clone()
                logits_flip[:, a] = logits_flip[:, b]
                logits_flip[:, b] = tmp
        all_probs.append(torch.softmax(logits_flip, dim=1))

    return torch.stack(all_probs).mean(dim=0)


def split_train_val(
    samples: List[Tuple[Path, int]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """
    Shuffle then split a list of (video_path, label) into train and validation portions.

    Mirrors a standard random hold-out so train.py and evaluate.py stay consistent.
    """
    rng = random.Random(seed)
    shuffled = list(samples)
    rng.shuffle(shuffled)

    if val_ratio <= 0.0:
        return shuffled, []

    n_val = int(round(len(shuffled) * val_ratio))
    n_val = max(1, n_val) if len(shuffled) > 1 else 0

    val_samples = shuffled[:n_val]
    train_samples = shuffled[n_val:]
    if len(train_samples) == 0:
        train_samples = val_samples[:-1]
        val_samples = val_samples[-1:]

    return train_samples, val_samples


# ---------------------------------------------------------------------------
# Safe (atomic) checkpoint saving
# ---------------------------------------------------------------------------

# Optional local scratch disk used as a staging area for checkpoint writes
# (useful when checkpoints live on a quota-limited network filesystem).
_LOCAL_TMP_DIR = os.environ.get("LOCAL_SCRATCH_DIR")


def safe_save_checkpoint(payload: Dict, dst: Path) -> None:
    """Atomically save a PyTorch checkpoint to *dst*, protecting it from
    partial writes that corrupt the file (e.g. when NFS quota is hit mid-write).

    Strategy
    --------
    1. Write *payload* to a temp file on the **local** fast disk
       (``$LOCAL_SCRATCH_DIR``), which is NOT subject to the NFS quota.
    2. Copy the temp file to ``dst.tmp`` (same NFS volume as *dst*).
       If this copy fails (quota exceeded), *dst* is still the original
       good checkpoint — we haven't touched it.
    3. ``os.replace(dst.tmp, dst)`` — a single ``rename(2)`` syscall that
       is atomic on the same filesystem. *dst* is never in a half-written
       state.

    If ``$LOCAL_SCRATCH_DIR`` is unset or missing on this machine, the
    function falls back to writing directly to ``dst.tmp`` on NFS and then
    renaming — still safer than overwriting *dst* in place.

    Overhead
    --------
    One extra write to local NVMe (~0.5–3 s for a 1.4 GB resume file).
    This is negligible compared to a training epoch (10–20 min).
    """
    nfs_tmp = dst.with_name(dst.name + ".tmp")
    local_tmp: Optional[Path] = None

    # Remove any stale .tmp left by a previous crash.
    if nfs_tmp.exists():
        try:
            nfs_tmp.unlink()
        except OSError:
            pass

    try:
        local_dir = Path(_LOCAL_TMP_DIR) if _LOCAL_TMP_DIR else None
        if local_dir is not None and local_dir.is_dir():
            # Happy path: write to fast local SSD, then copy to NFS temp.
            fd, tmp_str = tempfile.mkstemp(dir=str(local_dir), suffix=".pt.tmp")
            os.close(fd)
            local_tmp = Path(tmp_str)
            torch.save(payload, local_tmp)
            shutil.copy2(str(local_tmp), str(nfs_tmp))
            local_tmp.unlink()
            local_tmp = None
        else:
            # No local scratch disk — write directly to NFS temp (still safe for dst).
            torch.save(payload, nfs_tmp)

        # Atomic rename: dst is replaced only once nfs_tmp is fully written.
        os.replace(nfs_tmp, dst)

    except Exception:
        if local_tmp is not None and local_tmp.exists():
            try:
                local_tmp.unlink()
            except OSError:
                pass
        if nfs_tmp.exists():
            try:
                nfs_tmp.unlink()
            except OSError:
                pass
        raise
