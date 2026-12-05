"""Shared helpers: class names, data loading, model building, augmentation, metrics."""
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = ["background", "grasp", "cut", "scoop", "contain", "pound", "support", "wrap-grasp"]
NUM_CLASSES = len(CLASS_NAMES)

# ImageNet statistics are used for every run (scratch, SimCLR, ImageNet) so inputs are identical.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# One RGB colour per class for visualisations (background = black).
PALETTE = np.array([
    [0, 0, 0],        # background
    [230, 25, 75],    # grasp
    [60, 180, 75],    # cut
    [255, 225, 25],   # scoop
    [0, 130, 200],    # contain
    [245, 130, 48],   # pound
    [145, 30, 180],   # support
    [70, 240, 240],   # wrap-grasp
], dtype=np.uint8)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def autocast_ctx(device: torch.device, enabled: bool = True):
    """bf16 autocast on GPUs that support it (RTX 30xx and newer); no-op otherwise."""
    use = enabled and device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use)


def load_data(path: str) -> dict:
    """Load the .npz written by prepare_umd.py into a plain dict of numpy arrays."""
    with np.load(path, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    return data


def colorize(mask: np.ndarray) -> np.ndarray:
    """(H, W) class-id mask -> (H, W, 3) uint8 colour image."""
    return PALETTE[np.clip(mask, 0, NUM_CLASSES - 1)]


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
def build_model(init: str, ckpt: str | None = None) -> torch.nn.Module:
    """U-Net with a ResNet-18 encoder. Only the encoder initialisation differs between runs.

    init = "scratch"  -> random encoder
    init = "imagenet" -> ImageNet-pretrained encoder (downloaded by segmentation_models_pytorch)
    init = "simclr"   -> encoder loaded from the backbone saved by pretrain_simclr.py
    """
    import segmentation_models_pytorch as smp

    if init not in {"scratch", "imagenet", "simclr"}:
        raise ValueError(f"unknown init '{init}'")
    weights = "imagenet" if init == "imagenet" else None
    model = smp.Unet(encoder_name="resnet18", encoder_weights=weights, classes=NUM_CLASSES)

    if init == "simclr":
        if ckpt is None:
            raise ValueError("--ckpt is required for init=simclr")
        state = torch.load(ckpt, map_location="cpu")
        state = {k: v for k, v in state.items() if not k.startswith("fc.")}
        enc_keys = set(model.encoder.state_dict().keys())
        missing, unexpected = sorted(enc_keys - set(state)), sorted(set(state) - enc_keys)
        if missing or unexpected:
            raise RuntimeError(f"SimCLR weights do not match the encoder.\n"
                               f"missing={missing[:10]}\nunexpected={unexpected[:10]}")
        model.encoder.load_state_dict(state)  # strict: every tensor must match
        assert torch.equal(model.encoder.conv1.weight.detach(), state["conv1.weight"]), "weights not loaded"
        print(f"[model] loaded SimCLR encoder weights from {ckpt} ({len(state)} tensors)")
    return model


# --------------------------------------------------------------------------------------
# Tensors and augmentation (done on the GPU, batch at a time)
# --------------------------------------------------------------------------------------
def to_float(images_u8: torch.Tensor) -> torch.Tensor:
    """(B, H, W, 3) uint8 -> (B, 3, H, W) float in [0, 1]."""
    return images_u8.permute(0, 3, 1, 2).float().div_(255.0)


def normalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def augment_batch(x: torch.Tensor, y: torch.Tensor,
                  crop_scale=(0.5, 1.0), jitter: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint augmentation for segmentation.

    x: (B, 3, H, W) float in [0, 1];  y: (B, H, W) long class ids.
    - horizontal flip (p=0.5)
    - random crop covering crop_scale of the image area, resized back to (H, W)
      (bilinear for the image, NEAREST for the mask so no invalid ids appear)
    - brightness / contrast / saturation jitter (image only)
    """
    B, _, H, W = x.shape
    dev = x.device

    flip = torch.rand(B, device=dev) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = torch.where(flip[:, None, None], y.flip(-1), y)

    xs, ys = [], []
    for i in range(B):
        s = float(np.sqrt(np.random.uniform(*crop_scale)))
        ch, cw = max(8, int(H * s)), max(8, int(W * s))
        top = np.random.randint(0, H - ch + 1)
        left = np.random.randint(0, W - cw + 1)
        xi = x[i:i + 1, :, top:top + ch, left:left + cw]
        yi = y[i:i + 1, None, top:top + ch, left:left + cw].float()
        xs.append(F.interpolate(xi, size=(H, W), mode="bilinear", align_corners=False))
        ys.append(F.interpolate(yi, size=(H, W), mode="nearest").long()[:, 0])
    x, y = torch.cat(xs), torch.cat(ys)

    if jitter > 0:
        def factor():
            return (1.0 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * jitter)
        x = x * factor()                                              # brightness
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - m) * factor() + m                                    # contrast
        g = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = (x - g) * factor() + g                                    # saturation
        x = x.clamp_(0.0, 1.0)
    return x, y


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def update_confusion(cm: torch.Tensor, pred: torch.Tensor, gt: torch.Tensor) -> None:
    """Accumulate a (C, C) confusion matrix; rows = ground truth, cols = prediction."""
    n = cm.shape[0]
    idx = gt.reshape(-1).long() * n + pred.reshape(-1).long()
    cm += torch.bincount(idx, minlength=n * n).reshape(n, n)


def metrics_from_confusion(cm: np.ndarray) -> dict:
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    gt_sum, pred_sum = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = tp / (gt_sum + pred_sum - tp)
        f1 = 2 * tp / (gt_sum + pred_sum)        # = Dice per class
    return {
        "miou_aff": float(np.nanmean(iou[1:])),   # 7 affordance classes, background excluded
        "miou_all": float(np.nanmean(iou)),
        "mean_f1_aff": float(np.nanmean(f1[1:])),
        "pixel_acc": float(tp.sum() / cm.sum()),
        "iou": {c: float(v) for c, v in zip(CLASS_NAMES, iou)},
        "f1": {c: float(v) for c, v in zip(CLASS_NAMES, f1)},
    }


def save_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def cosine_with_warmup(step: int, total: int, warmup: int) -> float:
    """LR multiplier: linear warm-up, then cosine decay to 0."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + np.cos(np.pi * min(1.0, p)))
