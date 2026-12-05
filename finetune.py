"""Supervised training / fine-tuning of the ResNet-18 U-Net on UMD, then evaluation on test objects.

The same recipe is used for every initialisation:
  python finetune.py --init scratch
  python finetune.py --init imagenet
  python finetune.py --init simclr --ckpt runs/simclr/backbone.pt

Optional low-label setting (keeps every 10th labelled training frame of each object):
  python finetune.py --init simclr --ckpt runs/simclr/backbone.pt --label_frac 0.1

Outputs in runs/<name>/: results.json (metrics, per-class IoU/F1, confusion matrix, loss curve),
model.pt, qual_preds.npz (predictions on fixed test frames for the qualitative figure).
The final-epoch model is evaluated; the test set is never used for model selection.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from common import (CLASS_NAMES, NUM_CLASSES, augment_batch, autocast_ctx, build_model,
                    cosine_with_warmup, get_device, load_data, metrics_from_confusion, normalize,
                    save_json, seed_everything, to_float, update_confusion)

N_QUAL = 4  # number of fixed test frames saved for the qualitative figure


def qualitative_indices(test_idx: np.ndarray) -> np.ndarray:
    """Same frames for every run: evenly spaced through the test set."""
    return test_idx[np.linspace(0, len(test_idx) - 1, N_QUAL).round().astype(int)]


def select_train_frames(data: dict, label_frac: float) -> np.ndarray:
    train_idx = np.where(data["split"] == 0)[0]
    if label_frac >= 1.0:
        return train_idx
    keep_every = int(round(1.0 / label_frac))
    keep = []
    for o in np.unique(data["frame_obj"][train_idx]):
        frames = train_idx[data["frame_obj"][train_idx] == o]
        keep.extend(frames[::keep_every].tolist())      # every object keeps some labelled frames
    return np.array(sorted(keep))


def class_weights(masks: np.ndarray) -> torch.Tensor:
    """Inverse square root of pixel frequency, normalised to mean 1."""
    counts = np.bincount(masks.ravel(), minlength=NUM_CLASSES).astype(np.float64)
    freq = counts / counts.sum()
    w = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-12)), 0.0)
    w[freq == 0] = w.max()
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def evaluate(model, images, masks, idx, device, bs=32):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        x = normalize(to_float(images[b].to(device))).contiguous(memory_format=torch.channels_last)
        y = masks[b].to(device).long()
        with autocast_ctx(device):
            pred = model(x).argmax(1)
        update_confusion(cm, pred, y)
    return cm.cpu().numpy()


@torch.no_grad()
def predict(model, images, idx, device):
    model.eval()
    x = normalize(to_float(images[idx].to(device))).contiguous(memory_format=torch.channels_last)
    with autocast_ctx(device):
        return model(x).argmax(1).cpu().numpy().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/umd_192x256.npz")
    ap.add_argument("--init", required=True, choices=["scratch", "imagenet", "simclr"])
    ap.add_argument("--ckpt", default=None, help="SimCLR backbone.pt (only for --init simclr)")
    ap.add_argument("--label_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3, help="decoder learning rate")
    ap.add_argument("--enc_lr", type=float, default=None,
                    help="encoder learning rate (default: lr/10 if pretrained, lr if scratch)")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="run folder name (default: <init>_lf<label_frac>_s<seed>)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit_batches", type=int, default=0, help="debug: stop each epoch early")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    name = args.name or f"{args.init}_lf{args.label_frac:g}_s{args.seed}"
    run_dir = Path(args.out) / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- data (kept on CPU as uint8, moved to the GPU one batch at a time) ---------------
    data = load_data(args.data)
    images = torch.from_numpy(data["images"])
    masks = torch.from_numpy(data["masks"])
    if device.type == "cuda":
        images, masks = images.pin_memory(), masks.pin_memory()  # pinned copies -> faster transfers
    del data["images"]                                             # free the numpy copy of the images
    train_idx = select_train_frames(data, args.label_frac)
    test_idx = np.where(data["split"] == 1)[0]
    weights = class_weights(data["masks"][train_idx]).to(device)
    print(f"[finetune] {name}: {len(train_idx)} train frames, {len(test_idx)} test frames, device={device}")
    print("[finetune] class weights: " + ", ".join(f"{c}={w:.2f}" for c, w in zip(CLASS_NAMES, weights.tolist())))

    # ---- model, loss, optimiser ------------------------------------------------------------
    import segmentation_models_pytorch as smp
    model = build_model(args.init, args.ckpt).to(device).to(memory_format=torch.channels_last)
    enc_lr = args.enc_lr if args.enc_lr is not None else (args.lr if args.init == "scratch" else args.lr / 10)
    enc_params = list(model.encoder.parameters())
    enc_ids = {id(p) for p in enc_params}
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_lr},
                             {"params": dec_params, "lr": args.lr}], weight_decay=args.wd)
    ce = nn.CrossEntropyLoss(weight=weights)
    dice = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

    steps_per_epoch = int(np.ceil(len(train_idx) / args.bs))
    if args.limit_batches:
        steps_per_epoch = min(steps_per_epoch, args.limit_batches)
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_with_warmup(s, total, steps_per_epoch))
    print(f"[finetune] lr encoder={enc_lr:g} decoder={args.lr:g}, {steps_per_epoch} steps/epoch")

    # ---- train -----------------------------------------------------------------------------
    history, t0 = [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = np.random.permutation(train_idx)
        losses = []
        for step in range(steps_per_epoch):
            b = perm[step * args.bs:(step + 1) * args.bs]
            if len(b) == 0:
                break
            x = to_float(images[b].to(device, non_blocking=True))
            y = masks[b].to(device, non_blocking=True).long()
            x, y = augment_batch(x, y)
            x = normalize(x).contiguous(memory_format=torch.channels_last)
            with autocast_ctx(device):
                logits = model(x)
            logits = logits.float()
            loss = ce(logits, y) + dice(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
        print(f"[finetune] epoch {epoch:3d}/{args.epochs}  loss {history[-1]:.4f}  "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
    train_min = (time.time() - t0) / 60

    # ---- evaluate the final model on held-out objects ----------------------------------------
    cm = evaluate(model, images, masks, test_idx, device)
    m = metrics_from_confusion(cm)
    q_idx = qualitative_indices(test_idx)
    np.savez(run_dir / "qual_preds.npz", idx=q_idx, pred=predict(model, images, q_idx, device))
    torch.save(model.state_dict(), run_dir / "model.pt")

    results = {"name": name, "init": args.init, "label_frac": args.label_frac, "seed": args.seed,
               "epochs": args.epochs, "n_train_frames": int(len(train_idx)),
               "n_test_frames": int(len(test_idx)), "train_time_min": train_min,
               "loss_history": history, "confusion": cm.tolist(), **m, "args": vars(args)}
    save_json(results, run_dir / "results.json")
    print(f"[finetune] {name}: mIoU(aff) {100 * m['miou_aff']:.2f}  mean F1 {100 * m['mean_f1_aff']:.2f}  "
          f"pixel acc {100 * m['pixel_acc']:.2f}  ({train_min:.1f} min)")
    print("[finetune] per-class IoU: " + ", ".join(f"{c} {100 * v:.1f}" for c, v in m["iou"].items()))


if __name__ == "__main__":
    main()
