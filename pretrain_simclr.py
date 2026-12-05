"""SimCLR self-supervised pretraining of a ResNet-18 on the UMD TRAIN split (labels ignored).

Saves the backbone weights (without the projection head) to <out>/backbone.pt, ready for
finetune.py --init simclr --ckpt <out>/backbone.pt

Optional monitor (--knn_every): k-NN accuracy of the object CATEGORY on test frames using frozen
features. Category labels are only used for this sanity check, never for training. If this
number does not rise above chance during training, the SSL run is not learning.

Usage:
  python pretrain_simclr.py --data data/umd_192x256.npz --out runs/simclr --epochs 200
"""
import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import (autocast_ctx, cosine_with_warmup, get_device, load_data, normalize,
                    save_json, seed_everything, to_float)


class TwoViewDataset(Dataset):
    def __init__(self, images: np.ndarray, transform):
        self.images, self.transform = images, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        v1, v2 = self.transform(Image.fromarray(self.images[i]))
        return v1, v2


class SimCLR(nn.Module):
    def __init__(self):
        super().__init__()
        from lightly.models.modules import SimCLRProjectionHead
        self.backbone = torchvision.models.resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.head = SimCLRProjectionHead(input_dim=512, hidden_dim=512, output_dim=128)

    def forward(self, x):
        return self.head(self.backbone(x))


@torch.no_grad()
def embed(backbone, images_u8: np.ndarray, device, bs=256) -> torch.Tensor:
    backbone.eval()
    feats = []
    for i in range(0, len(images_u8), bs):
        x = normalize(to_float(torch.from_numpy(images_u8[i:i + bs]).to(device)))
        with autocast_ctx(device):
            feats.append(F.normalize(backbone(x).float(), dim=1))
    backbone.train()
    return torch.cat(feats)


@torch.no_grad()
def knn_accuracy(backbone, data, device, k=20) -> float:
    tr, te = data["split"] == 0, data["split"] == 1
    cats = np.unique(data["categories"])
    cat_id = {c: i for i, c in enumerate(cats)}
    ylab = np.array([cat_id[data["categories"][o]] for o in data["frame_obj"]])
    ftr = embed(backbone, data["images"][tr], device)
    fte = embed(backbone, data["images"][te], device)
    ytr = torch.from_numpy(ylab[tr]).to(device)
    yte = torch.from_numpy(ylab[te]).to(device)
    correct = 0
    for i in range(0, len(fte), 512):
        sim = fte[i:i + 512] @ ftr.T
        idx = sim.topk(min(k, len(ftr)), dim=1).indices
        votes = F.one_hot(ytr[idx], num_classes=len(cats)).sum(1)
        correct += (votes.argmax(1) == yte[i:i + 512]).sum().item()
    return correct / len(fte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/umd_192x256.npz")
    ap.add_argument("--out", default="runs/simclr")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None, help="default: 0.06 * bs / 128")
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--crop", type=int, default=128, help="size of the random-resized crops")
    ap.add_argument("--min_scale", type=float, default=0.3, help="smallest crop area fraction")
    ap.add_argument("--warmup_epochs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--knn_every", type=int, default=20, help="0 disables the k-NN monitor")
    ap.add_argument("--save_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit_batches", type=int, default=0, help="debug: stop each epoch early")
    args = ap.parse_args()

    from lightly.loss import NTXentLoss
    from lightly.transforms import SimCLRTransform

    seed_everything(args.seed)
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    lr = args.lr if args.lr is not None else 0.06 * args.bs / 128

    data = load_data(args.data)
    train_imgs = data["images"][data["split"] == 0]   # test objects are never seen in pretraining
    print(f"[simclr] {len(train_imgs)} unlabeled training images, device={device}, lr={lr:.3f}")

    transform = SimCLRTransform(input_size=args.crop, min_scale=args.min_scale, cj_strength=0.5)
    loader = DataLoader(TwoViewDataset(train_imgs, transform), batch_size=args.bs, shuffle=True,
                        drop_last=True, num_workers=args.workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)
    if len(loader) == 0:
        raise ValueError("batch size larger than the dataset; lower --bs")

    model = SimCLR().to(device).to(memory_format=torch.channels_last)
    criterion = NTXentLoss(temperature=args.temperature)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=args.wd)
    steps_per_epoch = len(loader) if not args.limit_batches else min(len(loader), args.limit_batches)
    total, warm = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_with_warmup(s, total, warm))

    history, t0 = {"epoch": [], "loss": [], "knn_epoch": [], "knn_acc": []}, time.time()
    if args.knn_every:
        acc = knn_accuracy(model.backbone, data, device)
        history["knn_epoch"].append(0)
        history["knn_acc"].append(acc)
        print(f"[simclr] k-NN category accuracy before training: {100 * acc:.1f}%")

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step, (v1, v2) in enumerate(loader):
            if args.limit_batches and step >= args.limit_batches:
                break
            v1 = v1.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            v2 = v2.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with autocast_ctx(device):
                z1, z2 = model(v1), model(v2)
            loss = criterion(z1.float(), z2.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        history["epoch"].append(epoch)
        history["loss"].append(float(np.mean(losses)))
        msg = f"[simclr] epoch {epoch:4d}/{args.epochs}  loss {np.mean(losses):.4f}  " \
              f"lr {sched.get_last_lr()[0]:.4f}  {(time.time() - t0) / 60:.1f} min"
        if args.knn_every and (epoch % args.knn_every == 0 or epoch == args.epochs):
            acc = knn_accuracy(model.backbone, data, device)
            history["knn_epoch"].append(epoch)
            history["knn_acc"].append(acc)
            msg += f"  kNN-cat {100 * acc:.1f}%"
        print(msg, flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            import os
            os.makedirs(args.out, exist_ok=True)
            torch.save(model.backbone.state_dict(), f"{args.out}/backbone.pt")

    history["train_time_min"] = (time.time() - t0) / 60
    history["args"] = vars(args) | {"lr_used": lr}
    save_json(history, f"{args.out}/simclr_log.json")
    print(f"[simclr] done in {history['train_time_min']:.1f} min -> {args.out}/backbone.pt")


if __name__ == "__main__":
    main()
