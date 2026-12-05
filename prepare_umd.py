"""Convert the UMD Part Affordance 'tools' folder into one compact .npz file.

Steps:
  1. find every object folder (e.g. tools/knife_01/) and its *_rgb.jpg / *_label.mat pairs
  2. keep every --stride-th frame (consecutive turntable frames are near-duplicates)
  3. resize RGB with bilinear and labels with NEAREST interpolation
  4. split BY OBJECT: within each category, --test_frac of the instances go to test
  5. save images, masks, split and object info + a preview image to check labels visually

Usage:
  python prepare_umd.py --root /path/to/part-affordance-dataset --out data/umd_192x256.npz
"""
import argparse
import re
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from common import CLASS_NAMES, NUM_CLASSES, colorize, save_json

LABEL_KEY = "gt_label"


def find_tools_dir(root: Path) -> Path:
    for cand in [root / "tools", root / "part-affordance-dataset" / "tools", root]:
        if cand.is_dir() and any(p.is_dir() and list(p.glob("*_rgb.jpg")) for p in cand.iterdir()):
            return cand
    raise FileNotFoundError(f"No object folders with *_rgb.jpg found under {root}")


def load_label(path: Path) -> np.ndarray:
    """Read the label matrix from a .mat file (handles old-style and v7.3 / HDF5 files)."""
    try:
        from scipy.io import loadmat
        mat = loadmat(path)
        if LABEL_KEY in mat:
            return np.asarray(mat[LABEL_KEY])
        keys = [k for k in mat if not k.startswith("__") and np.ndim(mat[k]) == 2]
        if not keys:
            raise KeyError(f"no 2-D array in {path}; keys={list(mat)}")
        return np.asarray(mat[keys[0]])
    except NotImplementedError:  # MATLAB v7.3 files are HDF5
        import h5py
        with h5py.File(path, "r") as f:
            key = LABEL_KEY if LABEL_KEY in f else list(f.keys())[0]
            return np.asarray(f[key]).T


def process_frame(args):
    rgb_path, label_path, h, w = args
    img = Image.open(rgb_path).convert("RGB")
    lab = load_label(label_path).astype(np.uint8)
    if lab.shape != (img.height, img.width):
        raise ValueError(f"label {lab.shape} vs image {(img.height, img.width)} in {rgb_path}")
    img = np.asarray(img.resize((w, h), Image.BILINEAR), dtype=np.uint8)
    lab = np.asarray(Image.fromarray(lab).resize((w, h), Image.NEAREST), dtype=np.uint8)
    return img, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder that contains 'tools/' (or the tools folder itself)")
    ap.add_argument("--out", default="data/umd_192x256.npz")
    ap.add_argument("--h", type=int, default=192, help="output height (multiple of 32)")
    ap.add_argument("--w", type=int, default=256, help="output width (multiple of 32)")
    ap.add_argument("--stride", type=int, default=3, help="keep every n-th frame of each object")
    ap.add_argument("--test_frac", type=float, default=0.25, help="fraction of instances per category held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    assert args.h % 32 == 0 and args.w % 32 == 0, "U-Net needs H and W divisible by 32"

    tools = find_tools_dir(Path(args.root))
    obj_dirs = sorted(p for p in tools.iterdir() if p.is_dir())
    print(f"[prepare] {len(obj_dirs)} object folders in {tools}")

    # ---- collect frames ------------------------------------------------------------
    jobs, frame_obj, frame_idx, obj_names, missing = [], [], [], [], 0
    for oi, od in enumerate(obj_dirs):
        obj_names.append(od.name)
        rgbs = sorted(od.glob("*_rgb.jpg"))
        for fi, rp in enumerate(rgbs[::args.stride]):
            lp = rp.with_name(rp.name.replace("_rgb.jpg", "_label.mat"))
            if not lp.exists():
                missing += 1
                continue
            jobs.append((rp, lp, args.h, args.w))
            frame_obj.append(oi)
            frame_idx.append(fi * args.stride)
    if missing:
        print(f"[prepare] WARNING: {missing} frames had no _label.mat and were skipped")
    print(f"[prepare] loading {len(jobs)} frames (stride {args.stride}) ...")

    with Pool(args.workers) as pool:
        out = pool.map(process_frame, jobs, chunksize=32)
    images = np.stack([o[0] for o in out])
    masks = np.stack([o[1] for o in out])
    frame_obj = np.asarray(frame_obj, dtype=np.int16)
    frame_idx = np.asarray(frame_idx, dtype=np.int32)

    vals = np.unique(masks)
    print(f"[prepare] label values found: {vals.tolist()}")
    if vals.max() >= NUM_CLASSES:
        raise ValueError(f"label value {vals.max()} >= {NUM_CLASSES}; check the class mapping")

    # ---- object-wise split -----------------------------------------------------------
    categories = [re.sub(r"_\d+$", "", n) for n in obj_names]
    by_cat = defaultdict(list)
    for oi, c in enumerate(categories):
        by_cat[c].append(oi)
    rng = np.random.default_rng(args.seed)
    test_objs, train_only = set(), []
    for c, objs in sorted(by_cat.items()):
        objs = list(objs)
        rng.shuffle(objs)
        n_test = int(round(args.test_frac * len(objs))) if len(objs) >= 2 else 0
        n_test = max(1, n_test) if len(objs) >= 2 else 0
        test_objs.update(objs[:n_test])
        if n_test == 0:
            train_only.append(c)
    split = np.array([1 if o in test_objs else 0 for o in frame_obj], dtype=np.uint8)  # 0=train, 1=test

    # ---- summary ---------------------------------------------------------------------
    n_tr_obj = len(set(frame_obj[split == 0].tolist()))
    n_te_obj = len(set(frame_obj[split == 1].tolist()))
    print(f"[prepare] categories: {len(by_cat)}  objects: {len(obj_names)}")
    print(f"[prepare] train: {n_tr_obj} objects, {(split == 0).sum()} frames")
    print(f"[prepare] test : {n_te_obj} objects, {(split == 1).sum()} frames")
    if train_only:
        print(f"[prepare] categories with a single instance (train only): {train_only}")
    counts = np.bincount(masks[split == 0].ravel(), minlength=NUM_CLASSES)
    share = counts / counts.sum()
    print("[prepare] pixel share in train split (for the dataset table):")
    for c, s in zip(CLASS_NAMES, share):
        print(f"    {c:<11s} {100 * s:6.2f}%")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, images=images, masks=masks, split=split, frame_obj=frame_obj,
             frame_idx=frame_idx, obj_names=np.array(obj_names), categories=np.array(categories))
    save_json({
        "train_objects": sorted(obj_names[i] for i in set(frame_obj[split == 0].tolist())),
        "test_objects": sorted(obj_names[i] for i in set(frame_obj[split == 1].tolist())),
        "frames": {"train": int((split == 0).sum()), "test": int((split == 1).sum())},
        "pixel_share_train": {c: float(s) for c, s in zip(CLASS_NAMES, share)},
        "stride": args.stride, "size": [args.h, args.w], "seed": args.seed,
    }, out_path.with_suffix(".split.json"))

    # ---- preview: 6 random frames, image | colourised mask --------------------------------
    pick = rng.choice(len(images), size=min(6, len(images)), replace=False)
    rows = [np.concatenate([images[i], colorize(masks[i])], axis=1) for i in pick]
    Image.fromarray(np.concatenate(rows, axis=0)).save(out_path.with_suffix(".preview.png"))
    print(f"[prepare] saved {out_path}, {out_path.with_suffix('.split.json').name}, "
          f"{out_path.with_suffix('.preview.png').name}")
    print("[prepare] OPEN THE PREVIEW: masks must line up with the tools; colours = "
          + ", ".join(f"{c}" for c in CLASS_NAMES[1:]) + " (see PALETTE in common.py)")


if __name__ == "__main__":
    main()
