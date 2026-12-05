"""Collect all runs into the report's tables and figures.

Reads runs/*/results.json (and runs/simclr/simclr_log.json if present) and writes to report_assets/:
  results_tables.md       Table 1 (main metrics) and Table 2 (per-class IoU), ready to paste
  curves.png              fine-tuning loss per epoch for every run (Fig. 2)
  confusion_<run>.png     row-normalised confusion matrix per run (Fig. 3)
  qualitative.png         input | ground truth | prediction of each run, fixed test frames (Fig. 4)
  simclr_curve.png        SimCLR loss and k-NN monitor (optional figure / appendix)

Usage:
  python summarize.py --data data/umd_192x256.npz --runs runs --out report_assets
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASS_NAMES, colorize, load_data

INIT_ORDER = {"scratch": 0, "simclr": 1, "imagenet": 2}
INIT_LABEL = {"scratch": "Scratch", "simclr": "SimCLR", "imagenet": "ImageNet"}


def label(r):
    s = INIT_LABEL[r["init"]]
    if r["label_frac"] < 1:
        s += f" ({100 * r['label_frac']:g}% labels)"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/umd_192x256.npz")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report_assets")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = [json.load(open(p)) for p in sorted(Path(args.runs).glob("*/results.json"))]
    if not runs:
        raise SystemExit(f"no results.json found under {args.runs}/")
    runs.sort(key=lambda r: (-r["label_frac"], INIT_ORDER[r["init"]], r["seed"]))
    simclr_log = Path(args.runs) / "simclr" / "simclr_log.json"
    simclr = json.load(open(simclr_log)) if simclr_log.exists() else None

    # ---- tables ---------------------------------------------------------------------
    lines = ["**Table 1. Results on held-out UMD objects.**", "",
             "| Encoder init | Labels | mIoU (7 aff.) | Mean F1 | Pixel acc. | Fine-tune time |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        lines.append(f"| {label(r)} | {100 * r['label_frac']:g}% | {100 * r['miou_aff']:.1f} | "
                     f"{100 * r['mean_f1_aff']:.1f} | {100 * r['pixel_acc']:.1f} | "
                     f"{r['train_time_min']:.0f} min |")
    if simclr:
        lines.append(f"\nSimCLR pretraining time: {simclr['train_time_min'] / 60:.1f} h")
    lines += ["", "**Table 2. Per-class IoU (%).**", "",
              "| Encoder init | " + " | ".join(CLASS_NAMES[1:]) + " |",
              "| --- |" + " --- |" * (len(CLASS_NAMES) - 1)]
    for r in runs:
        lines.append(f"| {label(r)} | " + " | ".join(f"{100 * r['iou'][c]:.1f}" for c in CLASS_NAMES[1:]) + " |")
    (out / "results_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- loss curves ------------------------------------------------------------------
    plt.figure(figsize=(5, 3.2))
    for r in runs:
        if "labels" in label(r):
            pass
        else:
            plt.plot(range(1, len(r["loss_history"]) + 1), r["loss_history"], label=label(r))
    plt.xlabel("epoch")
    plt.ylabel("training loss (CE + Dice)")
    plt.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "curves.png", dpi=200)
    plt.close()

    # ---- confusion matrices ------------------------------------------------------------
    for r in runs:
        cm = np.array(r["confusion"], dtype=np.float64)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(4.6, 4))
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=7)
        for i in range(len(CLASS_NAMES)):
            for j in range(len(CLASS_NAMES)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cmn[i, j] > 0.5 else "black")
        ax.set_xlabel("predicted")
        ax.set_ylabel("ground truth")
        ax.set_title(label(r), fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{r['name']}.png", dpi=200)
        plt.close(fig)

    # ---- qualitative figure (100%-label runs, first seed of each init) ------------------------
    data = load_data(args.data)
    chosen = {}
    for r in runs:
        if r["label_frac"] >= 1 and r["init"] not in chosen:
            chosen[r["init"]] = r
    chosen = sorted(chosen.values(), key=lambda r: INIT_ORDER[r["init"]])
    if chosen:
        preds = [np.load(Path(args.runs) / r["name"] / "qual_preds.npz") for r in chosen]
        idx = preds[0]["idx"]
        cols = ["Input", "Ground truth"] + [INIT_LABEL[r["init"]] for r in chosen]
        fig, axes = plt.subplots(len(idx), len(cols), figsize=(1.9 * len(cols), 1.5 * len(idx)), squeeze=False)
        for i, fi in enumerate(idx):
            panels = [data["images"][fi], colorize(data["masks"][fi])] + \
                     [colorize(p["pred"][i]) for p in preds]
            for j, img in enumerate(panels):
                axes[i, j].imshow(img)
                axes[i, j].axis("off")
                if i == 0:
                    axes[i, j].set_title(cols[j], fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "qualitative.png", dpi=200)
        plt.close(fig)

    # ---- SimCLR curve -------------------------------------------------------------------
    if simclr:
        fig, ax1 = plt.subplots(figsize=(5, 3.2))
        ax1.plot(simclr["epoch"], simclr["loss"], color="tab:blue")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("NT-Xent loss", color="tab:blue")
        if simclr.get("knn_acc"):
            ax2 = ax1.twinx()
            ax2.plot(simclr["knn_epoch"], [100 * a for a in simclr["knn_acc"]], "o-", color="tab:orange")
            ax2.set_ylabel("k-NN category acc. (%)", color="tab:orange")
        fig.tight_layout()
        fig.savefig(out / "simclr_curve.png", dpi=200)
        plt.close(fig)
    print(f"\n[summarize] wrote tables and figures to {out}/")


if __name__ == "__main__":
    main()
