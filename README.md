# SSL pretraining for affordance segmentation on UMD

A U-Net (ResNet-18 encoder) is trained from three encoder initializations: random (scratch), SimCLR pretrained on unlabeled UMD images, and ImageNet. All three are compared on held-out objects.

| File | Purpose |
| --- | --- |
| `prepare_umd.py` | Converts UMD `tools/` into one `.npz`, with an object-disjoint train/test split |
| `pretrain_simclr.py` | SimCLR pretraining on the training images; saves `backbone.pt` |
| `finetune.py` | Trains the U-Net from a given init, evaluates on test objects |
| `summarize.py` | Writes the tables and figures to `report_assets/` |
| `common.py` | Shared model, augmentation and metric code |

## 1. Environment

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # CUDA 12.8+ (RTX 50xx)
pip install -r requirements.txt
```

## 2. Prepare the data

```bash
python prepare_umd.py --root /path/to/part-affordance-dataset --out data/umd_192x256.npz
```

Outputs:
- `data/umd_192x256.npz`: the dataset
- `*.split.json`: train and test object lists
- `*.preview.png`: images with coloured masks, to check label alignment

## 3. SimCLR pretraining

```bash
python pretrain_simclr.py --data data/umd_192x256.npz --out runs/simclr --epochs 200
```

Writes `runs/simclr/backbone.pt` and `simclr_log.json` (loss and k-NN monitor).

## 4. Fine-tuning

```bash
python finetune.py --init scratch
python finetune.py --init simclr --ckpt runs/simclr/backbone.pt
python finetune.py --init imagenet
```

Low-label setting (every 10th labelled frame of each object) and extra seeds:

```bash
python finetune.py --init scratch --label_frac 0.1 --seed 0
python finetune.py --init simclr --ckpt runs/simclr/backbone.pt --label_frac 0.1 --seed 0
python finetune.py --init imagenet --label_frac 0.1 --seed 0
```

Repeat with `--seed 1` and `--seed 2`. Each run is saved to `runs/<init>_lf<label_frac>_s<seed>/`.

## 5. Tables and figures

```bash
python summarize.py --data data/umd_192x256.npz --runs runs --out report_assets
```

Writes `results_tables.md`, `curves.png`, `confusion_<run>.png`, `qualitative.png` and `simclr_curve.png`.

## Defaults

| | SimCLR | Fine-tuning |
| --- | --- | --- |
| Epochs | 200 | 40 |
| Batch size | 256 | 16 |
| Optimizer | SGD, lr 0.12, momentum 0.9, wd 5e-4 | AdamW, wd 1e-4; lr 1e-3 decoder, 1e-4 pretrained encoder (1e-3 scratch) |
| Schedule | 10-epoch warm-up, cosine | 1-epoch warm-up, cosine |
| Other | temperature 0.5, 128×128 crops (scale 0.3–1.0) | 192×256 input, CE + Dice loss, final-epoch evaluation |
