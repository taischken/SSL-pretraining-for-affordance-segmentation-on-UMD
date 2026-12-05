**Table 1. Results on held-out UMD objects.**

| Encoder init | Labels | mIoU (7 aff.) | Mean F1 | Pixel acc. | Fine-tune time |
| --- | --- | --- | --- | --- | --- |
| Scratch | 100% | 50.4 | 63.6 | 99.4 | 16 min |
| SimCLR | 100% | 51.1 | 63.4 | 99.4 | 16 min |
| ImageNet | 100% | 62.9 | 75.0 | 99.5 | 16 min |
| Scratch (10% labels) | 10% | 48.0 | 62.6 | 99.2 | 2 min |
| Scratch (10% labels) | 10% | 45.5 | 59.4 | 99.2 | 2 min |
| Scratch (10% labels) | 10% | 47.6 | 60.9 | 99.3 | 2 min |
| SimCLR (10% labels) | 10% | 49.5 | 63.9 | 99.3 | 2 min |
| SimCLR (10% labels) | 10% | 52.7 | 66.1 | 99.3 | 2 min |
| SimCLR (10% labels) | 10% | 52.2 | 65.6 | 99.3 | 2 min |
| ImageNet (10% labels) | 10% | 58.6 | 71.3 | 99.4 | 2 min |

SimCLR pretraining time: 0.4 h

**Table 2. Per-class IoU (%).**

| Encoder init | grasp | cut | scoop | contain | pound | support | wrap-grasp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Scratch | 53.9 | 73.6 | 6.2 | 66.0 | 30.8 | 61.2 | 61.5 |
| SimCLR | 55.1 | 75.1 | 8.6 | 72.0 | 18.2 | 60.7 | 68.0 |
| ImageNet | 60.0 | 84.8 | 21.2 | 76.5 | 51.1 | 68.4 | 78.2 |
| Scratch (10% labels) | 49.9 | 75.0 | 15.1 | 62.6 | 36.8 | 38.2 | 58.5 |
| Scratch (10% labels) | 47.5 | 71.7 | 10.5 | 64.5 | 24.4 | 36.9 | 62.8 |
| Scratch (10% labels) | 48.8 | 71.8 | 5.5 | 69.4 | 28.0 | 45.8 | 63.7 |
| SimCLR (10% labels) | 48.2 | 69.3 | 17.0 | 67.2 | 29.1 | 51.8 | 63.9 |
| SimCLR (10% labels) | 47.5 | 71.8 | 11.6 | 72.0 | 36.8 | 60.1 | 68.9 |
| SimCLR (10% labels) | 50.0 | 70.3 | 12.2 | 73.2 | 30.6 | 58.8 | 70.4 |
| ImageNet (10% labels) | 54.6 | 80.4 | 16.7 | 76.5 | 43.6 | 67.9 | 70.4 |
