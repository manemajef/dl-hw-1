# DL HW2 — DeepLabV3 on Cityscapes

Fine-tuning torchvision's `deeplabv3_resnet50` on Cityscapes. Submission: `hw2.ipynb`.

## Layout

- `hw2.ipynb` — the notebook (runs locally as a smoke test, fully on Kaggle)
- `kernel-metadata.json` — Kaggle kernel config (GPU + the `rotemsemah/cityscapes` dataset)
- `data/cityscapes/` — local dataset (train + val), gitignored; `data/_test_out/` holds the unused test split
- `outputs/` — local run outputs, gitignored
- `docs/` — assignment and DeepLabV3 paper
- `archive/` — earlier attempts

## Workflow

```bash
# 1. local smoke test: run the notebook (8 images, 1 epoch, MPS)
# 2. full run on Kaggle
kaggle kernels push
kaggle kernels status rotemsemah/dl-hw2
# 3. download the executed notebook, best.pt and history.json
kaggle kernels output rotemsemah/dl-hw2 -p results
```

To re-run evaluation and plots without training, set `train=False` in the config and point `out_dir` at the folder with `best.pt` and `history.json`.
