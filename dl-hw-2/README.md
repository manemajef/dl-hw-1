# DL HW2 — DeepLabV3 on Cityscapes

Open `hw2.ipynb` from the project directory. The setup cell controls training.

| Environment | Behavior |
| --- | --- |
| Local | Load the checkpoint and history from `LOCAL_RUN` (default `runs/2026-12-21/`). Evaluate on `data/cityscapes/`. |
| Kaggle with CUDA and `TRAIN = True` | Fine-tune the pretrained model and save the best weights and history in `/kaggle/working`. |
| Kaggle with `TRAIN = False` or without CUDA | Load a previous run from Kaggle inputs. |

For evaluation on Kaggle, attach the Cityscapes dataset and exactly one previous run containing both `best.pt` and `history.json` in the same directory. The default `kernel-metadata.json` attaches only Cityscapes.

Run all cells to recompute validation scores and the three examples. Plots are saved in `LOCAL_RUN / "local-eval"` locally or `/kaggle/working/` on Kaggle.

## Training and evaluation

The first epoch updates only the two new classifiers. Up to 16 full fine-tuning epochs follow, with frozen BatchNorm statistics and trainable affine parameters. The notebook estimates whether another epoch will fit within four hours, reserving ten minutes for final evaluation and plots. This estimate depends on GPU speed.

Training uses 512×1024 crops. Validation uses 768×1536 images and resizes logits to the original 1024×2048 masks before argmax. Re-evaluate both checkpoints with this protocol before comparing mIoU. The original 66.61% used smaller masks.

- `probe.pt` contains the model after linear probing.
- `best.pt` contains the highest validation mIoU checkpoint across both stages.
- `history.json` records stage, epoch, training loss, validation metrics and elapsed minutes.
- `training_curves.png` and `predictions.png` contain the figures.
## Saved runs

- `runs/2026-12-19/` — baseline (66.61%), with the resolution pilot and earlier local smoke test in separate subdirectories.
- `runs/2026-12-21/` — two-stage training (71.73%), including Kaggle source and output files.
- `hw2.ipynb` — working notebook with outputs reconstructed from the December 21 Kaggle log and figures. Original execution counters are unavailable.

Git ignores the run directories. The baseline backup remains under `archive/baseline-0666/`.

## Kaggle CLI

With `TRAIN = True` and GPU enabled in `kernel-metadata.json`, run

```bash
kaggle kernels push
kaggle kernels status rotemsemah/dl-hw2
```

Download completed outputs to a separate directory to preserve the current local run.

```bash
kaggle kernels output rotemsemah/dl-hw2 -p runs/new
```

To evaluate a downloaded run, set `LOCAL_RUN` in the setup cell to its directory and run the notebook locally.
