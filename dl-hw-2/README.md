# Semantic Segmentation with DeepLabV3

Deep Learning Homework 2 — Tel Aviv University

Fine-tuning torchvision's pretrained DeepLabV3 with a ResNet-50 backbone on Cityscapes. The project covers the architecture, training procedure, segmentation metrics, an inference-resolution comparison, and qualitative predictions.

**[View the notebook with training outputs and example predictions](hw2.ipynb).**

## Results

The best checkpoint reached **71.73% mean IoU** and **94.89% pixel accuracy** on the 500-image Cityscapes validation set after one epoch of linear probing and 16 epochs of full fine-tuning on a Kaggle Tesla T4.

| Validation mIoU | 512 × 1024 input | 768 × 1536 input |
| --- | ---: | ---: |
| Earlier model | 66.6% | 70.2% |
| Final model | 69.2% | 71.7% |

All four results in the resolution comparison use the same validation images and original-resolution (1024 × 2048) annotations. The larger inference resolution improved the final model by approximately 2.5 percentage points. These are validation results, not independent test-set scores.

## Training approach

- Map Cityscapes labels to the 19 evaluation classes, ignoring void pixels.
- Replace the final classifiers in both pretrained heads.
- Train only the new classifiers for the first epoch, then fine-tune the entire network with a lower learning rate for the backbone.
- Use SGD with momentum, polynomial learning-rate decay, mixed precision, and frozen BatchNorm running statistics.
- Apply random scaling, cropping and horizontal flipping during training.
- Select the checkpoint with the highest validation mIoU and evaluate logits at the original annotation resolution.

## Reproducing the results

The notebook includes outputs from the original training run, so the results can be viewed directly on GitHub without downloading the dataset or running any code. The original logs and figures were restored into the reorganized notebook; original execution counters are not available.

### Local evaluation

Install the dependencies using [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run jupyter lab hw2.ipynb
```

Run these commands from this directory using Python 3.13. Download Cityscapes from its [official website](https://www.cityscapes-dataset.com/) according to its access requirements, and extract the fine annotations and RGB images into this structure:

```text
data/cityscapes/
├── gtFine/
│   ├── train/
│   └── val/
└── leftImg8bit/
    ├── train/
    └── val/
```

Local execution evaluates a saved checkpoint instead of training. Place `best.pt` and `history.json` together in a run directory and set `LOCAL_RUN` in the setup cell to that path (the default is `runs/2026-12-21/`). The dataset and model weights are not included in Git.

### Training on Kaggle

Open or upload the notebook on Kaggle, attach the Cityscapes dataset, enable a CUDA GPU and internet access for the pretrained weights, and leave `TRAIN = True` in the setup cell.

The notebook trains and writes checkpoints, training history, and figures to `/kaggle/working`. A four-hour time budget reserves time for final evaluation and plotting. To evaluate a previously trained checkpoint on Kaggle instead, set `TRAIN = False` and attach exactly one saved run that contains both `best.pt` and `history.json`.

If using the Kaggle CLI, adjust the notebook ID and dataset source in `kernel-metadata.json` for your own account and dataset access, then run:

```bash
KERNEL="your-username/your-notebook-slug"
kaggle kernels push
kaggle kernels status "$KERNEL"
kaggle kernels output "$KERNEL" -p runs/new
```

### Run artifacts

| File | Description |
| --- | --- |
| `probe.pt` | Checkpoint after linear probing |
| `best.pt` | Checkpoint with the highest validation mIoU |
| `history.json` | Epoch-by-epoch loss, mIoU, pixel accuracy and elapsed time |
| `training_curves.png` | Training loss and validation mIoU |
| `predictions.png` | Three example predictions with their ground-truth masks |

## References

- [Assignment](DL-hw-2.pdf)
- Chen et al., [Rethinking Atrous Convolution for Semantic Image Segmentation](https://arxiv.org/abs/1706.05587) ([PDF](Dl-article-hw-2.pdf))
- [Cityscapes](https://www.cityscapes-dataset.com/)
