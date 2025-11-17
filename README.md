# ShearletClassifier

MobileNetV3-based wafer map classifier for the WM-811K dataset using PyTorch Lightning.

## Prerequisites

- Python 3.9+
- Install dependencies (Lightning pulls PyTorch and torchvision; add extras if needed):

```bash
pip install lightning torch torchvision pandas scikit-learn
```

- Place the WM-811K pickle at `data/LSWMD.pkl` 

## Training

`train.py` wraps everything, including preprocessing, dataloaders, Lightning trainer, checkpointing, and a final confusion matrix over the held-out `Test` split.

```bash
python train.py \
  --data-path data/LSWMD.pkl \
  --batch-size 128 \
  --num-workers 8 \
  --val-fraction 0.1 \
  --max-epochs 15 \
  --devices 1 \
  --precision 32 \
  --limit-samples 2000   # optional cap per split for a quick dry run
```

Key behavior:
- Samples with labels like `none`, `[]`, or empty strings are dropped automatically for both training and inference.
- Train/val/test sets follow the dataset’s `trianTestLabel` column; `val_fraction` is carved from the original "Training" subset.
- Adjust hold-out size by passing `--val-fraction` (set to `0.0` to disable validation entirely).
- The script prints the confusion matrix and scikit-learn classification report after `trainer.predict`.

Checkpoints and logs go to `artifacts/`. Use `--freeze-backbone` to keep MobileNet features frozen for few-shot fine-tuning.

## Inference / Evaluation

Use `inference.py` to load a Lightning checkpoint and evaluate on any split (`train`, `val`, or `test`), or to score a custom pickle file with the same WM-811K schema:

```bash
python inference.py \
  --checkpoint artifacts/wm811k/version_0/checkpoints/last.ckpt \
  --split test \
  --batch-size 128 \
  --image-size 224
```

Custom dataset (no `trianTestLabel` column needed) via `--predict-data`:

```bash
python inference.py \
  --checkpoint path/to/best.ckpt \
  --predict-data path/to/custom_samples.pkl
```

The script reuses the same preprocessing pipeline, filters unlabeled wafers, and prints the confusion matrix plus classification report for the requested split.

## Project Structure

- `src/data_module.py` – LightningDataModule for WM-811K, handling filtering, splitting, transforms.
- `src/models/mobilenet_module.py` – MobileNetV3 LightningModule with optional backbone freezing and class weighting.
- `train.py` – CLI for training/evaluation with confusion matrix output.
- `inference.py` – CLI for checkpoint-based inference with confusion matrix output.
