from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.metrics import classification_report, confusion_matrix

from src.data_module import WM811KDataModule
from src.models.mobilenet_module import MobileNetV3Classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a MobileNetV3 classifier on WM-811K.")
    parser.add_argument("--data-path", type=str, default="data/LSWMD.pkl")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", type=str, default="32")
    parser.add_argument("--limit-samples", type=int, default=None, help="Optional limit per split for quicker runs.")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--accumulate-grad-batches", type=int, default=1)
    return parser.parse_args()


def build_confusion_summary(predictions: List[dict], class_names: List[str]) -> str:
    if not predictions:
        return "No predictions available to build a confusion matrix."
    preds = torch.cat([item["preds"] for item in predictions]).cpu().numpy()
    targets = torch.cat([item["targets"] for item in predictions]).cpu().numpy()
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    report = classification_report(targets, preds, target_names=class_names, zero_division=0)

    header = "Confusion Matrix:\n"
    col_width = max(9, max(len(name) for name in class_names) + 2)
    header_line = " " * col_width + "".join(name.center(col_width) for name in class_names)
    rows = []
    for idx, row in enumerate(cm):
        row_label = class_names[idx].ljust(col_width)
        row_values = "".join(f"{val:^{col_width}d}" for val in row)
        rows.append(f"{row_label}{row_values}")
    matrix_block = "\n".join([header_line] + rows)
    return f"{header}{matrix_block}\n\nClassification Report:\n{report}"


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    datamodule = WM811KDataModule(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=args.val_fraction,
        image_size=args.image_size,
        seed=args.seed,
        max_samples_per_split=args.limit_samples,
    )
    datamodule.prepare_data()
    datamodule.setup("fit")

    class_weights = datamodule.class_weights
    model = MobileNetV3Classifier(
        num_classes=datamodule.num_classes,
        class_names=datamodule.class_names,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        class_weights=class_weights.tolist() if class_weights is not None else None,
        freeze_backbone=args.freeze_backbone,
    )

    logs_dir = Path(args.output_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    has_val = datamodule._val_dataset is not None and len(datamodule._val_dataset) > 0  # type: ignore[attr-defined]
    monitor_metric = "val/acc" if has_val else "train/acc"
    metric_key = monitor_metric.replace("/", "_")
    checkpoint = ModelCheckpoint(
        monitor=monitor_metric,
        mode="max",
        filename="mobilenetv3-{epoch:02d}-{" + metric_key + ":.3f}",
        save_last=True,
    )
    callbacks = [checkpoint, LearningRateMonitor(logging_interval="epoch")]

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices=args.devices,
        precision=args.precision,
        default_root_dir=str(logs_dir),
        logger=CSVLogger(save_dir=str(logs_dir), name="wm811k"),
        callbacks=callbacks,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=25,
    )

    trainer.fit(model, datamodule=datamodule)
    trainer.test(model, datamodule=datamodule, ckpt_path="best")

    datamodule.set_prediction_split("test")
    predictions = trainer.predict(model, datamodule=datamodule, ckpt_path="best")
    confusion_summary = build_confusion_summary(predictions, datamodule.class_names)
    print(confusion_summary)


if __name__ == "__main__":
    main()
