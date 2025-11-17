from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import lightning as L
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.data_module import WM811KDataModule, WM811KDataset
from src.models.mobilenet_module import MobileNetV3Classifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference on WM-811K with a trained checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to a .ckpt file produced by train.py.")
    parser.add_argument("--data-path", type=str, default="data/LSWMD.pkl")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--precision", type=str, default="32")
    parser.add_argument("--limit-samples", type=int, default=None, help="Optional limit per split for debugging.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--predict-data",
        type=str,
        default=None,
        help="Optional pickle file to run inference on directly (no train/test split required).",
    )
    return parser.parse_args()


def format_confusion(predictions: List[dict], class_names: List[str]) -> str:
    if not predictions:
        return "No predictions available."
    preds = torch.cat([item["preds"] for item in predictions]).cpu().numpy()
    targets = torch.cat([item["targets"] for item in predictions]).cpu().numpy()
    cm = confusion_matrix(targets, preds, labels=list(range(len(class_names))))
    report = classification_report(targets, preds, target_names=class_names, zero_division=0)

    col_width = max(9, max(len(name) for name in class_names) + 2)
    header = " " * col_width + "".join(name.center(col_width) for name in class_names)
    lines = [header]
    for idx, row in enumerate(cm):
        label = class_names[idx].ljust(col_width)
        row_values = "".join(f"{val:^{col_width}d}" for val in row)
        lines.append(f"{label}{row_values}")
    matrix_block = "\n".join(lines)
    return f"Confusion Matrix:\n{matrix_block}\n\nClassification Report:\n{report}"


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    datamodule = WM811KDataModule(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_fraction=0.0,  # not needed for inference but keeps API consistent
        image_size=args.image_size,
        seed=args.seed,
        max_samples_per_split=args.limit_samples,
    )
    model = MobileNetV3Classifier.load_from_checkpoint(str(checkpoint_path))
    model.eval()

    trainer = L.Trainer(
        accelerator="auto",
        devices=args.devices,
        precision=args.precision,
        logger=False,
        enable_checkpointing=False,
    )

    if args.predict_data is not None:
        prediction_df = datamodule.load_prediction_dataframe(args.predict_data)
        label_to_index = {name: idx for idx, name in enumerate(model.class_names)}
        prediction_df = prediction_df[prediction_df["label"].isin(label_to_index)].reset_index(drop=True)
        if prediction_df.empty:
            raise RuntimeError("No usable samples found in the provided prediction pickle.")
        dataset = WM811KDataset(prediction_df, label_to_index, transform=datamodule._eval_transform)
        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        predictions = trainer.predict(model, dataloaders=dataloader)
        summary = format_confusion(predictions, model.class_names)
        print(summary)
        return

    datamodule.prepare_data()
    datamodule.setup("predict")
    datamodule.set_prediction_split(args.split)
    predictions = trainer.predict(model, datamodule=datamodule)
    summary = format_confusion(predictions, datamodule.class_names)
    print(summary)


if __name__ == "__main__":
    main()
