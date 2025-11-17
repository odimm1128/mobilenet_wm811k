from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import lightning as L
import torch
import torch.nn.functional as F
from torch import nn
from torchmetrics.classification import Accuracy, F1Score
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class MobileNetV3Classifier(L.LightningModule):
    """Transfer-learning wrapper around torchvision's MobileNetV3."""

    def __init__(
        self,
        num_classes: int,
        class_names: Optional[Sequence[str]] = None,
        lr: float = 2e-4,
        weight_decay: float = 1e-4,
        label_smoothing: float = 0.0,
        class_weights: Optional[Sequence[float]] = None,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["class_weights"])

        weights = MobileNet_V3_Large_Weights.DEFAULT
        self.backbone = mobilenet_v3_large(weights=weights)
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)

        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        self.class_names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]
        self.learning_rate = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self._class_weights = (
            torch.tensor(class_weights, dtype=torch.float32) if class_weights is not None else None
        )

        self.train_accuracy = Accuracy(task="multiclass", num_classes=num_classes)
        self.val_accuracy = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_accuracy = Accuracy(task="multiclass", num_classes=num_classes)
        self.test_f1 = F1Score(task="multiclass", num_classes=num_classes, average="macro")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _shared_step(self, batch, batch_idx: int, stage: str):
        images, targets = batch
        logits = self(images)
        weight = self._class_weights.to(logits.device) if self._class_weights is not None else None
        loss = F.cross_entropy(
            logits,
            targets,
            weight=weight,
            label_smoothing=self.label_smoothing if stage == "train" else 0.0,
        )
        preds = torch.argmax(logits, dim=1)
        return loss, preds, targets

    def training_step(self, batch, batch_idx: int):
        loss, preds, targets = self._shared_step(batch, batch_idx, stage="train")
        self.train_accuracy(preds, targets)
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("train/acc", self.train_accuracy, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx: int):
        loss, preds, targets = self._shared_step(batch, batch_idx, stage="val")
        self.val_accuracy(preds, targets)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("val/acc", self.val_accuracy, prog_bar=True, on_step=False, on_epoch=True)

    def test_step(self, batch, batch_idx: int):
        loss, preds, targets = self._shared_step(batch, batch_idx, stage="test")
        self.test_accuracy(preds, targets)
        self.test_f1(preds, targets)
        self.log("test/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test/acc", self.test_accuracy, prog_bar=True, on_step=False, on_epoch=True)
        self.log("test/f1", self.test_f1, prog_bar=False, on_step=False, on_epoch=True)

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        images, targets = batch
        logits = self(images)
        preds = torch.argmax(logits, dim=1)
        return {"preds": preds, "targets": targets, "logits": logits}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        t_max = self.trainer.max_epochs if self.trainer and self.trainer.max_epochs else 1
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
