from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import lightning as L
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


_DEFAULT_EXCLUDED = {"none", "[]", ""}


def _repeat_to_three_channels(tensor: torch.Tensor) -> torch.Tensor:
    """Repeat single-channel wafer map to 3 channels for MobileNet input."""
    return tensor.repeat(3, 1, 1)


def _unwrap_value(value: object) -> Optional[str]:
    """Flattens nested arrays/lists that store scalar metadata."""
    current = value
    while isinstance(current, (list, tuple, np.ndarray)) and len(current) > 0:
        current = current[0]
    if current is None:
        return None
    as_str = str(current).strip()
    return as_str if as_str else None


@dataclass
class _SplitDataFrames:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


class WM811KDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        label_to_index: Dict[str, int],
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        super().__init__()
        self.df = dataframe.reset_index(drop=True)
        self.label_to_index = label_to_index
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wafer_map = np.array(row["waferMap"], dtype=np.float32)
        tensor = torch.from_numpy(wafer_map).unsqueeze(0) / 2.0  # scale to [0, 1]
        if self.transform is not None:
            tensor = self.transform(tensor)
        label_name = row["label"]
        return tensor, self.label_to_index[label_name]


class WM811KDataModule(L.LightningDataModule):
    """LightningDataModule that wraps the WM-811K wafer map dataset."""

    def __init__(
        self,
        data_path: str = "data/LSWMD.pkl",
        batch_size: int = 64,
        num_workers: int = 4,
        val_fraction: float = 0.1,
        image_size: int = 224,
        seed: int = 42,
        exclude_labels: Optional[Sequence[str]] = None,
        max_samples_per_split: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.data_path = Path(data_path)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_fraction = max(0.0, min(0.5, val_fraction))
        self.image_size = image_size
        self.seed = seed
        exclude = exclude_labels or tuple(_DEFAULT_EXCLUDED)
        self._excluded = {label.lower() for label in exclude}
        self.max_samples_per_split = max_samples_per_split

        self.class_names: List[str] = []
        self.label_to_index: Dict[str, int] = {}
        self._class_weights: Optional[torch.Tensor] = None
        self.prediction_split: str = "test"

        self._train_dataset: Optional[WM811KDataset] = None
        self._val_dataset: Optional[WM811KDataset] = None
        self._test_dataset: Optional[WM811KDataset] = None

        self._train_transform = transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(30, interpolation=InterpolationMode.BILINEAR),
                transforms.Resize(
                    (self.image_size, self.image_size),
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                transforms.Lambda(_repeat_to_three_channels),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )
        self._eval_transform = transforms.Compose(
            [
                transforms.Resize(
                    (self.image_size, self.image_size),
                    interpolation=InterpolationMode.BILINEAR,
                    antialias=True,
                ),
                transforms.Lambda(_repeat_to_three_channels),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def class_weights(self) -> Optional[torch.Tensor]:
        return self._class_weights

    def prepare_data(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.data_path}")

    def setup(self, stage: Optional[str] = None) -> None:
        if self._train_dataset is not None:
            return

        df = self._load_dataframe()
        if df.empty:
            raise RuntimeError("No labeled samples available after filtering.")

        self.class_names = sorted(df["label"].unique())
        self.label_to_index = {label: idx for idx, label in enumerate(self.class_names)}

        splits = self._split_dataframe(df)
        self._class_weights = self._compute_class_weights(splits.train)

        self._train_dataset = WM811KDataset(
            splits.train, self.label_to_index, transform=self._train_transform
        )
        self._val_dataset = WM811KDataset(
            splits.val, self.label_to_index, transform=self._eval_transform
        )
        self._test_dataset = WM811KDataset(
            splits.test, self.label_to_index, transform=self._eval_transform
        )

    def _load_dataframe(
        self, path: Optional[Path] = None, *, require_split: bool = True
    ) -> pd.DataFrame:
        data_path = path or self.data_path
        df = pd.read_pickle(data_path)
        required_columns = {"waferMap", "failureType"}
        if require_split:
            required_columns.add("trianTestLabel")
        missing = required_columns - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns {missing} in {data_path}")

        selected_cols = list(required_columns)
        df = df[selected_cols].copy()
        df["label"] = df["failureType"].map(_unwrap_value)
        df = df[df["label"].notna()]
        df["label_lower"] = df["label"].str.lower()
        df = df[~df["label_lower"].isin(self._excluded)]
        df = df.drop(columns=["label_lower"])

        if require_split:
            df["split"] = df["trianTestLabel"].map(_unwrap_value)
            df = df[df["split"].isin(["Training", "Test"])]

            if self.max_samples_per_split is not None:
                sampled_frames = []
                for split_name, split_df in df.groupby("split"):
                    limit = min(len(split_df), self.max_samples_per_split)
                    sampled_frames.append(
                        split_df.sample(
                            n=limit, random_state=self.seed, replace=False
                        ).reset_index(drop=True)
                    )
                if sampled_frames:
                    df = pd.concat(sampled_frames, ignore_index=True)

            return df[["waferMap", "label", "split"]].reset_index(drop=True)

        return df[["waferMap", "label"]].reset_index(drop=True)

    def _split_dataframe(self, df: pd.DataFrame) -> _SplitDataFrames:
        train_df = df[df["split"] == "Training"].copy()
        test_df = df[df["split"] == "Test"].copy()

        if train_df.empty or test_df.empty:
            raise RuntimeError("Training or test split is empty after filtering.")

        train_df = train_df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        val_size = int(len(train_df) * self.val_fraction)
        if 0 < val_size < len(train_df):
            val_df = train_df.iloc[:val_size].reset_index(drop=True)
            train_df = train_df.iloc[val_size:].reset_index(drop=True)
        else:
            val_df = train_df.iloc[:0].copy()

        # Minimize carried columns to reduce memory pressure.
        keep_cols = ["waferMap", "label"]
        train_df = train_df[keep_cols]
        val_df = val_df[keep_cols]
        test_df = test_df[keep_cols]

        return _SplitDataFrames(train=train_df, val=val_df, test=test_df)

    def _compute_class_weights(self, train_df: pd.DataFrame) -> Optional[torch.Tensor]:
        counts = train_df["label"].value_counts()
        if counts.empty:
            return None
        max_count = counts.max()
        weights = [max_count / counts.get(label, max_count) for label in self.class_names]
        return torch.tensor(weights, dtype=torch.float32)

    def load_prediction_dataframe(self, data_path: str) -> pd.DataFrame:
        """Load a pickle file for inference-only workflows (no split column required)."""
        return self._load_dataframe(Path(data_path), require_split=False)

    def set_prediction_split(self, split: str) -> None:
        normalized = split.lower()
        if normalized not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")
        self.prediction_split = normalized

    def _dataloader_for(self, dataset: Optional[WM811KDataset], shuffle: bool) -> DataLoader:
        if dataset is None:
            raise RuntimeError("Dataset not initialized. Did you call setup()?")
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader_for(self._train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._dataloader_for(self._val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._dataloader_for(self._test_dataset, shuffle=False)

    def predict_dataloader(self) -> DataLoader:
        if self.prediction_split == "train":
            dataset = self._train_dataset
        elif self.prediction_split == "val":
            dataset = self._val_dataset
        else:
            dataset = self._test_dataset
        return self._dataloader_for(dataset, shuffle=False)
