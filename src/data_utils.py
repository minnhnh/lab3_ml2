"""Shared dataset loading utilities for the Classification I labwork."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split


TEST_SIZE = 0.20
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetBundle:
    """Feature matrix, target vector, and class names for one dataset."""

    name: str
    display_name: str
    X: pd.DataFrame
    y: pd.Series
    class_names: tuple[str, ...]


@dataclass(frozen=True)
class DatasetSplit:
    """One fixed train-test split represented by original row indices."""

    dataset: DatasetBundle
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]

    @property
    def X_train(self) -> pd.DataFrame:
        return self.dataset.X.loc[list(self.train_indices)].copy()

    @property
    def X_test(self) -> pd.DataFrame:
        return self.dataset.X.loc[list(self.test_indices)].copy()

    @property
    def y_train(self) -> pd.Series:
        return self.dataset.y.loc[list(self.train_indices)].copy()

    @property
    def y_test(self) -> pd.Series:
        return self.dataset.y.loc[list(self.test_indices)].copy()


def load_classification_datasets() -> dict[str, DatasetBundle]:
    """Load both datasets from scikit-learn without modifying their values."""
    digits = load_digits(as_frame=True)
    breast_cancer = load_breast_cancer(as_frame=True)

    return {
        "digits": DatasetBundle(
            name="digits",
            display_name="Digits",
            X=digits.data.copy(),
            y=digits.target.astype(int).rename("target").copy(),
            class_names=tuple(str(name) for name in digits.target_names),
        ),
        "breast_cancer": DatasetBundle(
            name="breast_cancer",
            display_name="Breast Cancer Wisconsin Diagnostic",
            X=breast_cancer.data.copy(),
            y=breast_cancer.target.astype(int).rename("target").copy(),
            class_names=tuple(str(name) for name in breast_cancer.target_names),
        ),
    }


def create_stratified_split(
    dataset: DatasetBundle,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> DatasetSplit:
    """Create the shared split without fitting preprocessing to any samples."""
    all_indices = dataset.X.index.to_numpy()
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=random_state,
        stratify=dataset.y.loc[all_indices],
    )
    return DatasetSplit(
        dataset=dataset,
        train_indices=tuple(int(index) for index in train_indices),
        test_indices=tuple(int(index) for index in test_indices),
    )


def load_saved_split(
    dataset: DatasetBundle,
    index_path: str | Path,
) -> DatasetSplit:
    """Reconstruct a split from the shared index file instead of splitting again."""
    table = pd.read_csv(index_path)
    required_columns = {"dataset", "split", "split_position", "row_index"}
    missing_columns = required_columns - set(table.columns)
    if missing_columns:
        raise ValueError(f"Split index file is missing columns: {missing_columns}.")

    dataset_rows = table.loc[table["dataset"] == dataset.name].copy()
    if dataset_rows.empty:
        raise ValueError(f"No saved split found for {dataset.name}.")

    saved_indices: dict[str, tuple[int, ...]] = {}
    for split_name in ("train", "test"):
        split_rows = dataset_rows.loc[dataset_rows["split"] == split_name]
        split_rows = split_rows.sort_values("split_position")
        expected_positions = list(range(len(split_rows)))
        if split_rows["split_position"].astype(int).tolist() != expected_positions:
            raise ValueError(
                f"Invalid split positions for {dataset.name} {split_name}."
            )
        saved_indices[split_name] = tuple(
            int(index) for index in split_rows["row_index"]
        )

    source_indices = set(int(index) for index in dataset.X.index)
    train_set = set(saved_indices["train"])
    test_set = set(saved_indices["test"])
    if train_set & test_set or train_set | test_set != source_indices:
        raise ValueError(f"Invalid saved split coverage for {dataset.name}.")

    return DatasetSplit(
        dataset=dataset,
        train_indices=saved_indices["train"],
        test_indices=saved_indices["test"],
    )
