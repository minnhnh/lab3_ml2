"""Create and validate the shared train-test splits for KNN and SVM."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_utils import (
    RANDOM_STATE,
    TEST_SIZE,
    DatasetSplit,
    create_stratified_split,
    load_classification_datasets,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
DISTRIBUTION_PATH = TABLE_DIR / "split_class_distribution.csv"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "data_split_summary.md"


def validate_split(split: DatasetSplit) -> None:
    """Check coverage, overlap, and class preservation before saving indices."""
    source_indices = set(int(index) for index in split.dataset.X.index)
    train_indices = set(split.train_indices)
    test_indices = set(split.test_indices)

    if len(train_indices) != len(split.train_indices):
        raise ValueError(f"Duplicate training indices in {split.dataset.name}.")
    if len(test_indices) != len(split.test_indices):
        raise ValueError(f"Duplicate test indices in {split.dataset.name}.")
    if train_indices & test_indices:
        raise ValueError(f"Train-test overlap found in {split.dataset.name}.")
    if train_indices | test_indices != source_indices:
        raise ValueError(f"Split does not cover every row in {split.dataset.name}.")

    source_classes = set(int(value) for value in split.dataset.y.unique())
    if set(int(value) for value in split.y_train.unique()) != source_classes:
        raise ValueError(f"A class is absent from training data in {split.dataset.name}.")
    if set(int(value) for value in split.y_test.unique()) != source_classes:
        raise ValueError(f"A class is absent from test data in {split.dataset.name}.")


def index_records(split: DatasetSplit) -> list[dict[str, object]]:
    """Create rows that preserve both original index and split order."""
    records: list[dict[str, object]] = []
    for split_name, indices in (
        ("train", split.train_indices),
        ("test", split.test_indices),
    ):
        for position, row_index in enumerate(indices):
            class_id = int(split.dataset.y.loc[row_index])
            records.append(
                {
                    "dataset": split.dataset.name,
                    "split": split_name,
                    "split_position": position,
                    "row_index": row_index,
                    "class_id": class_id,
                    "class_name": split.dataset.class_names[class_id],
                }
            )
    return records


def distribution_records(split: DatasetSplit) -> list[dict[str, object]]:
    """Summarize class counts and proportions in full, train, and test data."""
    records: list[dict[str, object]] = []
    targets = {
        "full": split.dataset.y,
        "train": split.y_train,
        "test": split.y_test,
    }
    for split_name, target in targets.items():
        counts = target.value_counts().sort_index()
        for class_id, count in counts.items():
            records.append(
                {
                    "dataset": split.dataset.name,
                    "split": split_name,
                    "class_id": int(class_id),
                    "class_name": split.dataset.class_names[int(class_id)],
                    "count": int(count),
                    "proportion": float(count / len(target)),
                }
            )
    return records


def write_summary(splits: dict[str, DatasetSplit]) -> None:
    """Write a readable record of the fixed split and leakage checks."""
    digits = splits["digits"]
    cancer = splits["breast_cancer"]
    content = f"""# Shared train-test split

The split was created once with a test size of {TEST_SIZE:.0%}, stratification by the target, and random state {RANDOM_STATE}.

## Split sizes

- Digits has {len(digits.train_indices):,} training rows and {len(digits.test_indices):,} test rows.
- Breast Cancer Wisconsin Diagnostic has {len(cancer.train_indices):,} training rows and {len(cancer.test_indices):,} test rows.

## Leakage checks

- Training and test indices do not overlap.
- Every original row occurs exactly once in either training or test data.
- Every class is present in both parts of each dataset.
- No scaler, PCA, SVD, KNN, or SVM model was fitted while creating the split.
- The saved test rows must remain unused during model selection. Cross-validation will run only on the saved training rows.

The file `outputs/tables/data_split_indices.csv` is the shared source for both team members. Its `split_position` column preserves the generated row order.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Generate, validate, and save the common dataset partitions."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        name: create_stratified_split(dataset)
        for name, dataset in load_classification_datasets().items()
    }

    all_index_records: list[dict[str, object]] = []
    all_distribution_records: list[dict[str, object]] = []
    for split in splits.values():
        validate_split(split)
        all_index_records.extend(index_records(split))
        all_distribution_records.extend(distribution_records(split))

    index_table = pd.DataFrame(all_index_records)
    distribution_table = pd.DataFrame(all_distribution_records)
    index_table.to_csv(INDEX_PATH, index=False)
    distribution_table.to_csv(DISTRIBUTION_PATH, index=False)
    write_summary(splits)

    split_counts = index_table.groupby(["dataset", "split"]).size()
    print(split_counts.to_string())
    print(f"\nSaved shared indices to {INDEX_PATH}")


if __name__ == "__main__":
    main()
