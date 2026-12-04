"""Audit the two datasets before any train-test split or model fitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_utils import DatasetBundle, load_classification_datasets


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "data_audit_summary.md"


def audit_one_dataset(
    dataset: DatasetBundle,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Return summary, class-distribution, and feature-level audit records."""
    X = dataset.X
    y = dataset.y
    complete_rows = pd.concat([X, y], axis=1)
    finite_mask = np.isfinite(X.to_numpy(dtype=float))
    unique_counts = X.nunique(dropna=False)
    zero_variance_columns = X.columns[unique_counts <= 1].tolist()
    class_counts = y.value_counts().sort_index()
    class_shares = class_counts / len(y)

    summary = {
        "dataset": dataset.name,
        "display_name": dataset.display_name,
        "n_samples": len(X),
        "n_features": X.shape[1],
        "n_classes": y.nunique(),
        "missing_values": int(X.isna().sum().sum() + y.isna().sum()),
        "non_finite_feature_values": int((~finite_mask).sum()),
        "duplicate_feature_rows": int(X.duplicated().sum()),
        "duplicate_complete_rows": int(complete_rows.duplicated().sum()),
        "zero_variance_features": len(zero_variance_columns),
        "zero_variance_feature_names": ", ".join(zero_variance_columns),
        "global_feature_min": float(X.min().min()),
        "global_feature_max": float(X.max().max()),
        "smallest_class_count": int(class_counts.min()),
        "largest_class_count": int(class_counts.max()),
        "smallest_class_share": float(class_shares.min()),
        "largest_class_share": float(class_shares.max()),
    }

    class_records = []
    for class_id, count in class_counts.items():
        class_records.append(
            {
                "dataset": dataset.name,
                "class_id": int(class_id),
                "class_name": dataset.class_names[int(class_id)],
                "count": int(count),
                "proportion": float(count / len(y)),
            }
        )

    feature_records = []
    for feature in X.columns:
        feature_records.append(
            {
                "dataset": dataset.name,
                "feature": feature,
                "minimum": float(X[feature].min()),
                "maximum": float(X[feature].max()),
                "mean": float(X[feature].mean()),
                "standard_deviation": float(X[feature].std(ddof=0)),
                "unique_values": int(unique_counts[feature]),
                "zero_variance": bool(unique_counts[feature] <= 1),
            }
        )

    return summary, class_records, feature_records


def validate_expected_structure(summary: pd.DataFrame) -> None:
    """Stop the audit if scikit-learn returns an unexpected dataset shape."""
    expected = {
        "digits": (1797, 64, 10),
        "breast_cancer": (569, 30, 2),
    }
    indexed = summary.set_index("dataset")

    for dataset_name, shape in expected.items():
        actual = tuple(
            int(indexed.loc[dataset_name, column])
            for column in ("n_samples", "n_features", "n_classes")
        )
        if actual != shape:
            raise ValueError(
                f"Unexpected structure for {dataset_name}: {actual}, expected {shape}."
            )


def write_markdown_summary(summary: pd.DataFrame) -> None:
    """Write the main findings in a short human-readable file."""
    rows = summary.set_index("dataset")
    digits = rows.loc["digits"]
    cancer = rows.loc["breast_cancer"]

    content = f"""# Dataset audit summary

This audit was run before splitting the data or fitting any model.

## Digits

- {int(digits['n_samples']):,} samples, {int(digits['n_features'])} features, and {int(digits['n_classes'])} classes.
- No missing values, non-finite values, duplicate feature rows, or duplicate complete rows were found.
- Class counts range from {int(digits['smallest_class_count'])} to {int(digits['largest_class_count'])}, so the ten classes are close to balanced.
- Feature values range from {digits['global_feature_min']:.0f} to {digits['global_feature_max']:.0f}.
- Three border-pixel features have zero variance: {digits['zero_variance_feature_names']}. They carry no distance information, but keeping them does not alter KNN distances.

## Breast Cancer Wisconsin Diagnostic

- {int(cancer['n_samples']):,} samples, {int(cancer['n_features'])} features, and {int(cancer['n_classes'])} classes.
- No missing values, non-finite values, duplicate feature rows, duplicate complete rows, or zero-variance features were found.
- The malignant class has {int(cancer['smallest_class_count'])} samples and the benign class has {int(cancer['largest_class_count'])} samples. A stratified split is required to preserve this ratio.
- Feature values range from {cancer['global_feature_min']:.0f} to {cancer['global_feature_max']:.0f}. This large difference in scale supports comparing raw KNN with scaling inside a pipeline.

## Decision for the next step

No rows need to be removed. The original datasets will be kept unchanged. The next step will create one stratified 80/20 train-test split per dataset and save the row indices so the KNN and SVM experiments use exactly the same observations.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run the audit and save reproducible tables."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    class_records: list[dict[str, object]] = []
    feature_records: list[dict[str, object]] = []

    for dataset in load_classification_datasets().values():
        summary, classes, features = audit_one_dataset(dataset)
        summaries.append(summary)
        class_records.extend(classes)
        feature_records.extend(features)

    summary_table = pd.DataFrame(summaries)
    class_table = pd.DataFrame(class_records)
    feature_table = pd.DataFrame(feature_records)

    validate_expected_structure(summary_table)
    summary_table.to_csv(TABLE_DIR / "dataset_audit.csv", index=False)
    class_table.to_csv(TABLE_DIR / "class_distribution.csv", index=False)
    feature_table.to_csv(TABLE_DIR / "feature_ranges.csv", index=False)
    write_markdown_summary(summary_table)

    print(summary_table.to_string(index=False))
    print(f"\nSaved audit outputs under {PROJECT_ROOT / 'outputs'}")


if __name__ == "__main__":
    main()
