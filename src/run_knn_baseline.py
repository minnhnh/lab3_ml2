"""Run the unscaled KNN baseline using only the saved training rows."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

# Some Windows installations cannot report physical cores to joblib. This
# baseline is sequential, so one worker also avoids an irrelevant warning.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from src.data_utils import RANDOM_STATE, load_classification_datasets, load_saved_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
SPLIT_INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
FOLD_RESULT_PATH = TABLE_DIR / "knn_baseline_cv_folds.csv"
SUMMARY_TABLE_PATH = TABLE_DIR / "knn_baseline_summary.csv"
FOLD_ASSIGNMENT_PATH = TABLE_DIR / "knn_cv_fold_assignments.csv"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_baseline_summary.md"

N_NEIGHBORS = 5
N_SPLITS = 5


def run_dataset_baseline(
    dataset_name: str,
) -> tuple[list[dict[str, object]], dict[str, object], list[dict[str, object]]]:
    """Evaluate raw-feature KNN and return fold, summary, and assignment records."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    fold_records: list[dict[str, object]] = []
    assignment_records: list[dict[str, object]] = []
    total_start = perf_counter()

    for fold_number, (fit_positions, validation_positions) in enumerate(
        cv.split(X_train, y_train),
        start=1,
    ):
        model = KNeighborsClassifier(n_neighbors=N_NEIGHBORS)

        fit_start = perf_counter()
        model.fit(X_train.iloc[fit_positions], y_train.iloc[fit_positions])
        fit_seconds = perf_counter() - fit_start

        predict_start = perf_counter()
        predictions = model.predict(X_train.iloc[validation_positions])
        predict_seconds = perf_counter() - predict_start

        accuracy = accuracy_score(y_train.iloc[validation_positions], predictions)
        fold_records.append(
            {
                "dataset": dataset_name,
                "fold": fold_number,
                "fit_samples": len(fit_positions),
                "validation_samples": len(validation_positions),
                "n_neighbors": N_NEIGHBORS,
                "scaling": "none",
                "accuracy": float(accuracy),
                "classification_error": float(1.0 - accuracy),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
        )

        for position in validation_positions:
            row_index = int(X_train.index[position])
            assignment_records.append(
                {
                    "dataset": dataset_name,
                    "row_index": row_index,
                    "validation_fold": fold_number,
                    "class_id": int(y_train.loc[row_index]),
                }
            )

    total_seconds = perf_counter() - total_start
    fold_table = pd.DataFrame(fold_records)
    summary = {
        "dataset": dataset_name,
        "training_samples": len(X_train),
        "n_features": X_train.shape[1],
        "n_neighbors": N_NEIGHBORS,
        "scaling": "none",
        "cv_method": "StratifiedKFold",
        "cv_folds": N_SPLITS,
        "cv_shuffle": True,
        "cv_random_state": RANDOM_STATE,
        "mean_accuracy": float(fold_table["accuracy"].mean()),
        "std_accuracy": float(fold_table["accuracy"].std(ddof=1)),
        "mean_classification_error": float(
            fold_table["classification_error"].mean()
        ),
        "std_classification_error": float(
            fold_table["classification_error"].std(ddof=1)
        ),
        "total_runtime_seconds": total_seconds,
        "test_set_used": False,
    }
    return fold_records, summary, assignment_records


def validate_fold_assignments(
    assignments: pd.DataFrame,
    expected_training_sizes: dict[str, int],
) -> None:
    """Verify every training row is validation data exactly once."""
    for dataset_name, expected_size in expected_training_sizes.items():
        rows = assignments.loc[assignments["dataset"] == dataset_name]
        if len(rows) != expected_size:
            raise ValueError(f"Incorrect CV assignment count for {dataset_name}.")
        if rows["row_index"].duplicated().any():
            raise ValueError(f"Repeated CV validation row for {dataset_name}.")
        if set(rows["validation_fold"]) != set(range(1, N_SPLITS + 1)):
            raise ValueError(f"Missing CV fold for {dataset_name}.")


def write_summary(summary_table: pd.DataFrame) -> None:
    """Write the baseline result and its limits in readable form."""
    rows = summary_table.set_index("dataset")
    digits = rows.loc["digits"]
    cancer = rows.loc["breast_cancer"]
    content = f"""# KNN baseline with raw features

KNN used 5 neighbors, uniform voting, Euclidean distance, and no feature scaling. Five stratified folds were created only from the saved training rows.

## Results

- Digits reached a mean validation accuracy of {digits['mean_accuracy']:.4f}, giving a mean classification error of {digits['mean_classification_error']:.4f}.
- Breast Cancer Wisconsin Diagnostic reached a mean validation accuracy of {cancer['mean_accuracy']:.4f}, giving a mean classification error of {cancer['mean_classification_error']:.4f}.

## Interpretation

This is only a reference result. The value of `k` has not been tuned, and the measurements have not been scaled. The effect of the very different Breast Cancer feature ranges will be checked in the scaling experiment.

The test rows were not used for fitting, prediction, parameter selection, or reporting these scores. Each training row appears in validation data exactly once across the five saved folds.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run both baselines and save all fold-level results."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fold_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []
    assignment_records: list[dict[str, object]] = []

    for dataset_name in ("digits", "breast_cancer"):
        folds, summary, assignments = run_dataset_baseline(dataset_name)
        fold_records.extend(folds)
        summary_records.append(summary)
        assignment_records.extend(assignments)

    fold_table = pd.DataFrame(fold_records)
    summary_table = pd.DataFrame(summary_records)
    assignment_table = pd.DataFrame(assignment_records)
    expected_sizes = dict(
        zip(summary_table["dataset"], summary_table["training_samples"])
    )
    validate_fold_assignments(assignment_table, expected_sizes)

    fold_table.to_csv(FOLD_RESULT_PATH, index=False)
    summary_table.to_csv(SUMMARY_TABLE_PATH, index=False)
    assignment_table.to_csv(FOLD_ASSIGNMENT_PATH, index=False)
    write_summary(summary_table)

    columns = [
        "dataset",
        "mean_accuracy",
        "std_accuracy",
        "mean_classification_error",
        "std_classification_error",
    ]
    print(summary_table[columns].to_string(index=False))
    print("\nThe saved test rows were not used.")


if __name__ == "__main__":
    main()
