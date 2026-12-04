"""Compare raw-feature KNN for k values from 1 through 31."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from src.data_utils import load_classification_datasets, load_saved_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
SPLIT_INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
FOLD_ASSIGNMENT_PATH = TABLE_DIR / "knn_cv_fold_assignments.csv"
BASELINE_PATH = TABLE_DIR / "knn_baseline_summary.csv"
FOLD_RESULT_PATH = TABLE_DIR / "knn_k_sweep_cv_folds.csv"
SUMMARY_TABLE_PATH = TABLE_DIR / "knn_k_sweep_summary.csv"
SELECTION_PATH = TABLE_DIR / "knn_k_selection.csv"
FIGURE_PATH = FIGURE_DIR / "knn_k_sweep.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_k_sweep_summary.md"

K_VALUES = tuple(range(1, 32))


def load_validation_folds(dataset_name: str, train_index: pd.Index) -> np.ndarray:
    """Align the saved fold number with the saved order of training rows."""
    assignments = pd.read_csv(FOLD_ASSIGNMENT_PATH)
    assignments = assignments.loc[assignments["dataset"] == dataset_name]
    if assignments["row_index"].duplicated().any():
        raise ValueError(f"Duplicate fold assignments for {dataset_name}.")

    fold_by_row = assignments.set_index("row_index")["validation_fold"]
    fold_numbers = train_index.to_series().map(fold_by_row)
    if fold_numbers.isna().any():
        raise ValueError(f"Missing fold assignments for {dataset_name}.")
    if set(fold_numbers.astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError(f"Unexpected fold labels for {dataset_name}.")
    return fold_numbers.astype(int).to_numpy()


def run_dataset_sweep(
    dataset_name: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run every k value on the same five stored validation folds."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    validation_folds = load_validation_folds(dataset_name, X_train.index)

    fold_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []

    for k_value in K_VALUES:
        k_start = perf_counter()
        current_folds: list[dict[str, object]] = []

        for fold_number in range(1, 6):
            validation_mask = validation_folds == fold_number
            fit_mask = ~validation_mask
            model = KNeighborsClassifier(n_neighbors=k_value)

            fit_start = perf_counter()
            model.fit(X_train.loc[fit_mask], y_train.loc[fit_mask])
            fit_seconds = perf_counter() - fit_start

            predict_start = perf_counter()
            predictions = model.predict(X_train.loc[validation_mask])
            predict_seconds = perf_counter() - predict_start
            accuracy = accuracy_score(y_train.loc[validation_mask], predictions)

            record = {
                "dataset": dataset_name,
                "k": k_value,
                "fold": fold_number,
                "fit_samples": int(fit_mask.sum()),
                "validation_samples": int(validation_mask.sum()),
                "accuracy": float(accuracy),
                "classification_error": float(1.0 - accuracy),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
            }
            current_folds.append(record)
            fold_records.append(record)

        current_table = pd.DataFrame(current_folds)
        summary_records.append(
            {
                "dataset": dataset_name,
                "k": k_value,
                "mean_accuracy": float(current_table["accuracy"].mean()),
                "std_accuracy": float(current_table["accuracy"].std(ddof=1)),
                "mean_classification_error": float(
                    current_table["classification_error"].mean()
                ),
                "std_classification_error": float(
                    current_table["classification_error"].std(ddof=1)
                ),
                "minimum_fold_error": float(
                    current_table["classification_error"].min()
                ),
                "maximum_fold_error": float(
                    current_table["classification_error"].max()
                ),
                "runtime_seconds": perf_counter() - k_start,
                "test_set_used": False,
            }
        )

    return fold_records, summary_records


def select_best_k(summary_table: pd.DataFrame) -> pd.DataFrame:
    """Select the lowest mean error, using smaller k to resolve exact ties."""
    selections: list[dict[str, object]] = []
    for dataset_name, rows in summary_table.groupby("dataset", sort=False):
        best = rows.sort_values(
            ["mean_classification_error", "k"],
            ascending=[True, True],
        ).iloc[0]
        selections.append(
            {
                "dataset": dataset_name,
                "selected_k": int(best["k"]),
                "mean_accuracy": float(best["mean_accuracy"]),
                "std_accuracy": float(best["std_accuracy"]),
                "mean_classification_error": float(
                    best["mean_classification_error"]
                ),
                "std_classification_error": float(
                    best["std_classification_error"]
                ),
                "selection_rule": "lowest mean CV error; smaller k breaks exact ties",
                "representation": "raw features",
                "test_set_used": False,
            }
        )
    return pd.DataFrame(selections)


def validate_against_baseline(summary_table: pd.DataFrame) -> None:
    """Confirm k=5 reproduces the baseline score on the stored folds."""
    baseline = pd.read_csv(BASELINE_PATH).set_index("dataset")
    k_five = summary_table.loc[summary_table["k"] == 5].set_index("dataset")
    for dataset_name in baseline.index:
        np.testing.assert_allclose(
            k_five.loc[dataset_name, "mean_accuracy"],
            baseline.loc[dataset_name, "mean_accuracy"],
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            k_five.loc[dataset_name, "mean_classification_error"],
            baseline.loc[dataset_name, "mean_classification_error"],
            rtol=0,
            atol=1e-12,
        )


def plot_error_curves(summary_table: pd.DataFrame, selection: pd.DataFrame) -> None:
    """Plot mean classification error and fold-to-fold variation."""
    labels = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    colors = {
        "digits": "#2f6f9f",
        "breast_cancer": "#b44d3a",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)

    for axis, dataset_name in zip(axes, ("digits", "breast_cancer")):
        rows = summary_table.loc[summary_table["dataset"] == dataset_name]
        best = selection.loc[selection["dataset"] == dataset_name].iloc[0]
        x_values = rows["k"].to_numpy()
        mean_error = rows["mean_classification_error"].to_numpy()
        std_error = rows["std_classification_error"].to_numpy()

        axis.plot(
            x_values,
            mean_error,
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            color=colors[dataset_name],
        )
        axis.fill_between(
            x_values,
            np.maximum(0.0, mean_error - std_error),
            mean_error + std_error,
            color=colors[dataset_name],
            alpha=0.14,
            label="mean ± one fold SD",
        )
        axis.scatter(
            [best["selected_k"]],
            [best["mean_classification_error"]],
            s=70,
            color="#111111",
            zorder=5,
            label=f"selected k = {int(best['selected_k'])}",
        )
        axis.set_title(labels[dataset_name])
        axis.set_xlabel("Number of neighbors k")
        axis.set_ylabel("Mean validation classification error")
        axis.set_xticks(range(1, 32, 2))
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)

    fig.suptitle("Raw-feature KNN over the saved five validation folds")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(selection: pd.DataFrame) -> None:
    """Record the chosen raw-feature k values and their current role."""
    rows = selection.set_index("dataset")
    digits = rows.loc["digits"]
    cancer = rows.loc["breast_cancer"]
    content = f"""# KNN neighbor sweep on raw features

Values from 1 through 31 were tested on the five validation folds saved during the baseline experiment. The test set was not used.

## Selected values

- Digits selected k = {int(digits['selected_k'])}, with mean validation accuracy {digits['mean_accuracy']:.4f} and classification error {digits['mean_classification_error']:.4f}.
- Breast Cancer Wisconsin Diagnostic selected k = {int(cancer['selected_k'])}, with mean validation accuracy {cancer['mean_accuracy']:.4f} and classification error {cancer['mean_classification_error']:.4f}.

The rule selects the lowest mean cross-validation error. An exact tie is resolved with the smaller k. These values describe only the raw-feature experiment; scaling, PCA, and SVD may lead to different choices later.

The k = 5 rows reproduce the earlier baseline results exactly, confirming that both experiments used the same training observations and validation folds.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run the full neighbor sweep and save tables and a comparison figure."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fold_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []

    for dataset_name in ("digits", "breast_cancer"):
        folds, summaries = run_dataset_sweep(dataset_name)
        fold_records.extend(folds)
        summary_records.extend(summaries)

    fold_table = pd.DataFrame(fold_records)
    summary_table = pd.DataFrame(summary_records)
    selection = select_best_k(summary_table)
    validate_against_baseline(summary_table)

    fold_table.to_csv(FOLD_RESULT_PATH, index=False)
    summary_table.to_csv(SUMMARY_TABLE_PATH, index=False)
    selection.to_csv(SELECTION_PATH, index=False)
    plot_error_curves(summary_table, selection)
    write_summary(selection)

    columns = [
        "dataset",
        "selected_k",
        "mean_accuracy",
        "mean_classification_error",
    ]
    print(selection[columns].to_string(index=False))
    print("\nk = 5 matches the baseline exactly. The test set was not used.")


if __name__ == "__main__":
    main()
