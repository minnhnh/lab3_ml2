"""Compare raw, standardized, and min-max scaled KNN pipelines."""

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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.data_utils import load_classification_datasets, load_saved_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
SPLIT_INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
FOLD_ASSIGNMENT_PATH = TABLE_DIR / "knn_cv_fold_assignments.csv"
RAW_SWEEP_PATH = TABLE_DIR / "knn_k_sweep_summary.csv"
FOLD_RESULT_PATH = TABLE_DIR / "knn_scaling_cv_folds.csv"
SUMMARY_TABLE_PATH = TABLE_DIR / "knn_scaling_summary.csv"
SELECTION_PATH = TABLE_DIR / "knn_scaling_selection.csv"
OVERALL_SELECTION_PATH = TABLE_DIR / "knn_scaling_best.csv"
FIGURE_PATH = FIGURE_DIR / "knn_scaling_comparison.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_scaling_summary.md"

K_VALUES = tuple(range(1, 32))
SCALING_METHODS = ("none", "standard", "minmax")


def make_pipeline(scaling: str, k_value: int) -> Pipeline:
    """Build a fresh pipeline so preprocessing is fitted inside each fold."""
    scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    if scaling not in scalers:
        raise ValueError(f"Unknown scaling method: {scaling}.")
    return Pipeline(
        steps=[
            ("scaler", scalers[scaling]),
            ("knn", KNeighborsClassifier(n_neighbors=k_value)),
        ]
    )


def load_validation_folds(dataset_name: str, train_index: pd.Index) -> np.ndarray:
    """Return the stored validation-fold number in training-row order."""
    assignments = pd.read_csv(FOLD_ASSIGNMENT_PATH)
    assignments = assignments.loc[assignments["dataset"] == dataset_name]
    if assignments["row_index"].duplicated().any():
        raise ValueError(f"Duplicate fold assignments for {dataset_name}.")

    fold_by_row = assignments.set_index("row_index")["validation_fold"]
    fold_numbers = train_index.to_series().map(fold_by_row)
    if fold_numbers.isna().any():
        raise ValueError(f"Missing fold assignments for {dataset_name}.")
    return fold_numbers.astype(int).to_numpy()


def run_dataset_comparison(
    dataset_name: str,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Tune k separately for all three scaling choices on stored folds."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    validation_folds = load_validation_folds(dataset_name, X_train.index)
    fold_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []

    for scaling in SCALING_METHODS:
        for k_value in K_VALUES:
            combination_start = perf_counter()
            current_folds: list[dict[str, object]] = []

            for fold_number in range(1, 6):
                validation_mask = validation_folds == fold_number
                fit_mask = ~validation_mask
                pipeline = make_pipeline(scaling, k_value)

                fit_start = perf_counter()
                pipeline.fit(X_train.loc[fit_mask], y_train.loc[fit_mask])
                fit_seconds = perf_counter() - fit_start

                predict_start = perf_counter()
                predictions = pipeline.predict(X_train.loc[validation_mask])
                predict_seconds = perf_counter() - predict_start
                accuracy = accuracy_score(
                    y_train.loc[validation_mask],
                    predictions,
                )

                record = {
                    "dataset": dataset_name,
                    "scaling": scaling,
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
            total_predictions = int(current_table["validation_samples"].sum())
            total_errors = int(
                round(
                    (
                        current_table["classification_error"]
                        * current_table["validation_samples"]
                    ).sum()
                )
            )
            summary_records.append(
                {
                    "dataset": dataset_name,
                    "scaling": scaling,
                    "k": k_value,
                    "mean_accuracy": float(current_table["accuracy"].mean()),
                    "std_accuracy": float(current_table["accuracy"].std(ddof=1)),
                    "mean_classification_error": float(
                        current_table["classification_error"].mean()
                    ),
                    "std_classification_error": float(
                        current_table["classification_error"].std(ddof=1)
                    ),
                    "out_of_fold_predictions": total_predictions,
                    "out_of_fold_errors": total_errors,
                    "pooled_accuracy": float(
                        1.0 - total_errors / total_predictions
                    ),
                    "pooled_classification_error": float(
                        total_errors / total_predictions
                    ),
                    "runtime_seconds": perf_counter() - combination_start,
                    "test_set_used": False,
                }
            )

    return fold_records, summary_records


def select_per_scaler(summary_table: pd.DataFrame) -> pd.DataFrame:
    """Choose k independently within each dataset and scaling method."""
    selections: list[dict[str, object]] = []
    for (dataset_name, scaling), rows in summary_table.groupby(
        ["dataset", "scaling"],
        sort=False,
    ):
        best = rows.sort_values(
            ["pooled_classification_error", "k"],
            ascending=[True, True],
        ).iloc[0]
        selections.append(
            {
                "dataset": dataset_name,
                "scaling": scaling,
                "selected_k": int(best["k"]),
                "mean_accuracy": float(best["mean_accuracy"]),
                "std_accuracy": float(best["std_accuracy"]),
                "mean_classification_error": float(
                    best["mean_classification_error"]
                ),
                "std_classification_error": float(
                    best["std_classification_error"]
                ),
                "out_of_fold_predictions": int(best["out_of_fold_predictions"]),
                "out_of_fold_errors": int(best["out_of_fold_errors"]),
                "pooled_accuracy": float(best["pooled_accuracy"]),
                "pooled_classification_error": float(
                    best["pooled_classification_error"]
                ),
                "test_set_used": False,
            }
        )
    return pd.DataFrame(selections)


def select_overall_best(selection: pd.DataFrame) -> pd.DataFrame:
    """Choose the best scaler-k pair for each dataset using CV error only."""
    scaling_rank = {"none": 0, "standard": 1, "minmax": 2}
    ranked = selection.assign(
        scaling_rank=selection["scaling"].map(scaling_rank),
    )
    records: list[dict[str, object]] = []
    for dataset_name, rows in ranked.groupby("dataset", sort=False):
        best = rows.sort_values(
            ["pooled_classification_error", "scaling_rank", "selected_k"],
            ascending=[True, True, True],
        ).iloc[0]
        records.append(
            {
                "dataset": dataset_name,
                "selected_scaling": best["scaling"],
                "selected_k": int(best["selected_k"]),
                "mean_accuracy": float(best["mean_accuracy"]),
                "std_accuracy": float(best["std_accuracy"]),
                "mean_classification_error": float(
                    best["mean_classification_error"]
                ),
                "std_classification_error": float(
                    best["std_classification_error"]
                ),
                "out_of_fold_predictions": int(best["out_of_fold_predictions"]),
                "out_of_fold_errors": int(best["out_of_fold_errors"]),
                "pooled_accuracy": float(best["pooled_accuracy"]),
                "pooled_classification_error": float(
                    best["pooled_classification_error"]
                ),
                "selection_rule": (
                    "lowest pooled out-of-fold error; simpler scaling breaks ties"
                ),
                "test_set_used": False,
            }
        )
    return pd.DataFrame(records)


def validate_raw_results(summary_table: pd.DataFrame) -> None:
    """Confirm the no-scaling pipeline reproduces the previous k sweep."""
    previous = pd.read_csv(RAW_SWEEP_PATH).sort_values(["dataset", "k"])
    current = summary_table.loc[summary_table["scaling"] == "none"]
    current = current.sort_values(["dataset", "k"])
    np.testing.assert_array_equal(current["dataset"], previous["dataset"])
    np.testing.assert_array_equal(current["k"], previous["k"])
    np.testing.assert_allclose(
        current["mean_accuracy"],
        previous["mean_accuracy"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        current["mean_classification_error"],
        previous["mean_classification_error"],
        rtol=0,
        atol=1e-12,
    )


def plot_comparison(summary_table: pd.DataFrame, selection: pd.DataFrame) -> None:
    """Plot error curves for the three scaling methods."""
    display_names = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    line_labels = {
        "none": "No scaling",
        "standard": "StandardScaler",
        "minmax": "MinMaxScaler",
    }
    colors = {
        "none": "#4b5563",
        "standard": "#2563a6",
        "minmax": "#c45a35",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    for axis, dataset_name in zip(axes, ("digits", "breast_cancer")):
        for scaling in SCALING_METHODS:
            rows = summary_table.loc[
                (summary_table["dataset"] == dataset_name)
                & (summary_table["scaling"] == scaling)
            ]
            chosen = selection.loc[
                (selection["dataset"] == dataset_name)
                & (selection["scaling"] == scaling)
            ].iloc[0]
            axis.plot(
                rows["k"],
                rows["mean_classification_error"],
                color=colors[scaling],
                linewidth=1.7,
                marker="o",
                markersize=3,
                label=(
                    f"{line_labels[scaling]} "
                    f"(best k = {int(chosen['selected_k'])})"
                ),
            )
            axis.scatter(
                [chosen["selected_k"]],
                [chosen["mean_classification_error"]],
                color=colors[scaling],
                edgecolor="black",
                linewidth=0.6,
                s=55,
                zorder=5,
            )

        axis.set_title(display_names[dataset_name])
        axis.set_xlabel("Number of neighbors k")
        axis.set_ylabel("Mean validation classification error")
        axis.set_xticks(range(1, 32, 2))
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=9)

    fig.suptitle("KNN scaling comparison on the saved five validation folds")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(selection: pd.DataFrame, overall: pd.DataFrame) -> None:
    """Write the main scaling outcomes and their interpretation."""
    methods = selection.set_index(["dataset", "scaling"])
    best = overall.set_index("dataset")
    digits = best.loc["digits"]
    cancer = best.loc["breast_cancer"]
    raw_cancer = methods.loc[("breast_cancer", "none")]
    minmax_digits = methods.loc[("digits", "minmax")]
    scaling_names = {
        "none": "no scaling",
        "standard": "StandardScaler",
        "minmax": "MinMaxScaler",
    }
    content = f"""# KNN scaling comparison

No scaling, StandardScaler, and MinMaxScaler were compared. Each scaler was placed inside the KNN pipeline and fitted again within every training fold. Values of k from 1 through 31 were tuned separately for each option.

## Main results

- Digits selected {scaling_names[digits['selected_scaling']]} with k = {int(digits['selected_k'])}. The selected raw model made {int(digits['out_of_fold_errors'])} errors in {int(digits['out_of_fold_predictions']):,} out-of-fold predictions. MinMax also made {int(minmax_digits['out_of_fold_errors'])} errors, so scaling did not improve the pooled result and the simpler raw pipeline was retained.
- Breast Cancer Wisconsin Diagnostic selected {scaling_names[cancer['selected_scaling']]} with k = {int(cancer['selected_k'])}. It made {int(cancer['out_of_fold_errors'])} errors in {int(cancer['out_of_fold_predictions'])} out-of-fold predictions, giving pooled accuracy {cancer['pooled_accuracy']:.4f} and pooled classification error {cancer['pooled_classification_error']:.4f}.
- The unscaled Breast Cancer result had accuracy {raw_cancer['mean_accuracy']:.4f} and error {raw_cancer['mean_classification_error']:.4f}, which provides the direct baseline for judging the selected scaler.

Selection used the pooled out-of-fold error because the Digits folds differ in size by one sample. Exact ties prefer the simpler scaling choice, followed by the smaller k. The no-scaling rows reproduce the earlier k sweep exactly. The held-out test set was not used. These selections may change again when PCA and SVD are introduced.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run the scaling comparison and save fold, summary, and plot outputs."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fold_records: list[dict[str, object]] = []
    summary_records: list[dict[str, object]] = []

    for dataset_name in ("digits", "breast_cancer"):
        folds, summaries = run_dataset_comparison(dataset_name)
        fold_records.extend(folds)
        summary_records.extend(summaries)

    fold_table = pd.DataFrame(fold_records)
    summary_table = pd.DataFrame(summary_records)
    selection = select_per_scaler(summary_table)
    overall = select_overall_best(selection)
    validate_raw_results(summary_table)

    fold_table.to_csv(FOLD_RESULT_PATH, index=False)
    summary_table.to_csv(SUMMARY_TABLE_PATH, index=False)
    selection.to_csv(SELECTION_PATH, index=False)
    overall.to_csv(OVERALL_SELECTION_PATH, index=False)
    plot_comparison(summary_table, selection)
    write_summary(selection, overall)

    columns = [
        "dataset",
        "selected_scaling",
        "selected_k",
        "mean_accuracy",
        "mean_classification_error",
        "out_of_fold_errors",
        "pooled_classification_error",
    ]
    print(overall[columns].to_string(index=False))
    print("\nRaw results match the earlier sweep. The test set was not used.")


if __name__ == "__main__":
    main()
