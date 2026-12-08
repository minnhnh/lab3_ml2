"""Compare fixed five-fold CV with LOOCV for the locked KNN pipelines."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.data_utils import load_classification_datasets, load_saved_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
SPLIT_INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
FOLD_ASSIGNMENT_PATH = TABLE_DIR / "knn_cv_fold_assignments.csv"
CONFIG_PATH = PROJECT_ROOT / "outputs" / "knn_final_config.json"
LOCKED_RESULTS_PATH = TABLE_DIR / "knn_final_config.csv"
FIVE_FOLD_PREDICTION_PATH = TABLE_DIR / "knn_fixed_5fold_predictions.csv"
LOOCV_PREDICTION_PATH = TABLE_DIR / "knn_loocv_predictions.csv"
COMPARISON_PATH = TABLE_DIR / "knn_cv_method_comparison.csv"
FIGURE_PATH = FIGURE_DIR / "knn_5fold_vs_loocv.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_loocv_summary.md"


def load_configurations() -> dict[str, dict[str, object]]:
    """Load the already locked settings without performing new tuning."""
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def build_pipeline(config: dict[str, object]) -> Pipeline:
    """Rebuild one locked preprocessing and KNN pipeline."""
    scaling = str(config["scaling"])
    scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    if scaling not in scalers:
        raise ValueError(f"Unknown scaling method: {scaling}.")

    representation = str(config["representation"])
    n_components = config["n_components"]
    if representation == "full":
        reducer: object = "passthrough"
    elif representation == "pca":
        reducer = PCA(n_components=int(n_components), svd_solver="full")
    elif representation == "svd":
        reducer = TruncatedSVD(
            n_components=int(n_components),
            algorithm=str(config["svd_algorithm"]),
            n_iter=int(config["svd_n_iter"]),
            random_state=int(config["random_state"]),
        )
    else:
        raise ValueError(f"Unknown representation: {representation}.")

    model = KNeighborsClassifier(
        n_neighbors=int(config["n_neighbors"]),
        weights=str(config["weights"]),
        metric="minkowski",
        p=int(config["minkowski_p"]),
    )
    return Pipeline(
        steps=[
            ("scaler", scalers[scaling]),
            ("reducer", reducer),
            ("knn", model),
        ]
    )


def load_validation_folds(dataset_name: str, train_index: pd.Index) -> np.ndarray:
    """Map saved five-fold assignments into training-row order."""
    assignments = pd.read_csv(FOLD_ASSIGNMENT_PATH)
    assignments = assignments.loc[assignments["dataset"] == dataset_name]
    fold_by_row = assignments.set_index("row_index")["validation_fold"]
    fold_numbers = train_index.to_series().map(fold_by_row)
    if fold_numbers.isna().any():
        raise ValueError(f"Missing five-fold assignment for {dataset_name}.")
    return fold_numbers.astype(int).to_numpy()


def summarize_method(
    dataset_name: str,
    method: str,
    records: list[dict[str, object]],
    runtime_seconds: float,
    config: dict[str, object],
) -> dict[str, object]:
    """Summarize one fixed-pipeline validation method."""
    table = pd.DataFrame(records)
    predictions = len(table)
    errors = int((~table["correct"]).sum())
    return {
        "dataset": dataset_name,
        "cv_method": method,
        "folds": int(table["fold"].nunique()),
        "predictions": predictions,
        "errors": errors,
        "accuracy": float(1.0 - errors / predictions),
        "classification_error": float(errors / predictions),
        "runtime_seconds": runtime_seconds,
        "mean_seconds_per_fold": float(
            table.groupby("fold")["fold_seconds"].first().mean()
        ),
        "scaling": config["scaling"],
        "representation": config["representation"],
        "n_components": config["n_components"],
        "n_neighbors": int(config["n_neighbors"]),
        "parameters_tuned_inside_cv": False,
        "test_set_used": False,
    }


def run_fixed_five_fold(
    dataset_name: str,
    config: dict[str, object],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Re-evaluate the locked pipeline on the original five saved folds."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    validation_folds = load_validation_folds(dataset_name, X_train.index)
    records: list[dict[str, object]] = []
    method_start = perf_counter()

    for fold_number in range(1, 6):
        validation_mask = validation_folds == fold_number
        fit_mask = ~validation_mask
        pipeline = build_pipeline(config)
        fold_start = perf_counter()
        pipeline.fit(X_train.loc[fit_mask], y_train.loc[fit_mask])
        predictions = pipeline.predict(X_train.loc[validation_mask])
        fold_seconds = perf_counter() - fold_start

        validation_indices = X_train.index[validation_mask]
        actual_values = y_train.loc[validation_mask].to_numpy()
        for row_index, actual, predicted in zip(
            validation_indices,
            actual_values,
            predictions,
        ):
            records.append(
                {
                    "dataset": dataset_name,
                    "cv_method": "stratified_5fold",
                    "fold": fold_number,
                    "row_index": int(row_index),
                    "actual_class": int(actual),
                    "predicted_class": int(predicted),
                    "correct": bool(actual == predicted),
                    "fold_seconds": fold_seconds,
                }
            )

    runtime_seconds = perf_counter() - method_start
    summary = summarize_method(
        dataset_name,
        "stratified_5fold",
        records,
        runtime_seconds,
        config,
    )
    return records, summary


def run_loocv(
    dataset_name: str,
    config: dict[str, object],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Run true leave-one-out validation with preprocessing refitted each time."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    sample_count = len(X_train)
    all_positions = np.arange(sample_count)
    records: list[dict[str, object]] = []
    method_start = perf_counter()

    print(
        f"Starting LOOCV for {dataset_name} with {sample_count} folds...",
        flush=True,
    )
    for position in range(sample_count):
        fit_positions = np.concatenate(
            (all_positions[:position], all_positions[position + 1 :])
        )
        pipeline = build_pipeline(config)
        fold_start = perf_counter()
        pipeline.fit(X_train.iloc[fit_positions], y_train.iloc[fit_positions])
        predicted = int(pipeline.predict(X_train.iloc[[position]])[0])
        fold_seconds = perf_counter() - fold_start
        actual = int(y_train.iloc[position])
        records.append(
            {
                "dataset": dataset_name,
                "cv_method": "loocv",
                "fold": position + 1,
                "row_index": int(X_train.index[position]),
                "actual_class": actual,
                "predicted_class": predicted,
                "correct": bool(actual == predicted),
                "fold_seconds": fold_seconds,
            }
        )

        completed = position + 1
        if completed == 1 or completed % 100 == 0 or completed == sample_count:
            elapsed = perf_counter() - method_start
            estimated_total = elapsed / completed * sample_count
            remaining = max(0.0, estimated_total - elapsed)
            print(
                f"  {dataset_name}: {completed}/{sample_count} folds, "
                f"elapsed {elapsed:.1f}s, estimated remaining {remaining:.1f}s",
                flush=True,
            )

    runtime_seconds = perf_counter() - method_start
    summary = summarize_method(
        dataset_name,
        "loocv",
        records,
        runtime_seconds,
        config,
    )
    return records, summary


def validate_outputs(
    five_fold_records: pd.DataFrame,
    loocv_records: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    """Check coverage, locked scores, and absence of test rows."""
    split_indices = pd.read_csv(SPLIT_INDEX_PATH)
    locked = pd.read_csv(LOCKED_RESULTS_PATH).set_index("dataset")

    for dataset_name in ("digits", "breast_cancer"):
        train_indices = set(
            split_indices.loc[
                (split_indices["dataset"] == dataset_name)
                & (split_indices["split"] == "train"),
                "row_index",
            ]
        )
        test_indices = set(
            split_indices.loc[
                (split_indices["dataset"] == dataset_name)
                & (split_indices["split"] == "test"),
                "row_index",
            ]
        )
        five_rows = five_fold_records.loc[
            five_fold_records["dataset"] == dataset_name
        ]
        loo_rows = loocv_records.loc[loocv_records["dataset"] == dataset_name]

        if set(five_rows["row_index"]) != train_indices:
            raise ValueError(f"Five-fold coverage mismatch for {dataset_name}.")
        if set(loo_rows["row_index"]) != train_indices:
            raise ValueError(f"LOOCV coverage mismatch for {dataset_name}.")
        if five_rows["row_index"].duplicated().any():
            raise ValueError(f"Repeated five-fold row for {dataset_name}.")
        if loo_rows["row_index"].duplicated().any():
            raise ValueError(f"Repeated LOOCV row for {dataset_name}.")
        if set(five_rows["row_index"]) & test_indices:
            raise ValueError(f"Test row used by five-fold CV for {dataset_name}.")
        if set(loo_rows["row_index"]) & test_indices:
            raise ValueError(f"Test row used by LOOCV for {dataset_name}.")

        five_summary = comparison.loc[
            (comparison["dataset"] == dataset_name)
            & (comparison["cv_method"] == "stratified_5fold")
        ].iloc[0]
        if int(five_summary["errors"]) != int(
            locked.loc[dataset_name, "cv_out_of_fold_errors"]
        ):
            raise ValueError(
                f"Fixed five-fold score changed for {dataset_name}."
            )


def add_method_comparisons(comparison: pd.DataFrame) -> pd.DataFrame:
    """Add within-dataset error and runtime differences."""
    result = comparison.copy()
    result["runtime_ratio_vs_5fold"] = np.nan
    result["error_difference_vs_5fold"] = 0.0

    for dataset_name, rows in result.groupby("dataset"):
        five = rows.loc[rows["cv_method"] == "stratified_5fold"].iloc[0]
        mask = result["dataset"] == dataset_name
        result.loc[mask, "runtime_ratio_vs_5fold"] = (
            result.loc[mask, "runtime_seconds"] / five["runtime_seconds"]
        )
        result.loc[mask, "error_difference_vs_5fold"] = (
            result.loc[mask, "classification_error"]
            - five["classification_error"]
        )
    return result


def plot_comparison(comparison: pd.DataFrame) -> None:
    """Plot classification error and runtime for both CV methods."""
    display_names = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    method_names = {
        "stratified_5fold": "5-fold CV",
        "loocv": "LOOCV",
    }
    colors = {
        "stratified_5fold": "#2f6f9f",
        "loocv": "#c45a35",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    x_positions = np.arange(2)
    width = 0.34

    for method_index, method in enumerate(("stratified_5fold", "loocv")):
        rows = comparison.loc[comparison["cv_method"] == method].set_index(
            "dataset"
        )
        ordered = rows.loc[["digits", "breast_cancer"]]
        offset = (method_index - 0.5) * width
        error_bars = axes[0].bar(
            x_positions + offset,
            ordered["classification_error"],
            width,
            label=method_names[method],
            color=colors[method],
        )
        runtime_bars = axes[1].bar(
            x_positions + offset,
            ordered["runtime_seconds"],
            width,
            label=method_names[method],
            color=colors[method],
        )
        for bar, errors in zip(error_bars, ordered["errors"]):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(errors)} errors",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        for bar, seconds in zip(runtime_bars, ordered["runtime_seconds"]):
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{seconds:.2f}s" if seconds < 1 else f"{seconds:.1f}s",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for axis in axes:
        axis.set_xticks(x_positions)
        axis.set_xticklabels(
            [display_names["digits"], display_names["breast_cancer"]]
        )
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.legend(frameon=False)
        axis.margins(y=0.2)
    axes[0].set_ylabel("Classification error")
    axes[0].set_title("Validation error")
    axes[1].set_ylabel("Runtime in seconds, logarithmic scale")
    axes[1].set_yscale("log")
    axes[1].set_title("Sequential runtime")
    fig.suptitle("Fixed KNN pipelines under 5-fold CV and LOOCV")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(comparison: pd.DataFrame) -> None:
    """Write the observed error and runtime comparison."""
    rows = comparison.set_index(["dataset", "cv_method"])
    digit_five = rows.loc[("digits", "stratified_5fold")]
    digit_loo = rows.loc[("digits", "loocv")]
    cancer_five = rows.loc[("breast_cancer", "stratified_5fold")]
    cancer_loo = rows.loc[("breast_cancer", "loocv")]
    content = f"""# Fixed KNN comparison between five-fold CV and LOOCV

The previously selected scaler, SVD component count, and k were kept fixed. No parameter search was performed inside either validation method. Scaler and SVD fitting occurred again inside every fold, including every leave-one-out fold.

## Digits

- Five-fold CV produced {int(digit_five['errors'])} errors from {int(digit_five['predictions']):,} predictions, with classification error {digit_five['classification_error']:.4f}. Runtime was {digit_five['runtime_seconds']:.2f} seconds.
- LOOCV produced {int(digit_loo['errors'])} errors from {int(digit_loo['predictions']):,} predictions, with classification error {digit_loo['classification_error']:.4f}. Runtime was {digit_loo['runtime_seconds']:.2f} seconds.
- LOOCV took {digit_loo['runtime_ratio_vs_5fold']:.1f} times the five-fold runtime for this sequential run.

## Breast Cancer Wisconsin Diagnostic

- Five-fold CV produced {int(cancer_five['errors'])} errors from {int(cancer_five['predictions'])} predictions, with classification error {cancer_five['classification_error']:.4f}. Runtime was {cancer_five['runtime_seconds']:.2f} seconds.
- LOOCV produced {int(cancer_loo['errors'])} errors from {int(cancer_loo['predictions'])} predictions, with classification error {cancer_loo['classification_error']:.4f}. Runtime was {cancer_loo['runtime_seconds']:.2f} seconds.
- LOOCV took {cancer_loo['runtime_ratio_vs_5fold']:.1f} times the five-fold runtime for this sequential run.

The five-fold score is the score used during model selection, while LOOCV evaluates the locked configuration under a different resampling scheme. Neither method used the held-out test rows. Runtime values describe this machine and should be treated as experimental measurements rather than universal constants.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run fixed five-fold CV and LOOCV, then save the comparison."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    configurations = load_configurations()
    all_five_fold_records: list[dict[str, object]] = []
    all_loocv_records: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    for dataset_name in ("digits", "breast_cancer"):
        config = configurations[dataset_name]
        five_records, five_summary = run_fixed_five_fold(dataset_name, config)
        all_five_fold_records.extend(five_records)
        summaries.append(five_summary)
        print(
            f"Fixed five-fold complete for {dataset_name}: "
            f"{five_summary['errors']} errors in "
            f"{five_summary['runtime_seconds']:.2f}s",
            flush=True,
        )

        loo_records, loo_summary = run_loocv(dataset_name, config)
        all_loocv_records.extend(loo_records)
        summaries.append(loo_summary)
        print(
            f"LOOCV complete for {dataset_name}: {loo_summary['errors']} errors "
            f"in {loo_summary['runtime_seconds']:.2f}s",
            flush=True,
        )

        pd.DataFrame(all_five_fold_records).to_csv(
            FIVE_FOLD_PREDICTION_PATH,
            index=False,
        )
        pd.DataFrame(all_loocv_records).to_csv(
            LOOCV_PREDICTION_PATH,
            index=False,
        )
        pd.DataFrame(summaries).to_csv(COMPARISON_PATH, index=False)

    five_fold_table = pd.DataFrame(all_five_fold_records)
    loocv_table = pd.DataFrame(all_loocv_records)
    comparison = add_method_comparisons(pd.DataFrame(summaries))
    validate_outputs(five_fold_table, loocv_table, comparison)

    comparison.to_csv(COMPARISON_PATH, index=False)
    plot_comparison(comparison)
    write_summary(comparison)
    columns = [
        "dataset",
        "cv_method",
        "folds",
        "errors",
        "classification_error",
        "runtime_seconds",
        "runtime_ratio_vs_5fold",
    ]
    print("\nFinal comparison")
    print(comparison[columns].to_string(index=False))
    print("\nNo tuning was run inside LOOCV. The test set was not used.")


if __name__ == "__main__":
    main()
