"""Tune Truncated SVD dimensions and KNN neighbors on saved CV folds."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.data_utils import RANDOM_STATE, load_classification_datasets, load_saved_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
SPLIT_INDEX_PATH = TABLE_DIR / "data_split_indices.csv"
FOLD_ASSIGNMENT_PATH = TABLE_DIR / "knn_cv_fold_assignments.csv"
SCALING_BEST_PATH = TABLE_DIR / "knn_scaling_best.csv"
PCA_SELECTION_PATH = TABLE_DIR / "knn_pca_selection.csv"
FOLD_RESULT_PATH = TABLE_DIR / "knn_svd_cv_folds.csv"
SUMMARY_TABLE_PATH = TABLE_DIR / "knn_svd_summary.csv"
SELECTION_PATH = TABLE_DIR / "knn_svd_selection.csv"
COMPARISON_PATH = TABLE_DIR / "knn_svd_vs_full.csv"
REPRESENTATION_PATH = TABLE_DIR / "knn_representation_comparison.csv"
FIGURE_PATH = FIGURE_DIR / "knn_svd_comparison.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_svd_summary.md"

K_VALUES = tuple(range(1, 32))
COMPONENT_OPTIONS = {
    "digits": (10, 20, 30, 40, 50),
    "breast_cancer": (5, 10, 15, 20, 25),
}
FULL_FEATURE_COUNTS = {
    "digits": 64,
    "breast_cancer": 30,
}


def load_validation_folds(dataset_name: str, train_index: pd.Index) -> np.ndarray:
    """Return stored validation-fold numbers in training-row order."""
    assignments = pd.read_csv(FOLD_ASSIGNMENT_PATH)
    assignments = assignments.loc[assignments["dataset"] == dataset_name]
    if assignments["row_index"].duplicated().any():
        raise ValueError(f"Duplicate fold assignments for {dataset_name}.")
    fold_by_row = assignments.set_index("row_index")["validation_fold"]
    fold_numbers = train_index.to_series().map(fold_by_row)
    if fold_numbers.isna().any():
        raise ValueError(f"Missing fold assignments for {dataset_name}.")
    return fold_numbers.astype(int).to_numpy()


def selected_scaling(dataset_name: str) -> str:
    """Read the training-only scaling choice from the prior experiment."""
    choices = pd.read_csv(SCALING_BEST_PATH).set_index("dataset")
    return str(choices.loc[dataset_name, "selected_scaling"])


def make_preprocessing_pipeline(scaling: str, n_components: int) -> Pipeline:
    """Build a fold-fitted scaler and deterministic TruncatedSVD pipeline."""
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
            (
                "svd",
                TruncatedSVD(
                    n_components=n_components,
                    algorithm="randomized",
                    n_iter=10,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def run_dataset_svd(dataset_name: str) -> list[dict[str, object]]:
    """Fit SVD inside each fold and evaluate every requested k value."""
    dataset = load_classification_datasets()[dataset_name]
    split = load_saved_split(dataset, SPLIT_INDEX_PATH)
    X_train = split.X_train
    y_train = split.y_train
    validation_folds = load_validation_folds(dataset_name, X_train.index)
    scaling = selected_scaling(dataset_name)
    records: list[dict[str, object]] = []

    for n_components in COMPONENT_OPTIONS[dataset_name]:
        for fold_number in range(1, 6):
            validation_mask = validation_folds == fold_number
            fit_mask = ~validation_mask
            preprocessor = make_preprocessing_pipeline(scaling, n_components)
            X_fit_reduced = preprocessor.fit_transform(X_train.loc[fit_mask])
            X_validation_reduced = preprocessor.transform(
                X_train.loc[validation_mask]
            )
            explained_variance = float(
                preprocessor.named_steps["svd"].explained_variance_ratio_.sum()
            )

            for k_value in K_VALUES:
                model = KNeighborsClassifier(n_neighbors=k_value)
                model.fit(X_fit_reduced, y_train.loc[fit_mask])
                predictions = model.predict(X_validation_reduced)
                accuracy = accuracy_score(
                    y_train.loc[validation_mask],
                    predictions,
                )
                records.append(
                    {
                        "dataset": dataset_name,
                        "scaling_before_svd": scaling,
                        "n_components": n_components,
                        "k": k_value,
                        "fold": fold_number,
                        "fit_samples": int(fit_mask.sum()),
                        "validation_samples": int(validation_mask.sum()),
                        "explained_variance_ratio": explained_variance,
                        "accuracy": float(accuracy),
                        "classification_error": float(1.0 - accuracy),
                        "test_set_used": False,
                    }
                )
    return records


def summarize_folds(fold_table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold scores and calculate pooled out-of-fold errors."""
    records: list[dict[str, object]] = []
    groups = fold_table.groupby(
        ["dataset", "scaling_before_svd", "n_components", "k"],
        sort=False,
    )
    for keys, rows in groups:
        dataset_name, scaling, n_components, k_value = keys
        total_predictions = int(rows["validation_samples"].sum())
        total_errors = int(
            round(
                (
                    rows["classification_error"] * rows["validation_samples"]
                ).sum()
            )
        )
        records.append(
            {
                "dataset": dataset_name,
                "scaling_before_svd": scaling,
                "n_components": int(n_components),
                "k": int(k_value),
                "mean_explained_variance_ratio": float(
                    rows["explained_variance_ratio"].mean()
                ),
                "std_explained_variance_ratio": float(
                    rows["explained_variance_ratio"].std(ddof=1)
                ),
                "mean_accuracy": float(rows["accuracy"].mean()),
                "std_accuracy": float(rows["accuracy"].std(ddof=1)),
                "mean_classification_error": float(
                    rows["classification_error"].mean()
                ),
                "std_classification_error": float(
                    rows["classification_error"].std(ddof=1)
                ),
                "out_of_fold_predictions": total_predictions,
                "out_of_fold_errors": total_errors,
                "pooled_accuracy": float(1.0 - total_errors / total_predictions),
                "pooled_classification_error": float(
                    total_errors / total_predictions
                ),
                "test_set_used": False,
            }
        )
    return pd.DataFrame(records)


def select_svd_configuration(summary_table: pd.DataFrame) -> pd.DataFrame:
    """Choose lowest pooled error, then fewer components and smaller k."""
    selections: list[dict[str, object]] = []
    for dataset_name, rows in summary_table.groupby("dataset", sort=False):
        best = rows.sort_values(
            ["pooled_classification_error", "n_components", "k"],
            ascending=[True, True, True],
        ).iloc[0]
        record = best.to_dict()
        record["selection_rule"] = (
            "lowest pooled out-of-fold error; fewer components and smaller k "
            "break ties"
        )
        selections.append(record)
    return pd.DataFrame(selections)


def compare_with_full_features(selection: pd.DataFrame) -> pd.DataFrame:
    """Compare the best SVD setting with the selected full representation."""
    full = pd.read_csv(SCALING_BEST_PATH).set_index("dataset")
    records: list[dict[str, object]] = []
    for _, svd_row in selection.iterrows():
        dataset_name = str(svd_row["dataset"])
        full_row = full.loc[dataset_name]
        records.append(
            {
                "dataset": dataset_name,
                "full_scaling": full_row["selected_scaling"],
                "full_k": int(full_row["selected_k"]),
                "full_features": FULL_FEATURE_COUNTS[dataset_name],
                "full_out_of_fold_errors": int(
                    full_row["out_of_fold_errors"]
                ),
                "full_pooled_accuracy": float(full_row["pooled_accuracy"]),
                "svd_scaling": svd_row["scaling_before_svd"],
                "svd_components": int(svd_row["n_components"]),
                "svd_k": int(svd_row["k"]),
                "svd_mean_explained_variance_ratio": float(
                    svd_row["mean_explained_variance_ratio"]
                ),
                "svd_out_of_fold_errors": int(svd_row["out_of_fold_errors"]),
                "svd_pooled_accuracy": float(svd_row["pooled_accuracy"]),
                "svd_error_difference": int(
                    svd_row["out_of_fold_errors"]
                    - full_row["out_of_fold_errors"]
                ),
                "test_set_used": False,
            }
        )
    return pd.DataFrame(records)


def build_representation_comparison(
    svd_selection: pd.DataFrame,
) -> pd.DataFrame:
    """Create one long table for full features, PCA, and SVD."""
    full = pd.read_csv(SCALING_BEST_PATH).set_index("dataset")
    pca = pd.read_csv(PCA_SELECTION_PATH).set_index("dataset")
    svd = svd_selection.set_index("dataset")
    records: list[dict[str, object]] = []

    for dataset_name in ("digits", "breast_cancer"):
        full_row = full.loc[dataset_name]
        pca_row = pca.loc[dataset_name]
        svd_row = svd.loc[dataset_name]
        records.extend(
            [
                {
                    "dataset": dataset_name,
                    "representation": "full",
                    "scaling": full_row["selected_scaling"],
                    "dimensions": FULL_FEATURE_COUNTS[dataset_name],
                    "selected_k": int(full_row["selected_k"]),
                    "mean_explained_variance_ratio": np.nan,
                    "out_of_fold_predictions": int(
                        full_row["out_of_fold_predictions"]
                    ),
                    "out_of_fold_errors": int(full_row["out_of_fold_errors"]),
                    "pooled_accuracy": float(full_row["pooled_accuracy"]),
                    "pooled_classification_error": float(
                        full_row["pooled_classification_error"]
                    ),
                    "test_set_used": False,
                },
                {
                    "dataset": dataset_name,
                    "representation": "pca",
                    "scaling": pca_row["scaling_before_pca"],
                    "dimensions": int(pca_row["n_components"]),
                    "selected_k": int(pca_row["k"]),
                    "mean_explained_variance_ratio": float(
                        pca_row["mean_explained_variance_ratio"]
                    ),
                    "out_of_fold_predictions": int(
                        pca_row["out_of_fold_predictions"]
                    ),
                    "out_of_fold_errors": int(pca_row["out_of_fold_errors"]),
                    "pooled_accuracy": float(pca_row["pooled_accuracy"]),
                    "pooled_classification_error": float(
                        pca_row["pooled_classification_error"]
                    ),
                    "test_set_used": False,
                },
                {
                    "dataset": dataset_name,
                    "representation": "svd",
                    "scaling": svd_row["scaling_before_svd"],
                    "dimensions": int(svd_row["n_components"]),
                    "selected_k": int(svd_row["k"]),
                    "mean_explained_variance_ratio": float(
                        svd_row["mean_explained_variance_ratio"]
                    ),
                    "out_of_fold_predictions": int(
                        svd_row["out_of_fold_predictions"]
                    ),
                    "out_of_fold_errors": int(svd_row["out_of_fold_errors"]),
                    "pooled_accuracy": float(svd_row["pooled_accuracy"]),
                    "pooled_classification_error": float(
                        svd_row["pooled_classification_error"]
                    ),
                    "test_set_used": False,
                },
            ]
        )
    return pd.DataFrame(records)


def plot_svd_results(
    summary_table: pd.DataFrame,
    selection: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    """Plot SVD error curves and the selected full-feature error."""
    display_names = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)

    for axis, dataset_name in zip(axes, ("digits", "breast_cancer")):
        component_values = COMPONENT_OPTIONS[dataset_name]
        colors = plt.cm.plasma(np.linspace(0.08, 0.88, len(component_values)))
        for n_components, color in zip(component_values, colors):
            rows = summary_table.loc[
                (summary_table["dataset"] == dataset_name)
                & (summary_table["n_components"] == n_components)
            ]
            variance = rows["mean_explained_variance_ratio"].iloc[0]
            axis.plot(
                rows["k"],
                rows["mean_classification_error"],
                color=color,
                linewidth=1.5,
                marker="o",
                markersize=2.5,
                label=f"{n_components} components, EV {variance:.1%}",
            )

        chosen = selection.loc[selection["dataset"] == dataset_name].iloc[0]
        full = comparison.loc[comparison["dataset"] == dataset_name].iloc[0]
        axis.axhline(
            1.0 - full["full_pooled_accuracy"],
            color="#333333",
            linestyle="--",
            linewidth=1.3,
            label="full-feature pooled error",
        )
        axis.scatter(
            [chosen["k"]],
            [chosen["mean_classification_error"]],
            color="#2ca02c",
            edgecolor="black",
            linewidth=0.7,
            marker="*",
            s=140,
            zorder=6,
            label=(
                f"selected {int(chosen['n_components'])} components, "
                f"k = {int(chosen['k'])}"
            ),
        )
        axis.set_title(display_names[dataset_name])
        axis.set_xlabel("Number of neighbors k")
        axis.set_ylabel("Mean validation classification error")
        axis.set_xticks(range(1, 32, 2))
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)

    fig.suptitle("KNN after fold-fitted Truncated SVD")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    comparison: pd.DataFrame,
    representation: pd.DataFrame,
) -> None:
    """Write SVD results and the current three-representation comparison."""
    rows = comparison.set_index("dataset")
    digits = rows.loc["digits"]
    cancer = rows.loc["breast_cancer"]
    digit_representations = representation.loc[
        representation["dataset"] == "digits"
    ].set_index("representation")
    cancer_representations = representation.loc[
        representation["dataset"] == "breast_cancer"
    ].set_index("representation")
    content = f"""# KNN with Truncated Singular Value Decomposition

Truncated SVD was fitted separately inside every training fold. It used the scaling choice from the earlier experiment, and k values from 1 through 31 were checked for each requested component count. Unlike PCA, Truncated SVD does not center the input matrix.

## SVD results

- Digits selected {int(digits['svd_components'])} components and k = {int(digits['svd_k'])}. Mean retained variance was {digits['svd_mean_explained_variance_ratio']:.2%}. SVD produced {int(digits['svd_out_of_fold_errors'])} errors, compared with {int(digits['full_out_of_fold_errors'])} for the full representation.
- Breast Cancer selected {int(cancer['svd_components'])} components and k = {int(cancer['svd_k'])}. Mean retained variance was {cancer['svd_mean_explained_variance_ratio']:.2%}. SVD produced {int(cancer['svd_out_of_fold_errors'])} errors, compared with {int(cancer['full_out_of_fold_errors'])} for the full representation.

## Current representation comparison

- Digits errors were {int(digit_representations.loc['full', 'out_of_fold_errors'])} with full features, {int(digit_representations.loc['pca', 'out_of_fold_errors'])} with PCA, and {int(digit_representations.loc['svd', 'out_of_fold_errors'])} with SVD.
- Breast Cancer errors were {int(cancer_representations.loc['full', 'out_of_fold_errors'])} with full features, {int(cancer_representations.loc['pca', 'out_of_fold_errors'])} with PCA, and {int(cancer_representations.loc['svd', 'out_of_fold_errors'])} with SVD.

Every transformation and model used training folds only. The held-out test set was not used. Final representation selection is left for the next step so the tie rules can be stated once across all three choices.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run fold-fitted SVD and save all comparison outputs."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for dataset_name in ("digits", "breast_cancer"):
        records.extend(run_dataset_svd(dataset_name))

    fold_table = pd.DataFrame(records)
    summary_table = summarize_folds(fold_table)
    selection = select_svd_configuration(summary_table)
    comparison = compare_with_full_features(selection)
    representation = build_representation_comparison(selection)

    fold_table.to_csv(FOLD_RESULT_PATH, index=False)
    summary_table.to_csv(SUMMARY_TABLE_PATH, index=False)
    selection.to_csv(SELECTION_PATH, index=False)
    comparison.to_csv(COMPARISON_PATH, index=False)
    representation.to_csv(REPRESENTATION_PATH, index=False)
    plot_svd_results(summary_table, selection, comparison)
    write_summary(comparison, representation)

    columns = [
        "dataset",
        "svd_components",
        "svd_k",
        "svd_out_of_fold_errors",
        "full_out_of_fold_errors",
        "svd_error_difference",
    ]
    print(comparison[columns].to_string(index=False))
    print("\nSVD and scaling were fitted within each fold. The test set was not used.")


if __name__ == "__main__":
    main()
