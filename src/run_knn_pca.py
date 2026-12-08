"""Tune PCA dimensions and KNN neighbors without leaking validation data."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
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
SCALING_BEST_PATH = TABLE_DIR / "knn_scaling_best.csv"
FOLD_RESULT_PATH = TABLE_DIR / "knn_pca_cv_folds.csv"
SUMMARY_TABLE_PATH = TABLE_DIR / "knn_pca_summary.csv"
SELECTION_PATH = TABLE_DIR / "knn_pca_selection.csv"
COMPARISON_PATH = TABLE_DIR / "knn_pca_vs_full.csv"
FIGURE_PATH = FIGURE_DIR / "knn_pca_comparison.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_pca_summary.md"

K_VALUES = tuple(range(1, 32))
COMPONENT_OPTIONS = {
    "digits": (10, 20, 30, 40, 50),
    "breast_cancer": (5, 10, 15, 20, 25),
}


def load_validation_folds(dataset_name: str, train_index: pd.Index) -> np.ndarray:
    """Return stored fold numbers in the current training-row order."""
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
    """Read the scaling choice made in the preceding training-only experiment."""
    choices = pd.read_csv(SCALING_BEST_PATH).set_index("dataset")
    return str(choices.loc[dataset_name, "selected_scaling"])


def make_preprocessing_pipeline(scaling: str, n_components: int) -> Pipeline:
    """Create the fold-fitted scaling and PCA pipeline."""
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
            ("pca", PCA(n_components=n_components, svd_solver="full")),
        ]
    )


def run_dataset_pca(dataset_name: str) -> list[dict[str, object]]:
    """Fit PCA inside each fold and evaluate every requested k value."""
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
                preprocessor.named_steps["pca"].explained_variance_ratio_.sum()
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
                        "scaling_before_pca": scaling,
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
    """Aggregate fold results while retaining pooled out-of-fold error."""
    records: list[dict[str, object]] = []
    groups = fold_table.groupby(
        ["dataset", "scaling_before_pca", "n_components", "k"],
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
                "scaling_before_pca": scaling,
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


def select_pca_configuration(summary_table: pd.DataFrame) -> pd.DataFrame:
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
    """Place the best PCA result beside the prior full-feature result."""
    full = pd.read_csv(SCALING_BEST_PATH).set_index("dataset")
    records: list[dict[str, object]] = []
    for _, pca_row in selection.iterrows():
        dataset_name = str(pca_row["dataset"])
        full_row = full.loc[dataset_name]
        records.append(
            {
                "dataset": dataset_name,
                "full_scaling": full_row["selected_scaling"],
                "full_k": int(full_row["selected_k"]),
                "full_features": (
                    64 if dataset_name == "digits" else 30
                ),
                "full_out_of_fold_errors": int(
                    full_row["out_of_fold_errors"]
                ),
                "full_pooled_accuracy": float(full_row["pooled_accuracy"]),
                "pca_scaling": pca_row["scaling_before_pca"],
                "pca_components": int(pca_row["n_components"]),
                "pca_k": int(pca_row["k"]),
                "pca_mean_explained_variance_ratio": float(
                    pca_row["mean_explained_variance_ratio"]
                ),
                "pca_out_of_fold_errors": int(pca_row["out_of_fold_errors"]),
                "pca_pooled_accuracy": float(pca_row["pooled_accuracy"]),
                "pca_error_difference": int(
                    pca_row["out_of_fold_errors"]
                    - full_row["out_of_fold_errors"]
                ),
                "test_set_used": False,
            }
        )
    return pd.DataFrame(records)


def plot_pca_results(
    summary_table: pd.DataFrame,
    selection: pd.DataFrame,
    comparison: pd.DataFrame,
) -> None:
    """Plot the component-specific error curves and full-feature reference."""
    display_names = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), constrained_layout=True)

    for axis, dataset_name in zip(axes, ("digits", "breast_cancer")):
        component_values = COMPONENT_OPTIONS[dataset_name]
        colors = plt.cm.viridis(np.linspace(0.08, 0.9, len(component_values)))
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
                label=f"{n_components} PCs, EV {variance:.1%}",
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
            color="#d62728",
            edgecolor="black",
            linewidth=0.7,
            marker="*",
            s=140,
            zorder=6,
            label=(
                f"selected {int(chosen['n_components'])} PCs, "
                f"k = {int(chosen['k'])}"
            ),
        )
        axis.set_title(display_names[dataset_name])
        axis.set_xlabel("Number of neighbors k")
        axis.set_ylabel("Mean validation classification error")
        axis.set_xticks(range(1, 32, 2))
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=8)

    fig.suptitle("KNN after fold-fitted PCA")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(comparison: pd.DataFrame) -> None:
    """Write the selected PCA settings and direct full-feature comparison."""
    rows = comparison.set_index("dataset")
    digits = rows.loc["digits"]
    cancer = rows.loc["breast_cancer"]
    content = f"""# KNN with Principal Component Analysis

PCA was fitted separately inside every training fold. Digits used its previously selected raw representation, while Breast Cancer used MinMaxScaler before PCA. For each requested component count, k values from 1 through 31 were evaluated on the stored folds.

## Results

- Digits selected {int(digits['pca_components'])} components and k = {int(digits['pca_k'])}. The retained variance averaged {digits['pca_mean_explained_variance_ratio']:.2%}. PCA produced {int(digits['pca_out_of_fold_errors'])} out-of-fold errors, compared with {int(digits['full_out_of_fold_errors'])} for all {int(digits['full_features'])} features.
- Breast Cancer selected {int(cancer['pca_components'])} components and k = {int(cancer['pca_k'])}. The retained variance averaged {cancer['pca_mean_explained_variance_ratio']:.2%}. PCA produced {int(cancer['pca_out_of_fold_errors'])} out-of-fold errors, compared with {int(cancer['full_out_of_fold_errors'])} for all {int(cancer['full_features'])} features.

The component and neighbor choices used only training-fold results. The held-out test set was not used. SVD will be evaluated separately before choosing the final representation.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Run fold-fitted PCA, tune k, and save the comparison outputs."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for dataset_name in ("digits", "breast_cancer"):
        records.extend(run_dataset_pca(dataset_name))

    fold_table = pd.DataFrame(records)
    summary_table = summarize_folds(fold_table)
    selection = select_pca_configuration(summary_table)
    comparison = compare_with_full_features(selection)

    fold_table.to_csv(FOLD_RESULT_PATH, index=False)
    summary_table.to_csv(SUMMARY_TABLE_PATH, index=False)
    selection.to_csv(SELECTION_PATH, index=False)
    comparison.to_csv(COMPARISON_PATH, index=False)
    plot_pca_results(summary_table, selection, comparison)
    write_summary(comparison)

    columns = [
        "dataset",
        "pca_components",
        "pca_k",
        "pca_out_of_fold_errors",
        "full_out_of_fold_errors",
        "pca_error_difference",
    ]
    print(comparison[columns].to_string(index=False))
    print("\nPCA and scaling were fitted within each fold. The test set was not used.")


if __name__ == "__main__":
    main()
