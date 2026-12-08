"""Select and lock the final KNN configuration before LOOCV and testing."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
COMPARISON_PATH = TABLE_DIR / "knn_representation_comparison.csv"
CANDIDATE_PATH = TABLE_DIR / "knn_final_selection_candidates.csv"
CONFIG_CSV_PATH = TABLE_DIR / "knn_final_config.csv"
CONFIG_JSON_PATH = PROJECT_ROOT / "outputs" / "knn_final_config.json"
FIGURE_PATH = FIGURE_DIR / "knn_representation_comparison.png"
SUMMARY_PATH = PROJECT_ROOT / "outputs" / "knn_final_config_summary.md"

REPRESENTATION_RANK = {
    "full": 0,
    "pca": 1,
    "svd": 2,
}
ORIGINAL_FEATURE_COUNTS = {
    "digits": 64,
    "breast_cancer": 30,
}


def validate_candidates(candidates: pd.DataFrame) -> None:
    """Check that only training-CV candidates enter final selection."""
    required_columns = {
        "dataset",
        "representation",
        "scaling",
        "dimensions",
        "selected_k",
        "out_of_fold_predictions",
        "out_of_fold_errors",
        "pooled_accuracy",
        "pooled_classification_error",
        "test_set_used",
    }
    missing = required_columns - set(candidates.columns)
    if missing:
        raise ValueError(f"Representation table is missing columns: {missing}.")
    if candidates["test_set_used"].astype(bool).any():
        raise ValueError("A candidate reports test-set use and cannot be selected.")
    expected_pairs = {
        (dataset, representation)
        for dataset in ("digits", "breast_cancer")
        for representation in ("full", "pca", "svd")
    }
    actual_pairs = set(
        zip(candidates["dataset"], candidates["representation"])
    )
    if actual_pairs != expected_pairs or len(candidates) != len(expected_pairs):
        raise ValueError("Expected one full, PCA, and SVD candidate per dataset.")


def rank_and_select(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank CV candidates and return one locked configuration per dataset."""
    ranked_groups: list[pd.DataFrame] = []
    selected_records: list[dict[str, object]] = []

    for dataset_name, rows in candidates.groupby("dataset", sort=False):
        ranked = rows.copy()
        ranked["representation_rank"] = ranked["representation"].map(
            REPRESENTATION_RANK
        )
        ranked = ranked.sort_values(
            [
                "pooled_classification_error",
                "dimensions",
                "representation_rank",
                "selected_k",
            ],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
        ranked["cv_rank"] = np.arange(1, len(ranked) + 1)
        ranked["selected_final"] = ranked["cv_rank"] == 1
        ranked_groups.append(ranked)

        best = ranked.iloc[0]
        selected_records.append(
            {
                "dataset": dataset_name,
                "scaling": best["scaling"],
                "representation": best["representation"],
                "n_components": (
                    int(best["dimensions"])
                    if best["representation"] != "full"
                    else np.nan
                ),
                "original_features": ORIGINAL_FEATURE_COUNTS[dataset_name],
                "model_input_dimensions": int(best["dimensions"]),
                "n_neighbors": int(best["selected_k"]),
                "weights": "uniform",
                "distance_metric": "euclidean",
                "minkowski_p": 2,
                "svd_algorithm": (
                    "randomized" if best["representation"] == "svd" else ""
                ),
                "svd_n_iter": (
                    10 if best["representation"] == "svd" else np.nan
                ),
                "random_state": 42,
                "cv_out_of_fold_predictions": int(
                    best["out_of_fold_predictions"]
                ),
                "cv_out_of_fold_errors": int(best["out_of_fold_errors"]),
                "cv_pooled_accuracy": float(best["pooled_accuracy"]),
                "cv_pooled_classification_error": float(
                    best["pooled_classification_error"]
                ),
                "selection_rule": (
                    "lowest pooled CV error; fewer dimensions, simpler "
                    "representation, and smaller k break exact ties"
                ),
                "test_set_used_for_selection": False,
            }
        )

    ranked_table = pd.concat(ranked_groups, ignore_index=True)
    selected_table = pd.DataFrame(selected_records)
    return ranked_table, selected_table


def write_json_config(selected: pd.DataFrame) -> None:
    """Write a machine-readable configuration without pandas NaN values."""
    payload: dict[str, dict[str, object]] = {}
    for _, row in selected.iterrows():
        n_components = row["n_components"]
        svd_n_iter = row["svd_n_iter"]
        payload[str(row["dataset"])] = {
            "scaling": str(row["scaling"]),
            "representation": str(row["representation"]),
            "n_components": (
                None if pd.isna(n_components) else int(n_components)
            ),
            "n_neighbors": int(row["n_neighbors"]),
            "weights": str(row["weights"]),
            "distance_metric": str(row["distance_metric"]),
            "minkowski_p": int(row["minkowski_p"]),
            "svd_algorithm": str(row["svd_algorithm"]),
            "svd_n_iter": None if pd.isna(svd_n_iter) else int(svd_n_iter),
            "random_state": int(row["random_state"]),
        }
    CONFIG_JSON_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def plot_candidates(candidates: pd.DataFrame) -> None:
    """Plot pooled errors for the three candidate representations."""
    display_names = {
        "digits": "Digits",
        "breast_cancer": "Breast Cancer",
    }
    labels = {
        "full": "Full features",
        "pca": "PCA",
        "svd": "SVD",
    }
    colors = {
        "full": "#5b6470",
        "pca": "#2f6f9f",
        "svd": "#3a8f5d",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), constrained_layout=True)

    for axis, dataset_name in zip(axes, ("digits", "breast_cancer")):
        rows = candidates.loc[candidates["dataset"] == dataset_name].copy()
        rows["representation"] = pd.Categorical(
            rows["representation"],
            categories=["full", "pca", "svd"],
            ordered=True,
        )
        rows = rows.sort_values("representation")
        representations = rows["representation"].astype(str).tolist()
        values = rows["pooled_classification_error"].to_numpy()
        bars = axis.bar(
            [labels[value] for value in representations],
            values,
            color=[colors[value] for value in representations],
            width=0.65,
        )
        for bar, row in zip(bars, rows.itertuples(index=False)):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{int(row.out_of_fold_errors)} errors\n{int(row.dimensions)} dims",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        axis.set_title(display_names[dataset_name])
        axis.set_ylabel("Pooled out-of-fold classification error")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.margins(y=0.22)

    fig.suptitle("Training-CV comparison used to lock the KNN representation")
    fig.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_summary(selected: pd.DataFrame, ranked: pd.DataFrame) -> None:
    """Write the final locked choices and the reason for each choice."""
    choices = selected.set_index("dataset")
    digits = choices.loc["digits"]
    cancer = choices.loc["breast_cancer"]
    digit_rows = ranked.loc[ranked["dataset"] == "digits"].set_index(
        "representation"
    )
    cancer_rows = ranked.loc[
        ranked["dataset"] == "breast_cancer"
    ].set_index("representation")
    content = f"""# Locked KNN configurations

The final KNN settings were selected from the full-feature, PCA, and SVD candidates by pooled out-of-fold error. Exact ties would prefer fewer dimensions, then the simpler representation, and then the smaller k. The held-out test set was not involved.

## Digits

The locked pipeline uses no scaling, {digits['representation'].upper()} with {int(digits['n_components'])} components, and k = {int(digits['n_neighbors'])}. It produced {int(digits['cv_out_of_fold_errors'])} errors in {int(digits['cv_out_of_fold_predictions']):,} training-fold predictions. The full and PCA candidates each produced {int(digit_rows.loc['full', 'out_of_fold_errors'])} and {int(digit_rows.loc['pca', 'out_of_fold_errors'])} errors.

## Breast Cancer Wisconsin Diagnostic

The locked pipeline uses MinMaxScaler, {cancer['representation'].upper()} with {int(cancer['n_components'])} components, and k = {int(cancer['n_neighbors'])}. It produced {int(cancer['cv_out_of_fold_errors'])} errors in {int(cancer['cv_out_of_fold_predictions'])} training-fold predictions. The full and PCA candidates produced {int(cancer_rows.loc['full', 'out_of_fold_errors'])} and {int(cancer_rows.loc['pca', 'out_of_fold_errors'])} errors.

These settings are now fixed. LOOCV will evaluate these exact pipelines without tuning k, scaling, reduction method, or component count again.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    """Rank candidates and save the locked model configurations."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    candidates = pd.read_csv(COMPARISON_PATH)
    validate_candidates(candidates)
    ranked, selected = rank_and_select(candidates)

    ranked.to_csv(CANDIDATE_PATH, index=False)
    selected.to_csv(CONFIG_CSV_PATH, index=False)
    write_json_config(selected)
    plot_candidates(candidates)
    write_summary(selected, ranked)

    columns = [
        "dataset",
        "scaling",
        "representation",
        "n_components",
        "n_neighbors",
        "cv_out_of_fold_errors",
        "cv_pooled_accuracy",
    ]
    print(selected[columns].to_string(index=False))
    print("\nFinal KNN configurations are locked. The test set was not used.")


if __name__ == "__main__":
    main()
