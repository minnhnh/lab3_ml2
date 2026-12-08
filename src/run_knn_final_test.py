"""Evaluate the previously locked KNN pipelines once on the held-out test rows."""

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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.data_utils import load_classification_datasets, load_saved_split
from src.run_knn_loocv import build_pipeline, load_configurations


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"
SUMMARY_PATH = ROOT / "outputs" / "knn_final_test_summary.md"
RESULTS_PATH = TABLES / "knn_final_test_metrics.csv"
PREDICTIONS_PATH = TABLES / "knn_final_test_predictions.csv"
CLASS_METRICS_PATH = TABLES / "knn_final_test_class_metrics.csv"
CONFUSION_PATH = TABLES / "knn_final_test_confusion_matrix.csv"
FIGURE_PATH = FIGURES / "knn_final_test_confusion_matrices.png"


def main() -> None:
    configs = load_configurations()
    datasets = load_classification_datasets()
    locked = pd.read_csv(TABLES / "knn_final_config.csv").set_index("dataset")
    results: list[dict[str, object]] = []
    predictions: list[dict[str, object]] = []
    class_results: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    matrices: dict[str, np.ndarray] = {}

    for name in ("digits", "breast_cancer"):
        config = configs[name]
        chosen = locked.loc[name]
        for key in ("scaling", "representation", "n_components", "n_neighbors"):
            if str(config[key]) != str(chosen[key]):
                raise ValueError(f"Locked configuration differs for {name}: {key}")
        if bool(chosen["test_set_used_for_selection"]):
            raise ValueError(f"Test data was used during selection for {name}")

        split = load_saved_split(datasets[name], TABLES / "data_split_indices.csv")
        if set(split.train_indices) & set(split.test_indices):
            raise ValueError(f"Train/test overlap for {name}")
        model = build_pipeline(config)
        start = perf_counter()
        model.fit(split.X_train, split.y_train)
        fit_seconds = perf_counter() - start
        start = perf_counter()
        predicted = model.predict(split.X_test)
        predict_seconds = perf_counter() - start
        actual = split.y_test.to_numpy()
        labels = sorted(int(x) for x in np.unique(datasets[name].y))
        matrix = confusion_matrix(actual, predicted, labels=labels)
        matrices[name] = matrix
        n_errors = int(np.count_nonzero(actual != predicted))
        precision, recall, f1, support = precision_recall_fscore_support(
            actual, predicted, labels=labels, zero_division=0
        )
        results.append(
            {
                "dataset": name,
                "train_samples": len(split.train_indices),
                "test_samples": len(split.test_indices),
                "errors": n_errors,
                "accuracy": accuracy_score(actual, predicted),
                "classification_error": n_errors / len(actual),
                "macro_precision": float(np.mean(precision)),
                "macro_recall": float(np.mean(recall)),
                "macro_f1": float(np.mean(f1)),
                "balanced_accuracy": balanced_accuracy_score(actual, predicted),
                "fit_seconds": fit_seconds,
                "predict_seconds": predict_seconds,
                "scaling": config["scaling"],
                "representation": config["representation"],
                "n_components": config["n_components"],
                "n_neighbors": config["n_neighbors"],
            }
        )
        for row_index, truth, estimate in zip(split.test_indices, actual, predicted):
            predictions.append(
                {
                    "dataset": name,
                    "row_index": row_index,
                    "actual_class": int(truth),
                    "predicted_class": int(estimate),
                    "correct": bool(truth == estimate),
                }
            )
        for position, label in enumerate(labels):
            class_results.append(
                {
                    "dataset": name,
                    "class_id": label,
                    "class_name": datasets[name].class_names[label],
                    "support": int(support[position]),
                    "precision": float(precision[position]),
                    "recall": float(recall[position]),
                    "f1": float(f1[position]),
                }
            )
            for predicted_position, predicted_label in enumerate(labels):
                confusion_rows.append(
                    {
                        "dataset": name,
                        "actual_class": label,
                        "predicted_class": predicted_label,
                        "count": int(matrix[position, predicted_position]),
                    }
                )

    result_table = pd.DataFrame(results)
    prediction_table = pd.DataFrame(predictions)
    split_table = pd.read_csv(TABLES / "data_split_indices.csv")
    for name in configs:
        expected = set(split_table.loc[(split_table.dataset == name) & (split_table.split == "test"), "row_index"])
        observed = prediction_table.loc[prediction_table.dataset == name, "row_index"]
        if len(observed) != len(expected) or set(observed) != expected or observed.duplicated().any():
            raise ValueError(f"Incomplete or repeated test predictions for {name}")
    if not np.array_equal(
        result_table["errors"].to_numpy(),
        prediction_table.assign(error=~prediction_table.correct).groupby("dataset", sort=False).error.sum().to_numpy(),
    ):
        raise ValueError("Prediction errors differ from summary")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    result_table.to_csv(RESULTS_PATH, index=False)
    prediction_table.to_csv(PREDICTIONS_PATH, index=False)
    pd.DataFrame(class_results).to_csv(CLASS_METRICS_PATH, index=False)
    pd.DataFrame(confusion_rows).to_csv(CONFUSION_PATH, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, name in zip(axes, ("digits", "breast_cancer")):
        matrix = matrices[name]
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(datasets[name].display_name)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("Actual class")
        axis.set_xticks(range(matrix.shape[0]))
        axis.set_yticks(range(matrix.shape[0]))
        axis.set_xticklabels(datasets[name].class_names)
        axis.set_yticklabels(datasets[name].class_names)
        threshold = matrix.max() / 2
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                          color="white" if matrix[row, col] > threshold else "black", fontsize=8)
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)

    lines = [
        "# Final KNN test evaluation",
        "",
        "The saved training and test indices and the previously selected configurations were used. Each pipeline was fitted once on its complete training partition. Scaling and SVD were fitted inside that pipeline. No model setting was changed after viewing test predictions.",
        "",
    ]
    for row in result_table.itertuples():
        lines.extend([
            f"## {datasets[row.dataset].display_name}",
            "",
            f"- Training samples: {row.train_samples}; test samples: {row.test_samples}.",
            f"- Test errors: {row.errors}; accuracy: {row.accuracy:.4f}; classification error: {row.classification_error:.4f}.",
            f"- Macro precision: {row.macro_precision:.4f}; macro recall: {row.macro_recall:.4f}; macro F1: {row.macro_f1:.4f}; balanced accuracy: {row.balanced_accuracy:.4f}.",
            f"- Locked settings: {row.scaling} scaling, {row.representation} with {row.n_components} components, k = {row.n_neighbors}.",
            "",
        ])
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(result_table.to_string(index=False))
    print("Saved predictions, class metrics, confusion matrices, plot, and summary.")


if __name__ == "__main__":
    main()
