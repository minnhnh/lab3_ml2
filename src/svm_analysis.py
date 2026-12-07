"""Reproducible SVM experiments for Labwork 3, Classification I.

Run from the repository root with::

    python src/svm_analysis.py

All model selection uses the training split only. Scaling is part of each
scikit-learn Pipeline, so every cross-validation fold fits its own scaler.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_SPLITS = 5
PRIMARY_SCORING = "f1_macro"


def load_datasets() -> dict[str, dict[str, Any]]:
    """Load the two agreed scikit-learn datasets and their readable labels."""
    digits = load_digits()
    cancer = load_breast_cancer()
    return {
        "Digits": {
            "X": digits.data,
            "y": digits.target,
            "feature_names": list(digits.feature_names),
            "class_names": [str(label) for label in digits.target_names],
            "description": "1,797 8x8 handwritten digit images represented by 64 pixel-intensity features; 10 classes.",
        },
        "Breast Cancer": {
            "X": cancer.data,
            "y": cancer.target,
            "feature_names": list(cancer.feature_names),
            # sklearn encodes malignant as 0 and benign as 1 in this dataset.
            "class_names": list(cancer.target_names),
            "description": "569 diagnostic cases represented by 30 numeric measurements; malignant and benign classes.",
        },
    }


def make_split(data: dict[str, Any]) -> tuple[np.ndarray, ...]:
    return train_test_split(
        data["X"],
        data["y"],
        test_size=TEST_SIZE,
        stratify=data["y"],
        random_state=RANDOM_STATE,
    )


def build_search_spaces() -> dict[str, list[dict[str, Any]]]:
    """Return explicit kernel-specific grids; irrelevant parameters are omitted."""
    return {
        "linear": [{"svc__kernel": ["linear"], "svc__C": [0.01, 0.1, 1, 10, 100]}],
        "polynomial": [
            {
                "svc__kernel": ["poly"],
                "svc__C": [0.1, 1, 10],
                "svc__gamma": ["scale", 0.001, 0.01, 0.1],
                "svc__degree": [2, 3, 4],
            }
        ],
        "RBF": [
            {
                "svc__kernel": ["rbf"],
                "svc__C": [0.1, 1, 10, 100],
                "svc__gamma": ["scale", 0.001, 0.01, 0.1, 1],
            }
        ],
    }


def metric_row(
    dataset: str,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fit_seconds: float,
    predict_seconds: float,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "classification_error": 1 - accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    }


def save_class_distribution(datasets: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset_name, data in datasets.items():
        X_train, X_test, y_train, y_test = make_split(data)
        for split_name, labels in (
            ("all", data["y"]),
            ("train", y_train),
            ("test", y_test),
        ):
            values, counts = np.unique(labels, return_counts=True)
            for value, count in zip(values, counts):
                rows.append(
                    {
                        "dataset": dataset_name,
                        "split": split_name,
                        "class_label": int(value),
                        "class_name": data["class_names"][int(value)],
                        "count": int(count),
                        "proportion": float(count / len(labels)),
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "svm_class_distribution.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, (dataset_name, subset) in zip(axes, frame[frame["split"] == "all"].groupby("dataset", sort=False)):
        ax.bar(subset["class_name"], subset["count"], color="#4c78a8")
        ax.set_title(dataset_name)
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of samples")
        ax.tick_params(axis="x", rotation=35)
        for index, count in enumerate(subset["count"]):
            ax.text(index, count, str(count), ha="center", va="bottom", fontsize=9)
    fig.suptitle("Class counts before the stratified 80/20 split")
    fig.savefig(FIGURES / "svm_class_distribution.png", dpi=180)
    plt.close(fig)
    return frame


def save_pca_visualizations(datasets: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Project using scaler/PCA fitted only on training data for each dataset."""
    rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, (dataset_name, data) in zip(axes, datasets.items()):
        X_train, X_test, y_train, y_test = make_split(data)
        scaler = StandardScaler().fit(X_train)
        train_scaled = scaler.transform(X_train)
        test_scaled = scaler.transform(X_test)
        pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(train_scaled)
        train_pc = pca.transform(train_scaled)
        test_pc = pca.transform(test_scaled)
        for label in np.unique(data["y"]):
            mask = y_train == label
            ax.scatter(
                train_pc[mask, 0],
                train_pc[mask, 1],
                s=14 if dataset_name == "Digits" else 24,
                alpha=0.55,
                label=data["class_names"][int(label)],
            )
        # Show held-out points as small unfilled marks; they are never used to fit PCA.
        for label in np.unique(data["y"]):
            mask = y_test == label
            ax.scatter(
                test_pc[mask, 0],
                test_pc[mask, 1],
                s=18 if dataset_name == "Digits" else 28,
                facecolors="none",
                edgecolors="black",
                linewidths=0.4,
                alpha=0.6,
            )
        ratio = pca.explained_variance_ratio_
        ax.set_title(f"{dataset_name}\nPC1+PC2 explain {ratio.sum():.1%} of variance")
        ax.set_xlabel(f"PC1 ({ratio[0]:.1%})")
        ax.set_ylabel(f"PC2 ({ratio[1]:.1%})")
        if len(data["class_names"]) <= 10:
            ax.legend(title="Training class", fontsize=8, ncol=2, loc="best")
        rows.append(
            {
                "dataset": dataset_name,
                "pc1_explained_variance_ratio": ratio[0],
                "pc2_explained_variance_ratio": ratio[1],
                "two_component_cumulative_ratio": ratio.sum(),
                "pca_fit_samples": len(y_train),
            }
        )
    fig.suptitle("PCA projections (PCA fitted on training split only)")
    fig.savefig(FIGURES / "svm_pca_projections.png", dpi=180)
    plt.close(fig)
    frame = pd.DataFrame(rows)
    frame.to_csv(TABLES / "svm_pca_variance.csv", index=False)
    return frame


def save_confusion_matrix(
    dataset: str,
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    fig, ax = plt.subplots(figsize=(8, 6) if len(class_names) > 2 else (5, 4), constrained_layout=True)
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Count")
    ax.set_xticks(np.arange(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(class_names)), labels=class_names)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{dataset}: {model_name}\nTest-set confusion matrix")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
                fontsize=8,
            )
    safe_dataset = dataset.lower().replace(" ", "_")
    safe_model = model_name.lower().replace(" ", "_").replace("/", "_")
    fig.savefig(FIGURES / f"svm_confusion_{safe_dataset}_{safe_model}.png", dpi=180)
    plt.close(fig)


def summarize_hyperparameter_effects(grid_results: pd.DataFrame) -> pd.DataFrame:
    """Average CV macro-F1 by each parameter value, marginalizing other values."""
    rows: list[dict[str, Any]] = []
    for _, result in grid_results.iterrows():
        params = {
            key.replace("svc__", ""): value
            for key, value in json.loads(result["params"]).items()
        }
        for parameter in ("C", "gamma", "degree"):
            if parameter in params:
                rows.append(
                    {
                        "dataset": result["dataset"],
                        "kernel": result["kernel"],
                        "parameter": parameter,
                        "value": str(params[parameter]),
                        "cv_macro_f1": result["mean_cv_macro_f1"],
                    }
                )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["dataset", "kernel", "parameter", "value"], sort=False)["cv_macro_f1"]
        .agg(mean_cv_macro_f1="mean", std_across_other_params="std", configurations_averaged="count")
        .reset_index()
    )

    parameter_order = {
        "C": ["0.01", "0.1", "1", "10", "100"],
        "gamma": ["scale", "0.001", "0.01", "0.1", "1"],
        "degree": ["2", "3", "4"],
    }
    fig, axes = plt.subplots(3, 2, figsize=(12, 11), constrained_layout=True)
    for row_index, parameter in enumerate(("C", "gamma", "degree")):
        for column_index, dataset_name in enumerate(("Digits", "Breast Cancer")):
            ax = axes[row_index, column_index]
            subset = summary[
                (summary["dataset"] == dataset_name)
                & (summary["parameter"] == parameter)
            ]
            for kernel in ("linear", "polynomial", "RBF"):
                line = subset[subset["kernel"] == kernel]
                if line.empty:
                    continue
                order = [value for value in parameter_order[parameter] if value in set(line["value"])]
                line = line.set_index("value").loc[order].reset_index()
                ax.plot(
                    line["value"],
                    line["mean_cv_macro_f1"],
                    marker="o",
                    label=kernel,
                )
            ax.set_title(f"{dataset_name}: {parameter}")
            ax.set_xlabel(parameter)
            ax.set_ylabel("Mean CV macro-F1 across other parameters")
            ax.set_ylim(bottom=max(0.0, min(0.9, float(subset["mean_cv_macro_f1"].min()) - 0.03)))
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8)
    fig.suptitle("Marginal hyperparameter effects (training CV only)")
    fig.savefig(FIGURES / "svm_hyperparameter_sensitivity.png", dpi=180)
    plt.close(fig)
    return summary


def run_experiments() -> dict[str, pd.DataFrame]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets()
    class_distribution = save_class_distribution(datasets)
    pca_summary = save_pca_visualizations(datasets)

    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    param_grids = build_search_spaces()
    grid_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []
    predictions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, list[str]]] = {}
    best_estimators: dict[str, Pipeline] = {}

    for dataset_name, data in datasets.items():
        X_train, X_test, y_train, y_test = make_split(data)
        for kernel_name, grid in param_grids.items():
            search = GridSearchCV(
                estimator=Pipeline([("scaler", StandardScaler()), ("svc", SVC())]),
                param_grid=grid,
                scoring=PRIMARY_SCORING,
                cv=cv,
                n_jobs=-1,
                refit=True,
                return_train_score=False,
                error_score="raise",
            )
            search.fit(X_train, y_train)

            cv_results = pd.DataFrame(search.cv_results_)
            for _, result in cv_results.iterrows():
                params = result["params"]
                grid_rows.append(
                    {
                        "dataset": dataset_name,
                        "kernel": kernel_name,
                        "params": json.dumps(params, sort_keys=True, default=str),
                        "mean_cv_macro_f1": result["mean_test_score"],
                        "std_cv_macro_f1": result["std_test_score"],
                        "rank_cv_macro_f1": int(result["rank_test_score"]),
                    }
                )

            estimator = search.best_estimator_
            best_estimators[dataset_name + "|" + kernel_name] = estimator
            predict_start = time.perf_counter()
            y_pred = estimator.predict(X_test)
            predict_seconds = time.perf_counter() - predict_start
            best_params = {key.replace("svc__", ""): value for key, value in search.best_params_.items()}
            best_rows.append(
                {
                    "dataset": dataset_name,
                    "kernel": kernel_name,
                    "best_params": json.dumps(best_params, sort_keys=True, default=str),
                    "best_cv_macro_f1": search.best_score_,
                    "cv_folds": N_SPLITS,
                    "refit_seconds": search.refit_time_,
                }
            )
            row = metric_row(
                dataset_name,
                f"{kernel_name} (CV-selected)",
                y_test,
                y_pred,
                search.refit_time_,
                predict_seconds,
            )
            row["selected_params"] = json.dumps(best_params, sort_keys=True, default=str)
            row["cv_macro_f1"] = search.best_score_
            test_rows.append(row)
            predictions[(dataset_name, kernel_name)] = (y_test, y_pred, data["class_names"])
            report = classification_report(
                y_test,
                y_pred,
                labels=np.arange(len(data["class_names"])),
                target_names=data["class_names"],
                output_dict=True,
                zero_division=0,
            )
            for class_name, values in report.items():
                if isinstance(values, dict):
                    report_rows.append(
                        {
                            "dataset": dataset_name,
                            "model": f"{kernel_name} (CV-selected)",
                            "class_or_average": class_name,
                            **values,
                        }
                    )
            print(
                f"{dataset_name} | {kernel_name}: best CV macro-F1={search.best_score_:.4f}, "
                f"test accuracy={accuracy_score(y_test, y_pred):.4f}, params={best_params}"
            )

    # The required multiclass strategy comparison uses the Digits model selected
    # from the training-only CV results above. Both wrappers use the same kernel
    # and hyperparameters to make the strategy comparison interpretable.
    digits_data = datasets["Digits"]
    X_train, X_test, y_train, y_test = make_split(digits_data)
    selected_kernel = max(
        param_grids,
        key=lambda kernel: next(
            row["best_cv_macro_f1"]
            for row in best_rows
            if row["dataset"] == "Digits" and row["kernel"] == kernel
        ),
    )
    selected_estimator = best_estimators["Digits|" + selected_kernel]
    base_svc = selected_estimator.named_steps["svc"]
    multiclass_rows: list[dict[str, Any]] = []
    for strategy_name, wrapper in (
        ("One-vs-One", OneVsOneClassifier),
        ("One-vs-Rest", OneVsRestClassifier),
    ):
        classifier = wrapper(SVC(**base_svc.get_params()))
        model = Pipeline([("scaler", StandardScaler()), ("classifier", classifier)])
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        predict_seconds = time.perf_counter() - start
        row = metric_row(
            "Digits",
            strategy_name,
            y_test,
            y_pred,
            fit_seconds,
            predict_seconds,
        )
        row["base_kernel"] = selected_kernel
        row["base_params"] = json.dumps(
            {key: value for key, value in base_svc.get_params().items() if key in {"C", "kernel", "gamma", "degree"}},
            sort_keys=True,
            default=str,
        )
        multiclass_rows.append(row)
        test_rows.append(row)
        predictions[("Digits", strategy_name)] = (y_test, y_pred, digits_data["class_names"])
        report = classification_report(
            y_test,
            y_pred,
            labels=np.arange(len(digits_data["class_names"])),
            target_names=digits_data["class_names"],
            output_dict=True,
            zero_division=0,
        )
        for class_name, values in report.items():
            if isinstance(values, dict):
                report_rows.append(
                    {
                        "dataset": "Digits",
                        "model": strategy_name,
                        "class_or_average": class_name,
                        **values,
                    }
                )
        print(
            f"Digits | {strategy_name}: test accuracy={row['accuracy']:.4f}, "
            f"macro-F1={row['f1_macro']:.4f}, fit={fit_seconds:.3f}s, predict={predict_seconds:.3f}s"
        )

    for (dataset_name, model_name), (y_true, y_pred, class_names) in predictions.items():
        save_confusion_matrix(dataset_name, model_name, y_true, y_pred, class_names)

    metrics = pd.DataFrame(test_rows)
    best_frame = pd.DataFrame(best_rows)
    grid_frame = pd.DataFrame(grid_rows)
    sensitivity_frame = summarize_hyperparameter_effects(grid_frame)
    class_report = pd.DataFrame(report_rows)
    multiclass = pd.DataFrame(multiclass_rows)

    metrics.to_csv(TABLES / "svm_test_metrics.csv", index=False)
    best_frame.to_csv(TABLES / "svm_best_cv_models.csv", index=False)
    grid_frame.to_csv(TABLES / "svm_cv_grid_results.csv", index=False)
    sensitivity_frame.to_csv(TABLES / "svm_hyperparameter_sensitivity.csv", index=False)
    class_report.to_csv(TABLES / "svm_classification_report.csv", index=False)
    multiclass.to_csv(TABLES / "svm_digits_ovo_ovr.csv", index=False)

    kernel_metrics = metrics[metrics["model"].str.endswith("(CV-selected)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, (dataset_name, subset) in zip(axes, kernel_metrics.groupby("dataset", sort=False)):
        x = np.arange(len(subset))
        width = 0.36
        ax.bar(x - width / 2, subset["cv_macro_f1"], width, label="Training CV macro-F1")
        ax.bar(x + width / 2, subset["f1_macro"], width, label="Test macro-F1")
        ax.set_xticks(x, labels=subset["model"].str.replace(" (CV-selected)", "", regex=False))
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Macro F1")
        ax.set_title(dataset_name)
        ax.legend(fontsize=8)
    fig.suptitle("Kernel comparison: CV selection and held-out test scores")
    fig.savefig(FIGURES / "svm_kernel_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, metric in zip(axes, ("accuracy", "f1_macro")):
        axes_rows = multiclass
        x = np.arange(len(axes_rows))
        ax.bar(x, axes_rows[metric], color=["#4c78a8", "#f58518"])
        ax.set_xticks(x, labels=axes_rows["model"])
        ax.set_ylim(0, 1.05)
        ax.set_title("Accuracy" if metric == "accuracy" else "Macro F1")
        ax.set_ylabel("Score")
        for index, score in enumerate(axes_rows[metric]):
            ax.text(index, score + 0.01, f"{score:.3f}", ha="center", fontsize=9)
    fig.suptitle(f"Digits: One-vs-One and One-vs-Rest (base kernel: {selected_kernel})")
    fig.savefig(FIGURES / "svm_digits_ovo_ovr.png", dpi=180)
    plt.close(fig)

    print("\nSaved SVM tables to", TABLES)
    print("Saved SVM figures to", FIGURES)
    return {
        "class_distribution": class_distribution,
        "pca_summary": pca_summary,
        "grid_results": grid_frame,
        "hyperparameter_sensitivity": sensitivity_frame,
        "best_cv_models": best_frame,
        "test_metrics": metrics,
        "classification_report": class_report,
        "digits_ovo_ovr": multiclass,
    }


if __name__ == "__main__":
    run_experiments()
