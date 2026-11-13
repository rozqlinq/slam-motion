
"""Evaluation metrics for surgical action recognition."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, num_classes: int = 7) -> dict:
    """Compute classification metrics across all classes."""
    labels = list(range(num_classes))
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    accuracy = float(accuracy_score(y_true, y_pred))

    # Include every class, even if it is absent from the data.
    macro_f1 = float(
        f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    # Rows represent true labels; columns represent predictions.
    confusion = confusion_matrix(
        y_true, y_pred, labels=labels
    )

    # An absent class contributes zero to the macro-F1.
    for class_index, count in enumerate(support):
        if count == 0:
            print(
                f"WARNING: Class {class_index} has zero support "
                "in y_true; its F1 counts as 0 in macro-F1."
            )

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.astype(int).tolist(),
        },
        "confusion": confusion,
    }


def metrics_from_predictions(
    df_or_path, condition: str = "ordered", num_classes: int = 7
) -> dict:
    """Compute metrics from a predictions DataFrame or CSV."""
    if isinstance(df_or_path, pd.DataFrame):
        df = df_or_path
    else:
        df = pd.read_csv(df_or_path)

    # Evaluate only the requested experimental condition.
    filtered = df.loc[df["condition"] == condition]

    return compute_metrics(
        filtered["label"],
        filtered["pred"],
        num_classes=num_classes,
    )


def per_class_table(
    metrics: dict, class_names: list[str]
) -> pd.DataFrame:
    """Return per-class metrics and a macro-average row."""
    per_class = metrics["per_class"]

    if len(class_names) != len(per_class["f1"]):
        raise ValueError("Number of class names must match metrics.")

    table = pd.DataFrame({
        "class": class_names,
        "precision": per_class["precision"],
        "recall": per_class["recall"],
        "f1": per_class["f1"],
        "support": per_class["support"],
    })

    # Macro averages give every class equal importance.
    macro_row = pd.DataFrame([{
        "class": "macro avg",
        "precision": table["precision"].mean(),
        "recall": table["recall"].mean(),
        "f1": table["f1"].mean(),
        "support": int(table["support"].sum()),
    }])

    return pd.concat([table, macro_row], ignore_index=True)


def load_class_names(path) -> list[str]:
    """Read class names from a JSON list."""
    with Path(path).open("r", encoding="utf-8") as file:
        return json.load(file)


if __name__ == "__main__":
    # Hand-checked three-class example.
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    metrics = compute_metrics(y_true, y_pred, num_classes=3)

    assert np.isclose(metrics["accuracy"], 0.6667, atol=1e-3)
    assert np.isclose(metrics["macro_f1"], 0.6556, atol=1e-3)

    assert np.allclose(
        metrics["per_class"]["f1"],
        [0.5, 0.8, 0.6667],
        atol=1e-3,
    )

    expected_confusion = np.array([
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ])
    assert np.array_equal(
        metrics["confusion"], expected_confusion
    )

    # Class 2 is absent; compute_metrics must print a warning.
    missing_class_metrics = compute_metrics(
        [0, 0, 1], [0, 1, 1], num_classes=3
    )
    assert missing_class_metrics["per_class"]["support"][2] == 0

    print("ALL METRIC CHECKS PASSED")
