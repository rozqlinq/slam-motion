
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix
)


def compute_metrics(y_true, y_pred, num_classes: int = 7) -> dict:
    labels = list(range(num_classes))

    accuracy = accuracy_score(y_true, y_pred)

    macro_f1 = f1_score(
        y_true, y_pred,
        labels=labels,
        average="macro",
        zero_division=0
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred,
        labels=labels,
        zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # Check if any class is missing
    for i in range(num_classes):
        if support[i] == 0:
            print(f"WARNING: Class {i} has zero support. Its F1 is counted as 0.")

    return {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist()
        },
        "confusion": cm
    }


def metrics_from_predictions(
    df_or_path, condition: str = "ordered", num_classes: int = 7
) -> dict:

    # Load predictions
    if isinstance(df_or_path, pd.DataFrame):
        df = df_or_path
    else:
        df = pd.read_csv(df_or_path)

    # Select the condition we want to evaluate
    df = df[df["condition"] == condition]

    return compute_metrics(df["label"], df["pred"], num_classes)


def per_class_table(metrics: dict, class_names: list[str]) -> pd.DataFrame:
    results = metrics["per_class"]

    if len(class_names) != len(results["f1"]):
        raise ValueError("Number of class names does not match.")

    df = pd.DataFrame({
        "class": class_names,
        "precision": results["precision"],
        "recall": results["recall"],
        "f1": results["f1"],
        "support": results["support"]
    })

    # Add macro averages
    avg = pd.DataFrame([{
        "class": "macro avg",
        "precision": df["precision"].mean(),
        "recall": df["recall"].mean(),
        "f1": df["f1"].mean(),
        "support": int(df["support"].sum())
    }])

    return pd.concat([df, avg], ignore_index=True)


def load_class_names(path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        names = json.load(f)

    return names


if __name__ == "__main__":
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    results = compute_metrics(y_true, y_pred, num_classes=3)

    assert abs(results["accuracy"] - 0.6667) < 0.001
    assert abs(results["macro_f1"] - 0.6556) < 0.001

    expected_f1 = [0.5, 0.8, 0.6667]
    assert np.allclose(results["per_class"]["f1"], expected_f1, atol=0.001)

    expected_cm = [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1]
    ]
    assert np.array_equal(results["confusion"], expected_cm)

    # Test when class 2 is missing
    missing = compute_metrics(
        [0, 0, 1],
        [0, 1, 1],
        num_classes=3
    )

    assert missing["per_class"]["support"][2] == 0

    print("ALL METRIC CHECKS PASSED")
