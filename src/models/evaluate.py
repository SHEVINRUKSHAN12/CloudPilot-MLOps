from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(
    model: Any,
    X_test: Any,
    y_test: Any,
) -> dict[str, float]:
    """
    Evaluate a classification model and return its performance metrics.
    """

    predictions = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]

    elif hasattr(model, "decision_function"):
        decision_scores = model.decision_function(X_test)

        probabilities = (
            decision_scores - np.min(decision_scores)
        ) / (
            np.max(decision_scores)
            - np.min(decision_scores)
            + 1e-10
        )

    else:
        probabilities = predictions

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probabilities,
        ),
    }

    return metrics