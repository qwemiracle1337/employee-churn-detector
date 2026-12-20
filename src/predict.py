from __future__ import annotations

import logging
from typing import Any

import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import ARTIFACTS_DIR, MLFLOW_EXPERIMENT, THRESHOLD
from src.preprocessing import feature_engineering

logger = logging.getLogger(__name__)


def predict(model: Any, df_test: pd.DataFrame) -> dict[str, float]:
    X_test = feature_engineering(df_test.drop(columns=["Attrition"]))
    y_test = df_test["Attrition"]

    probs = model.predict_proba(X_test)[:, 1]
    y_pred = (probs >= THRESHOLD).astype(int)

    metrics = {
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
    }
    report = classification_report(y_test, y_pred)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "recall_score.txt").write_text(f"Recall: {metrics['recall']}")
    (ARTIFACTS_DIR / "classification_report.txt").write_text(report)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="Evaluation", nested=True):
        mlflow.log_metrics(metrics)
        mlflow.log_text(report, "classification_report.txt")

    logger.info(
        "recall=%.4f precision=%.4f accuracy=%.4f f1=%.4f roc_auc=%.4f",
        metrics["recall"],
        metrics["precision"],
        metrics["accuracy"],
        metrics["f1"],
        metrics["roc_auc"],
    )
    return metrics
