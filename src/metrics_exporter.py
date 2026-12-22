from __future__ import annotations

import logging
import os
import time
from typing import Any

from prometheus_client import CollectorRegistry, Gauge, start_http_server

from src.config import setup_logging
from src.monitoring import collect_monitoring_snapshot

logger = logging.getLogger(__name__)


def build_registry(snapshot: dict[str, Any]) -> CollectorRegistry:
    """Create a Prometheus CollectorRegistry populated from a monitoring snapshot."""
    registry = CollectorRegistry()

    cur = snapshot["current_metrics"]
    base = snapshot["baseline_metrics"]
    drift = snapshot["drift"]
    fair = snapshot["fairness"]

    metrics_spec = [
        ("hr_model_f1_score", "Current F1 score of the HR churn model", cur["f1"]),
        ("hr_model_f1_baseline", "Baseline test F1 score of the HR churn model", base["f1"]),
        ("hr_model_recall_score", "Current Recall score of the HR churn model", cur["recall"]),
        (
            "hr_model_precision_score",
            "Current Precision score of the HR churn model",
            cur["precision"],
        ),
        ("hr_model_roc_auc", "Current ROC-AUC score of the HR churn model", cur["roc_auc"]),
        (
            "hr_target_positive_rate",
            "Share of positive Attrition labels in current batch",
            cur["positive_rate"],
        ),
        (
            "hr_data_drift_detected",
            "Evidently dataset-level drift flag (1=detected, 0=ok)",
            1.0 if drift["dataset_drift_detected"] else 0.0,
        ),
        (
            "hr_data_drift_share",
            "Share of drifted columns detected by Evidently",
            drift["share_of_drifted_columns"],
        ),
        (
            "hr_age_drift_detected",
            "Evidently drift flag for Age feature (1=detected, 0=ok)",
            1.0 if drift["age_drift_detected"] else 0.0,
        ),
        (
            "hr_age_drift_score",
            "Evidently drift statistic for Age feature",
            float(drift["age_drift_score"] or 0.0),
        ),
        (
            "hr_target_drift_detected",
            "Evidently drift flag for Attrition target (1=detected, 0=ok)",
            1.0 if drift["target_drift_detected"] else 0.0,
        ),
        (
            "hr_fairness_dpd",
            "Demographic Parity Difference by Gender",
            fair["demographic_parity_difference"],
        ),
        (
            "hr_fairness_eod",
            "Equal Opportunity Difference by Gender",
            fair["equal_opportunity_difference"],
        ),
        (
            "hr_fairness_disparate_impact",
            "Disparate Impact Ratio by Gender (80% rule >= 0.80)",
            fair["disparate_impact_ratio"],
        ),
    ]

    for name, doc, value in metrics_spec:
        g = Gauge(name, doc, registry=registry)
        g.set(float(value))

    return registry


def _sync_gauges(gauges: dict[str, Gauge], snapshot: dict[str, Any]) -> None:
    cur = snapshot["current_metrics"]
    base = snapshot["baseline_metrics"]
    drift = snapshot["drift"]
    fair = snapshot["fairness"]

    values = {
        "hr_model_f1_score": cur["f1"],
        "hr_model_f1_baseline": base["f1"],
        "hr_model_recall_score": cur["recall"],
        "hr_model_precision_score": cur["precision"],
        "hr_model_roc_auc": cur["roc_auc"],
        "hr_target_positive_rate": cur["positive_rate"],
        "hr_data_drift_detected": 1.0 if drift["dataset_drift_detected"] else 0.0,
        "hr_data_drift_share": drift["share_of_drifted_columns"],
        "hr_age_drift_detected": 1.0 if drift["age_drift_detected"] else 0.0,
        "hr_age_drift_score": float(drift["age_drift_score"] or 0.0),
        "hr_target_drift_detected": 1.0 if drift["target_drift_detected"] else 0.0,
        "hr_fairness_dpd": fair["demographic_parity_difference"],
        "hr_fairness_eod": fair["equal_opportunity_difference"],
        "hr_fairness_disparate_impact": fair["disparate_impact_ratio"],
    }
    for name, val in values.items():
        gauges[name].set(float(val))


def main() -> None:
    setup_logging()
    port = int(os.getenv("EXPORTER_PORT", "8000"))
    simulate = os.getenv("SIMULATE_DRIFT", "true").lower() in {"1", "true", "yes"}
    refresh_sec = int(os.getenv("REFRESH_INTERVAL_SEC", "60"))

    registry = CollectorRegistry()
    gauge_defs = {
        "hr_model_f1_score": "Current F1 score of the HR churn model",
        "hr_model_f1_baseline": "Baseline test F1 score of the HR churn model",
        "hr_model_recall_score": "Current Recall score of the HR churn model",
        "hr_model_precision_score": "Current Precision score of the HR churn model",
        "hr_model_roc_auc": "Current ROC-AUC score of the HR churn model",
        "hr_target_positive_rate": "Share of positive Attrition labels in current batch",
        "hr_data_drift_detected": "Evidently dataset-level drift flag (1=detected, 0=ok)",
        "hr_data_drift_share": "Share of drifted columns detected by Evidently",
        "hr_age_drift_detected": "Evidently drift flag for Age feature (1=detected, 0=ok)",
        "hr_age_drift_score": "Evidently drift statistic for Age feature",
        "hr_target_drift_detected": "Evidently drift flag for Attrition target (1=detected, 0=ok)",
        "hr_fairness_dpd": "Demographic Parity Difference by Gender",
        "hr_fairness_eod": "Equal Opportunity Difference by Gender",
        "hr_fairness_disparate_impact": "Disparate Impact Ratio by Gender (80% rule >= 0.80)",
    }
    gauges = {name: Gauge(name, doc, registry=registry) for name, doc in gauge_defs.items()}

    snapshot = collect_monitoring_snapshot(simulate=simulate, save_reports=True)
    _sync_gauges(gauges, snapshot)

    start_http_server(port, registry=registry)
    logger.info(
        "Exporter listening on :%s/metrics (drift=%s, f1=%.4f, baseline=%.4f)",
        port,
        simulate,
        snapshot["current_metrics"]["f1"],
        snapshot["baseline_metrics"]["f1"],
    )

    while True:
        time.sleep(refresh_sec)
        snapshot = collect_monitoring_snapshot(simulate=simulate, save_reports=False)
        _sync_gauges(gauges, snapshot)
        logger.info("Refreshed metrics: f1=%.4f", snapshot["current_metrics"]["f1"])


if __name__ == "__main__":
    main()
