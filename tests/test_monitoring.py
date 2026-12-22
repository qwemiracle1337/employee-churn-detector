import numpy as np
from prometheus_client import generate_latest

from src.config import ALERT_F1_THRESHOLD
from src.metrics_exporter import build_registry
from src.monitoring import (
    collect_monitoring_snapshot,
    compute_fairness_by_gender,
    load_reference_and_current,
    simulate_drift,
)


def test_simulate_drift_shifts_age_and_target_balance():
    _, cur = load_reference_and_current()
    drifted = simulate_drift(cur, age_shift=5, target_positive_rate=0.40, seed=42)

    assert np.allclose(drifted["Age"].to_numpy() - cur["Age"].to_numpy(), 5)
    assert cur["Attrition"].mean() < 0.25
    assert 0.38 <= drifted["Attrition"].mean() <= 0.42


def test_evidently_detects_drift_and_f1_drops_below_alert_threshold():
    snapshot = collect_monitoring_snapshot(simulate=True, save_reports=False)

    assert snapshot["drift"]["age_drift_detected"] is True
    assert snapshot["drift"]["target_drift_detected"] is True
    assert snapshot["baseline_metrics"]["f1"] >= ALERT_F1_THRESHOLD
    assert snapshot["current_metrics"]["f1"] < ALERT_F1_THRESHOLD


def test_fairness_by_gender_metrics_are_valid():
    _, cur = load_reference_and_current()
    y_true = cur["Attrition"].to_numpy()
    y_pred = y_true.copy()

    report = compute_fairness_by_gender(cur, y_true, y_pred, group_col="Gender", json_path=None)
    assert set(report["groups"].keys()) == {"Female", "Male"}
    assert 0.0 <= report["demographic_parity_difference"] <= 1.0
    assert 0.0 <= report["disparate_impact_ratio"] <= 1.0
    assert report["equal_opportunity_difference"] == 0.0


def test_prometheus_registry_exports_f1_and_drift_metrics():
    snapshot = collect_monitoring_snapshot(simulate=True, save_reports=False)
    registry = build_registry(snapshot)
    payload = generate_latest(registry).decode("utf-8")

    for metric_name in (
        "hr_model_f1_score",
        "hr_model_f1_baseline",
        "hr_age_drift_detected",
        "hr_target_drift_detected",
        "hr_fairness_dpd",
        "hr_fairness_disparate_impact",
    ):
        assert metric_name in payload
