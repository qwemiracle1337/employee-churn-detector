from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import ClassificationPreset, DataDriftPreset, TargetDriftPreset
from evidently.report import Report
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import (
    DATA_RAW,
    DRIFT_REPORT_HTML,
    DRIFT_REPORT_JSON,
    FAIRNESS_REPORT_JSON,
    PRODUCTION_MODEL_PATH,
    THRESHOLD,
    setup_logging,
)
from src.load_data import encode_attrition
from src.ml_model import train_model
from src.preprocessing import feature_engineering
from src.save_model import register_model

logger = logging.getLogger(__name__)


def load_reference_and_current() -> tuple[pd.DataFrame, pd.DataFrame]:
    ref = pd.read_csv(DATA_RAW / "raw_eda_hr_train.csv")
    cur = pd.read_csv(DATA_RAW / "raw_eda_hr_test.csv")
    ref["Attrition"] = encode_attrition(ref["Attrition"])
    cur["Attrition"] = encode_attrition(cur["Attrition"])
    return ref, cur


def ensure_production_model(ref_df: pd.DataFrame) -> Any:
    if PRODUCTION_MODEL_PATH.exists():
        return joblib.load(PRODUCTION_MODEL_PATH)
    model = train_model(ref_df)
    _, cur_df = load_reference_and_current()
    metrics = evaluate_predictions(model, cur_df)["metrics"]
    register_model(model, metrics)
    return model


def simulate_drift(
    df: pd.DataFrame,
    age_shift: int = 5,
    target_positive_rate: float = 0.40,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate realistic covariate and target/concept drift on HR data.

    - Shifts Age by +age_shift years (demographic shift).
    - Shifts MonthlyIncome by +25% (salary inflation shift).
    - Increases Attrition positive class share to target_positive_rate by flipping
      a reproducible subset of negative examples (simulating a sudden retention crisis).
    """
    rng = np.random.default_rng(seed)
    drifted = df.copy()

    if "Age" in drifted.columns:
        drifted["Age"] = drifted["Age"] + age_shift
    if "MonthlyIncome" in drifted.columns:
        drifted["MonthlyIncome"] = (drifted["MonthlyIncome"] * 1.25).round().astype(int)

    if "Attrition" in drifted.columns:
        y = encode_attrition(drifted["Attrition"]).to_numpy(copy=True)
        n_total = len(y)
        desired_pos = int(round(n_total * target_positive_rate))
        cur_pos = int(y.sum())
        if desired_pos > cur_pos:
            neg_idx = np.where(y == 0)[0]
            n_flip = min(desired_pos - cur_pos, len(neg_idx))
            flip_idx = rng.choice(neg_idx, size=n_flip, replace=False)
            y[flip_idx] = 1
        elif desired_pos < cur_pos:
            pos_idx = np.where(y == 1)[0]
            n_flip = min(cur_pos - desired_pos, len(pos_idx))
            flip_idx = rng.choice(pos_idx, size=n_flip, replace=False)
            y[flip_idx] = 0
        drifted["Attrition"] = y

    return drifted


def evaluate_predictions(model: Any, df: pd.DataFrame) -> dict[str, Any]:
    X = feature_engineering(df.drop(columns=["Attrition"]))
    y_true = encode_attrition(df["Attrition"]).to_numpy()
    probs = model.predict_proba(X)[:, 1]
    y_pred = (probs >= THRESHOLD).astype(int)

    metrics = {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "positive_rate": float(y_true.mean()),
    }
    return {"metrics": metrics, "y_true": y_true, "y_pred": y_pred, "probs": probs}


def run_evidently_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    model: Any,
    html_path: Path | None = DRIFT_REPORT_HTML,
    json_path: Path | None = DRIFT_REPORT_JSON,
) -> dict[str, Any]:
    """Run Evidently DataDrift + TargetDrift + Classification report and return summary."""
    ref = reference_df.copy()
    cur = current_df.copy()
    ref["Attrition"] = encode_attrition(ref["Attrition"])
    cur["Attrition"] = encode_attrition(cur["Attrition"])

    ref["prediction"] = evaluate_predictions(model, ref)["y_pred"]
    cur["prediction"] = evaluate_predictions(model, cur)["y_pred"]

    # Exclude constant/ID columns so Evidently evaluates meaningful features + target/prediction
    drop_noise = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
    ref = ref.drop(columns=[c for c in drop_noise if c in ref.columns])
    cur = cur.drop(columns=[c for c in drop_noise if c in cur.columns])

    col_mapping = ColumnMapping(target="Attrition", prediction="prediction")
    report = Report(
        metrics=[
            DataDriftPreset(),
            TargetDriftPreset(),
            ClassificationPreset(),
        ]
    )
    report.run(reference_data=ref, current_data=cur, column_mapping=col_mapping)

    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(html_path))

    raw = report.as_dict()
    summary: dict[str, Any] = {
        "dataset_drift_detected": False,
        "number_of_columns": 0,
        "number_of_drifted_columns": 0,
        "share_of_drifted_columns": 0.0,
        "age_drift_detected": False,
        "age_drift_score": None,
        "target_drift_detected": False,
        "target_drift_score": None,
        "reference_positive_rate": round(float(ref["Attrition"].mean()), 4),
        "current_positive_rate": round(float(cur["Attrition"].mean()), 4),
        "drifted_columns": [],
    }

    for entry in raw.get("metrics", []):
        metric_name = entry.get("metric", "")
        result = entry.get("result", {})

        if metric_name == "DatasetDriftMetric":
            summary["dataset_drift_detected"] = bool(result.get("dataset_drift", False))
            summary["number_of_columns"] = int(result.get("number_of_columns", 0))
            summary["number_of_drifted_columns"] = int(result.get("number_of_drifted_columns", 0))
            summary["share_of_drifted_columns"] = round(
                float(result.get("share_of_drifted_columns", 0.0)), 4
            )
        elif metric_name == "DataDriftTable":
            by_col = result.get("drift_by_columns", {})
            drifted = []
            for col_name, info in by_col.items():
                if info.get("drift_detected"):
                    drifted.append(col_name)
                if col_name == "Age":
                    summary["age_drift_detected"] = bool(info.get("drift_detected", False))
                    score = info.get("drift_score")
                    summary["age_drift_score"] = (
                        round(float(score), 6) if score is not None else None
                    )
            summary["drifted_columns"] = sorted(drifted)
        elif metric_name == "ColumnDriftMetric" and result.get("column_name") == "Attrition":
            summary["target_drift_detected"] = bool(result.get("drift_detected", False))
            score = result.get("drift_score")
            summary["target_drift_score"] = round(float(score), 6) if score is not None else None

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return summary


def compute_fairness_by_gender(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_col: str = "Gender",
    json_path: Path | None = FAIRNESS_REPORT_JSON,
) -> dict[str, Any]:
    """Compute group fairness metrics (DPD, Disparate Impact, EOD, Equalized Odds) by Gender."""
    groups_series = df[group_col].astype(str).to_numpy()
    unique_groups = sorted(pd.unique(groups_series))

    per_group: dict[str, dict[str, float | int]] = {}
    for grp in unique_groups:
        mask = groups_series == grp
        yt = y_true[mask]
        yp = y_pred[mask]
        n = int(mask.sum())
        pos_mask = yt == 1
        neg_mask = yt == 0
        sel_rate = float(yp.mean()) if n > 0 else 0.0
        tpr = float(yp[pos_mask].mean()) if pos_mask.any() else 0.0
        fpr = float(yp[neg_mask].mean()) if neg_mask.any() else 0.0
        per_group[grp] = {
            "count": n,
            "positive_rate": round(float(yt.mean()) if n > 0 else 0.0, 4),
            "selection_rate": round(sel_rate, 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        }

    sel_rates = [float(v["selection_rate"]) for v in per_group.values()]
    tprs = [float(v["tpr"]) for v in per_group.values()]
    fprs = [float(v["fpr"]) for v in per_group.values()]

    dpd = round(max(sel_rates) - min(sel_rates), 4) if sel_rates else 0.0
    di_ratio = (
        round(min(sel_rates) / max(sel_rates), 4) if sel_rates and max(sel_rates) > 0 else 1.0
    )
    eod = round(max(tprs) - min(tprs), 4) if tprs else 0.0
    fpr_diff = round(max(fprs) - min(fprs), 4) if fprs else 0.0
    eq_odds = round(max(eod, fpr_diff), 4)

    result = {
        "group_column": group_col,
        "groups": per_group,
        "demographic_parity_difference": dpd,
        "disparate_impact_ratio": di_ratio,
        "equal_opportunity_difference": eod,
        "equalized_odds_difference": eq_odds,
        "passes_80_percent_rule": di_ratio >= 0.80,
    }

    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    return result


def collect_monitoring_snapshot(
    simulate: bool = True,
    save_reports: bool = True,
) -> dict[str, Any]:
    """Run full monitoring check (baseline + current/drifted metrics, Evidently drift, fairness)."""
    ref_df, test_df = load_reference_and_current()
    model = ensure_production_model(ref_df)

    baseline_eval = evaluate_predictions(model, test_df)
    current_df = simulate_drift(test_df) if simulate else test_df
    current_eval = evaluate_predictions(model, current_df)

    drift_summary = run_evidently_drift(
        reference_df=ref_df,
        current_df=current_df,
        model=model,
        html_path=DRIFT_REPORT_HTML if save_reports else None,
        json_path=DRIFT_REPORT_JSON if save_reports else None,
    )
    fairness_summary = compute_fairness_by_gender(
        df=test_df,
        y_true=baseline_eval["y_true"],
        y_pred=baseline_eval["y_pred"],
        group_col="Gender",
        json_path=FAIRNESS_REPORT_JSON if save_reports else None,
    )

    return {
        "simulate_drift": simulate,
        "baseline_metrics": baseline_eval["metrics"],
        "current_metrics": current_eval["metrics"],
        "drift": drift_summary,
        "fairness": fairness_summary,
    }


def main() -> None:
    setup_logging()
    snapshot = collect_monitoring_snapshot(simulate=True, save_reports=True)
    logger.info(
        "Baseline F1=%.4f | Drifted F1=%.4f",
        snapshot["baseline_metrics"]["f1"],
        snapshot["current_metrics"]["f1"],
    )
    logger.info("Drift summary: %s", snapshot["drift"])
    logger.info("Fairness (Gender): %s", snapshot["fairness"])


if __name__ == "__main__":
    main()
