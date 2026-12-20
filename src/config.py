from __future__ import annotations

import logging
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT_DIR / "data" / "raw"
DATA_PROCESSED = ROOT_DIR / "data" / "processed"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
PRODUCTION_MODEL_PATH = ARTIFACTS_DIR / "production_model.pkl"
PRODUCTION_METRICS_PATH = ARTIFACTS_DIR / "production_metrics.txt"

THRESHOLD = 0.5
MIN_RECALL = 0.65
MIN_PRECISION = 0.35
MIN_ROC_AUC = 0.72
MLFLOW_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "hr-attrition-exp"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
