import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, DATA_RAW, PRODUCTION_MODEL_PATH
from src.preprocessing import feature_engineering


def test_artifacts_exist():
    for name in ("recall_score.txt", "classification_report.txt"):
        path = ARTIFACTS_DIR / name
        assert path.exists()
        assert path.stat().st_size > 0


def test_single_row_inference_with_missing_and_unknown_category():
    assert PRODUCTION_MODEL_PATH.exists()
    model = joblib.load(PRODUCTION_MODEL_PATH)

    row = pd.read_csv(DATA_RAW / "raw_eda_hr_test.csv").head(1).drop(columns=["Attrition"]).copy()
    row.loc[row.index[0], "Age"] = np.nan
    row.loc[row.index[0], "Department"] = "Unknown_Department_XYZ"

    X_row = feature_engineering(row)
    probs = model.predict_proba(X_row)
    assert probs.shape == (1, 2)
    assert np.isfinite(probs).all()
    assert 0.0 <= float(probs[0, 1]) <= 1.0
