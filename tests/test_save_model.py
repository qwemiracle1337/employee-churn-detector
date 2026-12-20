import joblib

from src.config import ARTIFACTS_DIR
from src.save_model import quality_gate


def test_model_pkl_exists():
    pkl_files = list(ARTIFACTS_DIR.glob("*.pkl"))
    assert pkl_files
    for path in pkl_files:
        model = joblib.load(path)
        assert hasattr(model, "predict")


def test_quality_gate_rejects_low_recall():
    ok, reason = quality_gate({"recall": 0.1, "precision": 0.5, "roc_auc": 0.8})
    assert not ok
    assert "recall" in reason


def test_quality_gate_rejects_degenerate_all_positive_model():
    ok, reason = quality_gate({"recall": 1.0, "precision": 0.16, "roc_auc": 0.5})
    assert not ok
    assert "precision" in reason


def test_quality_gate_rejects_low_roc_auc():
    ok, reason = quality_gate({"recall": 0.75, "precision": 0.45, "roc_auc": 0.60})
    assert not ok
    assert "roc_auc" in reason
