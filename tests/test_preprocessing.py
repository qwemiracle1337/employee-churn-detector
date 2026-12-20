import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW
from src.preprocessing import DROP_COLUMNS, feature_engineering


def test_processed_files_have_no_nan():
    assert DATA_PROCESSED.exists()
    csv_files = list(DATA_PROCESSED.glob("*.csv"))
    assert csv_files
    for path in csv_files:
        df = pd.read_csv(path)
        assert df.isnull().sum().sum() == 0, path.name


def test_feature_engineering_drops_irrelevant_and_creates_features():
    df = pd.read_csv(DATA_RAW / "raw_eda_hr_test.csv").head(5).drop(columns=["Attrition"])
    out = feature_engineering(df)

    for col in DROP_COLUMNS:
        assert col not in out.columns

    for expected in (
        "IsSingle",
        "Travel_Rarely",
        "Travel_Frequently",
        "Male",
        "tenure_ratio",
        "satisfaction",
    ):
        assert expected in out.columns

    assert np.isfinite(out["tenure_ratio"]).all()
    assert out["satisfaction"].between(1.0, 4.0).all()


def test_feature_engineering_handles_zero_working_years():
    df = pd.read_csv(DATA_RAW / "raw_eda_hr_test.csv").head(1).drop(columns=["Attrition"])
    df.loc[df.index[0], "TotalWorkingYears"] = 0
    df.loc[df.index[0], "YearsAtCompany"] = 0
    out = feature_engineering(df)
    assert np.isfinite(out["tenure_ratio"].iloc[0])
