from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.config import DATA_PROCESSED, DATA_RAW
from src.load_data import encode_attrition

logger = logging.getLogger(__name__)

DROP_COLUMNS = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours",
    "DailyRate",
    "MonthlyRate",
    "StockOptionLevel",
    "PercentSalaryHike",
]


def drop_columns(X: pd.DataFrame) -> pd.DataFrame:
    present = [c for c in DROP_COLUMNS if c in X.columns]
    return X.drop(columns=present) if present else X.copy()


def to_bin(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless row-wise feature engineering (no batch statistics to avoid train/test leakage)."""
    X = X.copy()
    if "OverTime" in X.columns:
        X["OverTime"] = (X["OverTime"] == "Yes").astype(int)
    if "MaritalStatus" in X.columns:
        X["IsSingle"] = (X["MaritalStatus"] == "Single").astype(int)
    if "BusinessTravel" in X.columns:
        X["Travel_Rarely"] = (X["BusinessTravel"] == "Travel_Rarely").astype(int)
        X["Travel_Frequently"] = (X["BusinessTravel"] == "Travel_Frequently").astype(int)
    if "Gender" in X.columns:
        X["Male"] = (X["Gender"] == "Male").astype(int)
    X["tenure_ratio"] = X["YearsAtCompany"] / (X["TotalWorkingYears"] + 1e-5)
    X["satisfaction"] = (
        X["JobSatisfaction"] + X["EnvironmentSatisfaction"] + X["RelationshipSatisfaction"]
    ) / 3
    return X.drop(columns=["MaritalStatus", "BusinessTravel", "Gender"], errors="ignore")


def feature_engineering(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature transforms; imputation runs inside sklearn Pipeline."""
    return to_bin(drop_columns(X))


def preprocessing() -> Pipeline:
    return Pipeline(
        [
            ("drop_columns", FunctionTransformer(drop_columns)),
            ("to_bin", FunctionTransformer(to_bin)),
        ]
    )


def _fit_imputer(df: pd.DataFrame) -> ColumnTransformer:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    imputer = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", SimpleImputer(strategy="most_frequent"), cat_cols),
        ],
        verbose_feature_names_out=False,
    )
    imputer.set_output(transform="pandas")
    return imputer


def process_all_files(
    raw_folder: str = "raw", processed_folder: str = "processed"
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    load_path = DATA_RAW.parent / raw_folder
    save_path = DATA_PROCESSED.parent / processed_folder
    save_path.mkdir(parents=True, exist_ok=True)

    files = sorted(path for path in load_path.iterdir() if path.suffix == ".csv")
    logger.info("csv files: %s", [path.name for path in files])

    pipeline = preprocessing()
    train_files = [p for p in files if "train" in p.name.lower()]
    other_files = [p for p in files if "train" not in p.name.lower()]

    train_df = val_df = test_df = None
    imputer: ColumnTransformer | None = None

    for path in train_files + other_files:
        data = pd.read_csv(path)
        if "Attrition" in data.columns:
            data["Attrition"] = encode_attrition(data["Attrition"])

        name = path.name.lower()
        if "train" in name:
            engineered = pipeline.fit_transform(data)
            imputer = _fit_imputer(engineered)
            train_df = imputer.fit_transform(engineered)
            train_df.to_csv(save_path / "hr_train_processed.csv", index=False)
        elif "validation" in name or "_val" in name:
            engineered = pipeline.transform(data)
            val_df = imputer.transform(engineered) if imputer is not None else engineered
            val_df.to_csv(save_path / "hr_val_processed.csv", index=False)
        elif "test" in name:
            engineered = pipeline.transform(data)
            test_df = imputer.transform(engineered) if imputer is not None else engineered
            test_df.to_csv(save_path / "hr_test_processed.csv", index=False)

    return train_df, val_df, test_df
