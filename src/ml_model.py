from __future__ import annotations

import logging
import os
import time

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MLFLOW_EXPERIMENT
from src.preprocessing import feature_engineering

logger = logging.getLogger(__name__)


def train_model(df_train: pd.DataFrame) -> ImbPipeline:
    X = feature_engineering(df_train.drop(columns=["Attrition"]))
    y = df_train["Attrition"]

    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    preprocessor = ColumnTransformer(
        [
            ("num", num_pipe, numerical_cols),
            ("cat", cat_pipe, categorical_cols),
        ]
    )
    pipeline = ImbPipeline(
        [
            ("prep", preprocessor),
            ("smote", SMOTE(random_state=42)),
            (
                "clf",
                LogisticRegression(C=0.1, max_iter=1000, random_state=42),
            ),
        ]
    )

    started = time.perf_counter()
    pipeline.fit(X, y)
    train_time = time.perf_counter() - started
    logger.info("train_time_sec=%.2f", train_time)

    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name=os.getenv("MODEL_NAME", "LogisticRegression")):
        mlflow.log_params(pipeline.named_steps["clf"].get_params())
        mlflow.log_metric("train_time_sec", train_time)
        mlflow.sklearn.log_model(pipeline, "model")

    return pipeline
