"""Shared code for the DataHarbor credit-default project.
Used by the notebook, save_model.py and app.py. The saved pipeline refers to
CreditCleaner by module path, so this file must sit next to app.py."""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "default"
MIN_PRECISION = 0.40

FEATURES = ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
            "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
            "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
            "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"]
CATEGORICAL = ["SEX", "EDUCATION", "MARRIAGE"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]  # 20 columns


def standardise_columns(df):
    """Match the notebook's column names: PAY_0 -> PAY_1, long target name -> 'default', drop ID."""
    df = df.rename(columns={"PAY_0": "PAY_1", "default.payment.default.next.month": TARGET})
    return df.drop(columns=["ID"], errors="ignore")


def load_credit(path):
    raw = standardise_columns(pd.read_csv(path))
    n_dups = int(raw.duplicated().sum())
    return raw.drop_duplicates().reset_index(drop=True), n_dups


def recall_at_precision(y_true, proba, min_precision=MIN_PRECISION):
    """Task 1 metric: highest recall on the default class while precision >= 40%."""
    precision, recall, _ = precision_recall_curve(y_true, proba)
    ok = precision >= min_precision
    return float(recall[ok].max()) if ok.any() else 0.0


def threshold_for_precision(y_true, proba, min_precision=MIN_PRECISION):
    """Lowest threshold whose precision >= 40% (this gives the highest recall under that floor)."""
    precision, _, thresholds = precision_recall_curve(y_true, proba)
    ok = precision[:-1] >= min_precision  # precision[i] corresponds to thresholds[i]
    return float(thresholds[ok].min()) if ok.any() else 1.0


def _recall_at_precision_scorer(y_true, proba):
    return recall_at_precision(y_true, proba[:, 1])


primary_scorer = make_scorer(_recall_at_precision_scorer, response_method="predict_proba")


class CreditCleaner(BaseEstimator, TransformerMixin):
    """Undocumented codes: EDUCATION 0, 5, 6 -> 4 (other); MARRIAGE 0 -> 3 (other)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
        X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
        return X


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def make_pipeline(model):
    """Cleaning -> scaling/encoding -> model. The model step is named 'model'."""
    return Pipeline([("clean", CreditCleaner()),
                     ("prep", make_preprocessor()),
                     ("model", model)])