"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Feature lists and the leak-free preprocessing + classifier Pipeline.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Columns a customer's order already has at checkout.
RAW_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "is_rainy",
    "is_peak_hour",
]
NUMERIC_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "estimated_total_mins",
]
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_late"

# Never used as inputs, with the reason.
REJECTED_COLUMNS = {
    "order_id": "identifier with no real signal",
    "actual_prep_mins": "future leakage: known only after the kitchen finishes",
    "delivery_mins": "future leakage: is_late is derived from it (> 30 minutes)",
}


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features."""
    out = df.copy()
    # Rough promise time: kitchen estimate plus about 2 minutes of riding per km.
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap imputation, scaling, one-hot encoding and a classifier in one Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
