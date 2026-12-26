"""Unit tests for DeliveryIQ."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import pipeline
import predict
import train

GOOD = {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1}


@pytest.fixture(scope="module")
def scoreboard():
    return train.train_and_save()


def test_train_and_fresh_predict(scoreboard):
    assert predict.ARTIFACT_PATH.exists()
    assert len(scoreboard) == 4
    assert 0.0 <= predict.score_order(GOOD)["prob_late"] <= 1.0


def test_no_leaky_columns_in_features():
    assert not set(pipeline.MODEL_FEATURES) & set(pipeline.REJECTED_COLUMNS)


def test_split_has_no_overlap():
    orders = pipeline.add_domain_features(pd.read_csv(train.DATA_PATH))
    X_train, X_val, X_test, *_ = train.split_data(orders)
    assert (len(X_train), len(X_val), len(X_test)) == (180, 60, 60)
    assert len(set(X_train.index) | set(X_val.index) | set(X_test.index)) == 300


@pytest.mark.parametrize("field,value", [
    ("distance_km", -5.0),
    ("item_count", 0),
    ("estimated_prep_mins", 500),
    ("is_rainy", 2),
    ("distance_km", float("nan")),
])
def test_invalid_order_rejected(field, value):
    with pytest.raises(ValidationError):
        predict.score_order({**GOOD, field: value})


def test_batch_marks_bad_rows(scoreboard):
    result = predict.score_dataframe(pd.DataFrame([GOOD, {**GOOD, "distance_km": -1}]))
    assert result["status"].iloc[0] == "OK"
    assert result["status"].iloc[1].startswith("REJECTED")
    assert pd.isna(result["prob_late"].iloc[1])


def test_batch_missing_column(scoreboard):
    with pytest.raises(ValueError, match="distance_km"):
        predict.score_dataframe(pd.DataFrame([GOOD]).drop(columns="distance_km"))
