"""
DeliveryIQ - File 3 of 4: predict.py
====================================
Run from the project folder (after train.py):
  python predict.py

Loads the saved pipeline with joblib, validates every order with Pydantic before
calling `.predict_proba()`, and scores `data/new_orders.csv`.
"""

import logging
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

from pipeline import MODEL_FEATURES, RAW_FEATURES, add_domain_features

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"
NEW_ORDERS_PATH = ROOT / "data" / "new_orders.csv"
DEFAULT_THRESHOLD = 0.35

logger = logging.getLogger("deliveryiq")


class OrderInput(BaseModel):
    """Schema enforced before any order reaches the ML pipeline."""
    distance_km: float = Field(..., gt=0, le=50)
    item_count: int = Field(..., ge=1, le=50)
    estimated_prep_mins: float = Field(..., ge=1, le=120)
    is_rainy: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)


def score_order(raw_order: dict, threshold: float = DEFAULT_THRESHOLD, model=None) -> dict:
    """Validate one checkout order and return late probability + warning flag."""
    valid = OrderInput(**raw_order)
    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    row_df = add_domain_features(pd.DataFrame([valid.model_dump()]))
    prob_late = float(pipe.predict_proba(row_df[MODEL_FEATURES])[0, 1])
    return {
        "prob_late": round(prob_late, 3),
        "warn_late": prob_late >= threshold,
    }


def score_dataframe(df: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD, model=None) -> pd.DataFrame:
    """Batch-score orders. Invalid rows are marked and logged, not scored.

    Raises ValueError if a required column is missing altogether.
    """
    missing = [c for c in RAW_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    pipe = model if model is not None else joblib.load(ARTIFACT_PATH)
    results = []
    for row_number, row in enumerate(df.to_dict(orient="records"), start=1):
        try:
            # Drop empty cells so they are reported as missing, not as out of range.
            present = {k: v for k, v in row.items() if not pd.isna(v)}
            scored = score_order(present, threshold=threshold, model=pipe)
            results.append({**row, **scored, "status": "OK"})
        except ValidationError as err:
            reason = "; ".join(f"{e['loc'][0]}: {e['msg']}" for e in err.errors())
            logger.warning("Rejected data row %d: %s", row_number, reason)
            results.append({**row, "prob_late": None, "warn_late": None, "status": f"REJECTED: {reason}"})

    columns = list(df.columns) + [c for c in ("prob_late", "warn_late", "status") if c not in df.columns]
    return pd.DataFrame(results, columns=columns)


def score_csv(csv_path: Path, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Read a CSV file and batch-score it."""
    return score_dataframe(pd.read_csv(csv_path), threshold=threshold)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError("Run `python train.py` first.")
    print("=== Batch Inference Results (data/new_orders.csv) ===")
    print(score_csv(NEW_ORDERS_PATH).to_string(index=False))
