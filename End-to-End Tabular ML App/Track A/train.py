"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from the project folder:
  python train.py

1. Split 60/20/20 (stratified, random_state=42) before fitting anything.
2. Tune each model family on validation, then compare them with a Dummy baseline.
3. Save the winner, then report it once on the sealed test rows.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import MODEL_FEATURES, TARGET_COL, add_domain_features, build_pipeline
from predict import ARTIFACT_PATH, DEFAULT_THRESHOLD

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
SEED = 42


def split_data(orders: pd.DataFrame):
    """Return X_train, X_val, X_test, y_train, y_val, y_test (60/20/20, stratified)."""
    X = orders[MODEL_FEATURES]
    y = orders[TARGET_COL]
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=SEED, stratify=y_pool
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def candidate_grid() -> dict:
    """Model families and the settings compared for each one."""
    return {
        "DummyClassifier": {
            "most_frequent": DummyClassifier(strategy="most_frequent"),
        },
        "LogisticRegression": {
            f"C={c}": LogisticRegression(C=c, max_iter=1000) for c in (1.0, 0.1, 10.0)
        },
        "DecisionTree": {
            f"max_depth={d}": DecisionTreeClassifier(max_depth=d, random_state=SEED)
            for d in (2, 3, 4, 5)
        },
        "RandomForest": {
            f"max_depth={d}": RandomForestClassifier(
                n_estimators=100, max_depth=d, random_state=SEED
            )
            for d in (3, 5, None)
        },
    }


def evaluate(pipe, X, y, threshold: float = DEFAULT_THRESHOLD) -> dict:
    """Metrics at the deployment cutoff, plus threshold-free average precision."""
    prob = pipe.predict_proba(X)[:, 1]
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "AvgPrecision": average_precision_score(y, prob),
    }


def subgroup_report(pipe, X, y) -> pd.DataFrame:
    """Counts of hits and misses inside each operating condition."""
    groups = {
        "rainy": X["is_rainy"] == 1,
        "dry": X["is_rainy"] == 0,
        "peak hour": X["is_peak_hour"] == 1,
        "off-peak": X["is_peak_hour"] == 0,
        "distance <= 4 km": X["distance_km"] <= 4,
        "distance > 4 km": X["distance_km"] > 4,
    }
    rows = []
    for name, mask in groups.items():
        m = evaluate(pipe, X[mask], y[mask])
        rows.append({
            "Group": name,
            "Orders": int(mask.sum()),
            "Late": int(y[mask].sum()),
            "TP": m["TP"],
            "FP": m["FP"],
            "FN": m["FN"],
        })
    return pd.DataFrame(rows)


def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(orders)

    tuning_rows, rows, fitted = [], [], {}
    for family, settings in candidate_grid().items():
        best = None
        for label, clf in settings.items():
            pipe = build_pipeline(clf).fit(X_train, y_train)
            m = evaluate(pipe, X_val, y_val)
            tuning_rows.append({"Model": family, "Setting": label, **m})
            # Strictly greater: on a tie the first (default or simpler) setting stays.
            if best is None or m["AvgPrecision"] > best[0]["AvgPrecision"]:
                best = (m, label, pipe)
        m, label, pipe = best
        rows.append({"Model": family, "Setting": label, **{f"Val {k}": v for k, v in m.items()}})
        fitted[family] = pipe

    scoreboard = pd.DataFrame(rows)
    # Selection rule: highest validation average precision among the real models.
    real = scoreboard[scoreboard["Model"] != "DummyClassifier"]
    winner = real.loc[real["Val AvgPrecision"].idxmax(), "Model"]
    best_pipe = fitted[winner]

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    pd.set_option("display.width", 200)
    print("=== All settings tried (validation) ===")
    print(pd.DataFrame(tuning_rows).to_string(index=False, float_format="%.2f"))
    print(f"\n=== Validation scoreboard (cutoff {DEFAULT_THRESHOLD}) ===")
    print(scoreboard.to_string(index=False, float_format="%.2f"))

    print(f"\n=== {winner}: cutoff trade-off (validation) ===")
    for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        m = evaluate(best_pipe, X_val, y_val, t)
        print(f"cutoff {t:.2f}: TP={m['TP']} FP={m['FP']} FN={m['FN']} F1={m['F1']:.2f}")

    print("\n=== Validation mistakes ===")
    wrong = X_val.assign(actual=y_val, prob_late=best_pipe.predict_proba(X_val)[:, 1])
    wrong = wrong[(wrong["prob_late"] >= DEFAULT_THRESHOLD) != (wrong["actual"] == 1)]
    wrong.insert(0, "order_id", orders.loc[wrong.index, "order_id"])
    wrong["delivery_mins (after the fact)"] = orders.loc[wrong.index, "delivery_mins"]
    print(wrong.to_string(index=False, float_format="%.2f"))

    print("\n=== Subgroups (validation) ===")
    print(subgroup_report(best_pipe, X_val, y_val).to_string(index=False))

    # Reported only. No decision above or below depends on these rows.
    print("\n=== Sealed test (winner, locked cutoff) ===")
    for key, value in evaluate(best_pipe, X_test, y_test).items():
        print(f"{key}: {value:.2f}" if isinstance(value, float) else f"{key}: {value}")

    print(f"\nSaved winner ({winner}) -> {ARTIFACT_PATH}")
    return scoreboard


if __name__ == "__main__":
    train_and_save()
