# DeliveryIQ: Late-Delivery Warning App (Week 3, Track A)

Predicts at checkout whether a QuickBite order will take more than 30 minutes, using a scikit-learn pipeline and a Streamlit UI. The data is fictional.

Target: `is_late`. `delivery_mins` and `actual_prep_mins` are rejected as future leakage. See [MODEL_CARD.md](MODEL_CARD.md) for results and limitations.

## Setup
Python 3.10 or newer. Run all commands from this folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```bash
python train.py            # compare models and save artifacts/deliveryiq_v1.joblib
python predict.py          # reload the saved model and score data/new_orders.csv
python -m pytest -q        # tests
streamlit run app.py       # web app
```

Run `train.py` first: the saved model is not committed to Git.

## Files
| File | Purpose |
| --- | --- |
| `pipeline.py` | Feature lists, derived feature, `ColumnTransformer` + `Pipeline` |
| `train.py` | Stratified 60/20/20 split, model comparison, error and subgroup report |
| `predict.py` | Pydantic input validation and batch scoring |
| `app.py` | Single-order scoring, batch CSV upload and download, Model Card |
| `tests/` | Leakage, split, validation and batch tests |
| `MODEL_CARD.md` | Intended use, metrics, cutoff, errors, limitations |

## Input rules
| Column | Allowed |
| --- | --- |
| `distance_km` | more than 0, up to 50 |
| `item_count` | whole number, 1 to 50 |
| `estimated_prep_mins` | 1 to 120 |
| `is_rainy`, `is_peak_hour` | 0 or 1 |

In a batch upload, invalid rows are marked `REJECTED` with the reason and the other rows are still scored. A file with a missing column is refused.
