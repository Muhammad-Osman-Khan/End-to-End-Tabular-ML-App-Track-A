# Model Card: DeliveryIQ Late-Risk Classifier v1

## Problem framing
- **Target `y`:** `is_late` (1 = delivery took more than 30 minutes).
- **Prediction moment:** immediately after checkout, so only information available then may be used.
- **Features `X`:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, and the derived `estimated_total_mins = estimated_prep_mins + 2 * distance_km`.

| Rejected column | Reason |
| --- | --- |
| `delivery_mins` | Future leakage: `is_late` is defined from it |
| `actual_prep_mins` | Future leakage: known only after the kitchen finishes |
| `order_id` | Identifier with no real signal |

The dataset has no PII. If names, phone numbers or CNIC were added, they must not become features.

## Intended use
Warn QuickBite operations and customers at checkout that an order has a high risk of being late. A person decides what to do with the warning (update the ETA, prioritise a rider, offer a voucher). It is not for rating or penalising riders, kitchens or customers.

## Dataset
`data/delivery_orders.csv`: 300 **fictional** orders, 37 late (12.3%), no missing values. Stratified 60/20/20 split with `random_state=42`: 180 train, 60 validation (7 late), 60 test (7 late). The split happens before any imputer, scaler or encoder is fitted.

## Model comparison (validation, cutoff 0.35)

| Model | Setting | TN | FP | FN | TP | Precision | Recall | F1 | Avg. precision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DummyClassifier (baseline) | most frequent | 53 | 0 | 7 | 0 | 0.00 | 0.00 | 0.00 | 0.12 |
| **LogisticRegression** | C=1.0 | 51 | 2 | 1 | 6 | 0.75 | 0.86 | 0.80 | 0.76 |
| DecisionTree | max_depth=2 | 50 | 3 | 2 | 5 | 0.62 | 0.71 | 0.67 | 0.51 |
| RandomForest | max_depth=3 | 50 | 3 | 2 | 5 | 0.62 | 0.71 | 0.67 | 0.69 |

Settings tried: LogisticRegression C = 0.1, 1, 10; DecisionTree depth = 2, 3, 4, 5; RandomForest depth = 3, 5, unlimited. `train.py` prints every result.

**Selection rule:** highest validation average precision, which does not depend on a cutoff. LogisticRegression won. C=10 tied with C=1, so the default C=1 was kept. It is also the easiest model to explain.

The baseline is 88% accurate on validation while catching no late orders, which is why accuracy is not used here.

## Chosen cutoff: 0.35

| Cutoff | TP | FP | FN | F1 |
| --- | --- | --- | --- | --- |
| 0.20 | 6 | 6 | 1 | 0.63 |
| 0.25 | 6 | 4 | 1 | 0.71 |
| 0.30 | 6 | 2 | 1 | 0.80 |
| **0.35** | **6** | **2** | **1** | **0.80** |
| 0.40 | 5 | 2 | 2 | 0.71 |
| 0.50 | 3 | 1 | 4 | 0.55 |

A false positive (FP) costs an unnecessary voucher or a worried customer. A false negative (FN) means cold food and a customer who was never warned. We assume an FN costs more, so the cutoff is below 0.50. Moving from 0.50 to 0.35 catches 3 more late orders for 1 more false alarm. 0.30 and 0.35 give identical validation results.

## Sealed test result
Measured for the saved model at the locked cutoff; not used for any choice.

TN = 51, FP = 2, FN = 2, TP = 5. Precision 0.71, recall 0.71, F1 0.71, average precision 0.72.

The scores are lower than on validation, as expected when validation was used to choose.

## Error analysis (validation)
- **Missed late order (FN), order 240:** 3.4 km, 5 items, 13 min estimated prep, dry, off-peak. Predicted risk 2%, but it took 31 minutes, 1 over the limit. After the fact we see the kitchen took 15 minutes, 2 more than estimated, which the model cannot know at checkout. Better prep estimates might help.
- **False alarm (FP), order 223:** 6.8 km, 5 items, 13 min prep, peak hour. Predicted risk 60%, but it arrived in 28 minutes, 2 under the limit. The kitchen finished 1 minute early (12 minutes). This was a close call more than a clearly wrong warning.

## Subgroup fairness and limitations (validation)

| Group | Orders | Late | TP | FP | FN |
| --- | --- | --- | --- | --- | --- |
| Rainy | 12 | 1 | 1 | 0 | 0 |
| Dry | 48 | 6 | 5 | 2 | 1 |
| Peak hour | 22 | 5 | 5 | 2 | 0 |
| Off-peak | 38 | 2 | 1 | 0 | 1 |
| Distance <= 4 km | 27 | 1 | 0 | 0 | 1 |
| Distance > 4 km | 33 | 6 | 6 | 2 | 0 |

- The model may miss unusual late orders that are short-distance or off-peak. There are too few late orders in these groups to measure this reliably.
- Both false alarms fall on longer, peak-hour orders. If vouchers or ETAs depend on the warning, customers farther away are treated differently.
- There is no area or neighbourhood column, so fairness between areas cannot be checked. This must be done before real use.
- With 7 late orders per evaluation set, one order changes recall by about 14 points.
- Inputs far beyond the training range (8 km, 6 items, 15 min prep) are extrapolation. The app shows a warning.
- The data is fictional, so these scores say nothing about a real delivery business.

## Drift and monitoring
- **Drift sources:** monsoon season, new delivery areas, road works, menu changes, more or fewer riders.
- **Monitor:** late rate, warning rate, weekly precision and recall once delivery times are known, the input distributions, and rejected rows (logged by `predict.py`).
- **Retrain** when recall drops or inputs shift. Choose the cutoff again on new validation data.
- Warnings can change outcomes (a prioritised order may arrive on time), so record what action was taken.

## When NOT to use ML
Do not use this model, or any ML, to calculate delivery charges such as `distance_km * PKR 50`. The rule is exact, explainable and needs no training data.
