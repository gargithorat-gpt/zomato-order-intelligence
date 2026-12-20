# Model card — Cancellation-risk model

**File:** `models/cancel_pipeline.joblib` (SHA-256 `3af6df25e2b8e2c61fc1498faad08ce360c4c25fb99ae2e177b1f49d00288469`), threshold
0.10 in `models/cancel_threshold.json` (chosen by business cost on training out-of-fold predictions).
**Model:** (a) logistic regression, default, inside a pipeline that starts with `build_features`.

## Intended use
Flag orders at placement time that are likely to be cancelled, so the operations team can send a proactive
confirmation before dispatching a rider. Not for refusing service, changing prices or judging individual customers.

## Training data
Same Part A split as the ETA model (9,568 training / 2,392 test orders, about 6.5 percent cancelled).
Leak-free features only: `refund_issued` and `delivery_time_min` are excluded (recorded after the outcome),
`prep_time_min` is excluded (not known at order time), and `rider_load` is kept.

## Metrics (test set)
| metric | value |
|---|---|
| positive rate (no-skill PR-AUC) | 0.0656 |
| PR-AUC | 0.3293 |
| ROC-AUC | 0.8043 |
| recall @ 0.10 | 0.5796 |
| precision @ 0.10 | 0.2102 |
| expected cost, INR per 1,000 orders @ 0.10 | 5455.7 |
| confusion matrix (TN, FP, FN, TP) | 1893, 342, 66, 91 |

By segment:

| segment | orders | PR-AUC | recall @thr | precision @thr |
|---|---|---|---|---|
| city = Bengaluru | 518 | 0.2180 | 0.5152 | 0.1753 |
| city = Delhi | 450 | 0.3461 | 0.5200 | 0.1940 |
| city = Hyderabad | 426 | 0.4533 | 0.6897 | 0.2667 |
| city = Mumbai | 525 | 0.2959 | 0.6552 | 0.1624 |
| city = Pune | 473 | 0.4289 | 0.5366 | 0.2857 |
| payment = card | 466 | 0.1913 | 0.4348 | 0.1887 |
| payment = cod | 482 | 0.4845 | 0.7937 | 0.2232 |
| payment = upi | 1,227 | 0.2650 | 0.4677 | 0.2071 |
| payment = wallet | 217 | 0.1595 | 0.2222 | 0.1250 |

## Limitations
Precision is low by design (a call costs 8 times less than a missed cancellation), so most flagged orders would
have completed anyway. Per-city results rest on few positives. The data are synthetic and the model has no
customer-history features.

## Ethical considerations
Payment mode (cash on delivery) is a strong signal and can act as a proxy for income or banking access. The flag
must only trigger a supportive confirmation, never refusal of cash payment or worse service. Fairness by city is
reported in Part E and should be re-checked after every retrain.
