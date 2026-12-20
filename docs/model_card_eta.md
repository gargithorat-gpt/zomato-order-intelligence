# Model card — Delivery-time (ETA) model

**File:** `models/eta_pipeline.joblib` (SHA-256 `ab1735263f100c34e9c8bc54d2e61883f84c0d2bc7169bb9a12e19c7ee64efec`)
**Model:** Lasso {"alpha": 0.01291549665014884}, inside a scikit-learn pipeline: `build_features` → imputation/scaling/one-hot → model.

## Intended use
Show customers an estimated delivery time, in minutes, when they place an order, and give operations a planning
figure. Not intended for rider performance evaluation or pay, or for any decision about an individual customer.

## Training data
Synthetic orders from `data/generate_data.py` (seed 2026), cleaned in Part A. Training set: 9,568 orders
(1 Jan to 30 Apr 2026, five cities); test set: 2,392 orders. Inputs: `restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used` plus
restaurant attributes. Excluded columns and reasons:

| column | decision | reason |
|---|---|---|
| order_id | excluded | Row identifier; carries no information about the order and would only let a model memorise rows. |
| customer_id | excluded | Identifier with 1,800 levels; would memorise customers rather than generalise, and is personal data. |
| delivery_time_min | excluded | Target of the ETA model. For the cancel model it is only known after delivery, so it leaks the outcome. |
| cancelled | excluded | Target of the cancel model; for the ETA model it is an outcome only known after the order ends. |
| refund_issued | excluded | Recorded after the order outcome (every cancelled order is refunded): a direct leak. |
| prep_time_min | excluded (not known at estimate time) | The actual kitchen preparation time for this order, only known once the food is ready. At order time we use the restaurant's historical avg_prep_min (from restaurants.csv) instead. |
| rider_load | kept (known at estimate time) | Number of orders already assigned to the rider: the dispatch system knows this queue when the estimate is shown. |

## Metrics (test set, evaluated once)
| metric | value |
|---|---|
| baseline RMSE (training mean) | 14.750 |
| RMSE | 5.579 |
| MAE | 4.148 |
| R² | 0.8569 |

By segment:

| segment | orders | RMSE (min) |
|---|---|---|
| city = Bengaluru | 518 | 5.280 |
| city = Delhi | 450 | 5.478 |
| city = Hyderabad | 426 | 5.432 |
| city = Mumbai | 525 | 5.421 |
| city = Pune | 473 | 6.257 |
| distance = short | 540 | 4.187 |
| distance = medium | 1,075 | 4.782 |
| distance = long | 686 | 5.683 |
| distance = distance missing | 91 | 14.165 |

## Limitations
Trained on synthetic data with no live traffic, kitchen-status or rider-location signal. Errors grow with distance
and are largest when `distance_km` is missing (imputed with the training median). Show the estimate as a range,
not one exact minute.

## Ethical considerations
Under-estimates erode customer trust, and estimates used as targets could pressure riders to speed. Use the
model only for customer communication and planning, keep a human check on systematic errors per city, and never
use it to rank or penalise riders.
