# Decision records and risk register

## DR-1 — `prep_time_min` is excluded and `rider_load` is kept as a model input
- **Context:** The ETA is shown when the customer places the order. `prep_time_min` is the actual kitchen time for
  that order and is only known once the food is ready. `rider_load` is the number of orders already assigned to
  the rider, which the dispatch system knows at that moment.
- **Decision:** Exclude `prep_time_min` from both models and use the restaurant's historical `avg_prep_min`
  instead. Keep `rider_load`. The API request schema follows the same list.
- **Consequence:** A small loss of ETA accuracy (the actual prep time carries real signal), in exchange for a model
  that only uses what exists at prediction time. Offline and live accuracy will therefore match. Drift monitoring
  still tracks `prep_time_min` as a data input.

## DR-2 — The cancel-risk threshold is set by business cost, not at 0.5
- **Context:** A missed cancellation costs INR 120 (a wasted rider dispatch) and a needless confirmation costs
  INR 15. At 0.5 the model flags almost nothing.
- **Decision:** Sweep thresholds 0.05 to 0.95 on training out-of-fold probabilities, pick the lowest expected cost
  per 1,000 orders, freeze it in `models/cancel_threshold.json`, and report the test cost only after that.
- **Consequence:** Many more orders are flagged (low precision, high recall), and the confirmation workload grows
  in exchange for a lower total cost. The threshold must be re-derived if either cost changes.

## DR-3 — The simpler Stage 2 model is served, not the neural network
- **Context:** The PyTorch MLP was trained as a challenger on the same features and evaluated on the same test set.
- **Decision:** Serve the Stage 2 model, because the MLP did not beat it on PR-AUC or cost by more than the
  fold-to-fold noise.
- **Consequence:** The service needs no PyTorch at inference time, predictions are explainable (coefficients and
  SHAP), and retraining takes seconds. The MLP stays as a challenger to re-test when new features arrive.

## DR-4 — Support answers are refused below a retrieval-similarity threshold
- **Context:** A small language model will happily answer questions the policy corpus cannot support.
- **Decision:** If the top dense cosine similarity is below the threshold chosen by the Part D sweep, return exactly
  "I don't have information about that. Please contact support." without generating anything.
- **Consequence:** Some real policy questions worded very differently from the policy text get refused and go to a
  human. In exchange, out-of-scope questions do not get invented answers.

## Risk register

| # | risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|---|
| R1 | Training-serving skew if features are computed differently online | low | high | `build_features` is the first step of both saved pipelines; `tests/api_checks.py` asserts API = offline within 1e-9 | ML engineer |
| R2 | Data drift (new cities, weather patterns, longer trips) degrades ETA | medium | medium | weekly PSI/KS in `mlops/drift.py`; retraining rule in the Part E report | ML engineer |
| R3 | Cancel flag acts as a proxy for income (cash on delivery) and leads to worse service | medium | high | flag only triggers a supportive confirmation; fairness by city re-checked at each retrain | product + ops |
| R4 | Prompt injection or harmful content reaches the support assistant | medium | medium | two-level input guard, content policy, output guard, refusal threshold | ML engineer |
| R5 | Personal data leaks through logs or answers | low | high | logs store no request body or identifiers; output guard masks e-mails, phones and cards | ML engineer |
| R6 | A tampered model file is loaded (pickle can execute code) | low | high | load only from `models/` in this repo; SHA-256 recorded in the reports and model cards | ML engineer |
