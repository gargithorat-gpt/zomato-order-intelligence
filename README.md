# Order Intelligence Platform — delivery time, cancellation risk and support assistant

A reproducible, production-minded ML system for a food-delivery platform (a fictional exercise on synthetic data;
no real company data, policy or system is involved). One repository, end to end:

| Part | What it builds | Main files |
|---|---|---|
| A | Cleaned, audited, split order data and first statistical tests | `src/cleaning.py`, `scripts/partA_clean_and_audit.py`, `reports/partA_data_audit.md` |
| B | ETA regression, cancellation-risk classifier and a PyTorch challenger | `src/features.py`, `scripts/partB_*.py`, `models/`, `experiments/experiment_log.csv` |
| C | Customer segments, anomaly detection and an item-based recommender | `scripts/partC_customer_intelligence.py` |
| D | Ticket triage, retrieval-augmented policy answers, guardrails and evaluation | `app/assistant.py`, `app/retrieval.py`, `guardrails/`, `prompts/`, `scripts/partD_*.py` |
| E | FastAPI service, release gates, monitoring, drift, responsible-AI documentation and Docker | `app/main.py`, `tests/api_checks.py`, `mlops/`, `docs/`, `Dockerfile` |

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/          generate_data.py (unchanged) + every generated file; train/test (+ _imputed) splits; oos_questions.json
src/           config.py, cleaning.py, features.py (build_features + preprocessing), reporting.py
scripts/       partA_*.py, partB_eta_model.py, partB_cancel_risk.py, partB_neural_challenger.py,
               partC_*.py, partD_build_index.py, partD_support_assistant.py, partE_*.py, reproduce_all.py
reports/       partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
               partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/   experiment_log.csv, human_accuracy_grades.json
models/        eta_pipeline.joblib, eta_meta.json, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt,
               assistant_config.json
prompts/       triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt, security_classifier.txt
app/           main.py (FastAPI), assistant.py, retrieval.py, backends.py
guardrails/    input_guard.py, output_guard.py
mlops/         pipeline_gates.py, monitoring.py, drift.py
tests/         api_checks.py (plain Python with assert)
docs/          verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/          predictions.jsonl (written when the API runs; gitignored)
chroma_store/  persisted Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Data dictionary

`data/orders.csv` (raw, deliberately dirty; 12,400 rows including 400 exact duplicates):

| column | meaning |
|---|---|
| `order_id` | order identifier |
| `customer_id` | joins to `customers.csv` |
| `restaurant_id` | joins to `restaurants.csv` |
| `order_ts` | order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| `city` | city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| `items` | number of items (25 rows have the impossible value 0) |
| `order_value_inr` | basket value in Indian rupees; some rows stored as text such as `INR 1,240` |
| `distance_km` | restaurant-to-customer distance (some missing, 15 rows = -1) |
| `prep_time_min` | kitchen preparation time (some missing) |
| `rider_load` | orders already assigned to the rider (some missing) |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` |
| `payment_mode` | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | 0/1 |
| `delivery_time_min` | target of Part B Stage 1 (ETA) |
| `cancelled` | 0/1, target of Part B Stage 2 (cancellation risk) |
| `refund_issued` | 0/1, recorded after the order outcome (a leak) |

Other files:
- `restaurants.csv`: 240 restaurants: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- `customers.csv`: 1,800 customers: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments, used in Part C).
- `interactions.csv`: a separate rating panel (`user_id`, `restaurant_id`, `rating` 1 to 5); `user_id` is not `customers.csv`'s `customer_id`.
- `tickets.csv`: 600 support tickets: `ticket_id`, `text`, `category` (six labels).
- `help_center.json`: 18 policy documents (`doc_id`, `text`).
- `golden_set.json`: 16 questions with the `expected_doc_id` that answers each.
- `anomaly_truth.csv`: `order_id` of the 120 orders with an injected abnormal basket (used only to score Part C detectors).
- `oos_questions.json` (written by hand for Part D): 8 out-of-scope questions (4 near-domain, 4 far-domain).
- `train.csv` / `test.csv`: the cleaned 80/20 split (seed 42, stratified on `cancelled`) with `is_value_outlier`; missing values kept.
- `train_imputed.csv` / `test_imputed.csv`: the same split, imputed with training medians and mode.

## Setup

Python 3.12 (3.11 also works). On a Mac, XGBoost needs OpenMP: `brew install libomp`.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Linux: add --extra-index-url https://download.pytorch.org/whl/cpu
```

Reference stack (pinned in `requirements.txt`): numpy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, xgboost 3.4.1,
torch 2.15.0, shap 0.54.1, transformers 5.26.0, sentence-transformers 6.3.0, chromadb 1.5.9, fastapi 0.165.2.

## Reproduce everything (run from the repository root, in this order)

| # | command | one-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Part A done. cleaned rows: 11960 \| train 9568 \| test 2392` |
| 3 | `PYTHONPATH=. python scripts/partB_eta_model.py` (~2.5 min) | `baseline 14.750 \| FINAL R05_lasso test RMSE 5.579 MAE 4.148 R2 0.8569` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel_risk.py` | `best approach: (a) logistic regression, default; threshold 0.1; ...` |
| 5 | `PYTHONPATH=. python scripts/partB_neural_challenger.py` | comparison table: Stage 2 PR-AUC 0.329 / cost 5456 vs MLP 0.299 / 5631 |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `recommender RMSE: global mean 1.1751 \| item-based 1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `collection 'help_center' rebuilt in chroma_store/: 18 documents, ...` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `Part D done; best retriever <name> \| threshold <t>` |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `RESULT: ALL GATES PASSED` |
| 11 | `PYTHONPATH=. python mlops/drift.py` | `shifted copy: 414 rows relabelled to reach 598 heavy_rain rows` + two tables |
| 12 | `PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py` | `load test: 200 predictions, ... P50 .. P95 .. P99 ..` |

`PYTHONPATH=. python scripts/reproduce_all.py` runs steps 1 to 12 plus a deliberately failing gate run and writes
`docs/verification_log.md` from the real outputs. Every script fixes its seeds (42; the generator keeps 2026).

## Free-path choices

| dependency | choice in the reference run |
|---|---|
| Language model (triage, answers, security classifier, judge) | `Qwen/Qwen2.5-0.5B-Instruct` via `transformers` on CPU, greedy decoding. If it cannot be downloaded or run, `app/backends.py` falls back to deterministic stubs with the same signatures (keyword triage, top policy verbatim, overlap judge). The Part D report states which backend ran. |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalised); fallback: TF-IDF vectors with cosine similarity, labelled in the report |
| Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2`; fallback: re-ranked row = hybrid row |
| Vector store | ChromaDB, persisted in `chroma_store/` (gitignored), cosine space |
| Docker | see the Docker section and `docs/verification_log.md` |

Set `ZOMATO_FORCE_STUB=1` to force every fallback (no downloads).

## Run the API

```bash
PYTHONPATH=. python scripts/partD_build_index.py      # once, for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
# open http://localhost:8000/docs, or:
curl -X POST localhost:8000/predict/eta -H 'Content-Type: application/json' -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
```

Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.

## Docker

```bash
docker build -t order-intel .
docker run --rm -p 8000:8000 order-intel
curl localhost:8000/health        # {"status":"ok"}
```

Paste the commands and their output into `docs/docker_evidence.md` and re-run `scripts/reproduce_all.py`. If Docker
cannot be installed, the Dockerfile is still committed: state that in `docs/docker_evidence.md` and run the same
API locally with Uvicorn (above).

## Security note

`.joblib` and `.pt` files can run code when loaded. Only load model files from this repository and check the
SHA-256 hashes recorded in the reports and model cards.
