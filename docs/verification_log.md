# Verification log

Written by `scripts/reproduce_all.py` on 2026-12-06 13:17 from a run on Linux x86_64, Python 3.12.3. Every block below is the real output of the command above it. Repeated warnings from third-party libraries are filtered out.

## Generate data

```
$ PYTHONPATH=. python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
[exit status 0, 1 s]
```

## Part A

```
$ PYTHONPATH=. python scripts/partA_clean_and_audit.py
cleaned row count: 11960
outlier flags: train 124, test 30; fences -589.00 .. 2059.00
NumPy vs pandas max abs diff: pct>60 0.00e+00, 5x3 mean matrix 1.42e-14
wrote reports/partA_data_audit.md
Part A done. cleaned rows: 11960 | train 9568 | test 2392
tests: t1 Mann-Whitney U test p=4e-15 | t2 Kruskal-Wallis H test p=0.559 | chi2 p=2.92e-39 | CI 53.625..54.208
[exit status 0, 2 s]
```

## Part B Stage 1 (ETA)

```
$ PYTHONPATH=. python scripts/partB_eta_model.py
linear design matrix rank 31 vs X.shape[1] + 1 = 31
R01_baseline_mean            cv 14.555 ± 0.291 | val 14.309
...
S13_xgb_random               cv 5.543 ± 0.176 | val 5.525
S14_xgb_random               cv 5.710 ± 0.180 | val 5.701
S15_xgb_random               cv 5.536 ± 0.188 | val 5.514
S16_xgb_random               cv 6.240 ± 0.209 | val 6.136
S17_xgb_random               cv 5.943 ± 0.169 | val 5.933
S18_xgb_random               cv 5.929 ± 0.140 | val 5.840
S19_xgb_random               cv 5.607 ± 0.172 | val 5.576
S20_xgb_random               cv 5.595 ± 0.168 | val 5.568
chosen: R05_lasso Lasso {'alpha': np.float64(0.01291549665014884)}
saved models/eta_pipeline.joblib: 0.0036 MB, sha256 ab1735263f100c34e9c8bc54d2e61883f84c0d2bc7169bb9a12e19c7ee64efec
wrote reports/partB_eta_model.md
baseline 14.750 | FINAL R05_lasso test RMSE 5.579 MAE 4.148 R2 0.8569
[exit status 0, 151 s]
```

## Part B Stage 2 (cancel risk)

```
$ PYTHONPATH=. python scripts/partB_cancel_risk.py
leaky logistic regression test ROC-AUC 0.9978
Logistic regression, default settings: hand P/R/F1 0.6500/0.0828/0.1469 == library 0.6500/0.0828/0.1469
Logistic regression, class_weight='balanced' (weights inversely proportional to class frequency): hand P/R/F1 0.1662/0.7389/0.2713 == library 0.1662/0.7389/0.2713
(a) logistic regression, default                        PR-AUC 0.2637 ± 0.0336
(b) logistic regression, class weights                  PR-AUC 0.2526 ± 0.0312
(c) logistic regression + SMOTE (training folds only)   PR-AUC 0.2531 ± 0.0314
(d) random forest, class weights                        PR-AUC 0.2547 ± 0.0329
(e) XGBoost, scale_pos_weight                           PR-AUC 0.2599 ± 0.0272
root Gini by hand 0.1222916096 == library 0.1222916096
threshold 0.1: test cost/1000 5455.7 vs 0.5 7268.0
SHAP additivity OK for highest risk: 3.223433 vs 3.223434
SHAP additivity OK for median risk: -1.025133 vs -1.025133
SHAP additivity OK for lowest risk: -4.933874 vs -4.933872
wrote reports/partB_cancel_risk.md
best approach: (a) logistic regression, default; threshold 0.1; saved models/cancel_pipeline.joblib (0.004 MB)
[exit status 0, 13 s]
```

## Part B Stage 3 (neural challenger)

```
$ PYTHONPATH=. python scripts/partB_neural_challenger.py
parameters: by formula 4289, by torch 4289
epoch  1 loss 1.3143 val_ap 0.1427 lr 1.00e-03
...
epoch 13 loss 0.9044 val_ap 0.2612 lr 5.00e-04
epoch 14 loss 0.8997 val_ap 0.2645 lr 5.00e-04
epoch 15 loss 0.8947 val_ap 0.2663 lr 5.00e-04
checkpoint reload max |logit diff| on validation = 0.00e+00
wrote reports/partB_neural_challenger.md
                                            model  threshold (chosen without test)    PR-AUC    recall  precision  cost INR per 1,000 orders
0  Stage 2 best: (a) logistic regression, default                             0.10  0.329298  0.579618   0.210162                5455.685619
1                Stage 3 MLP (64-32, BN, He init)                             0.63  0.299496  0.579618   0.197397                5631.270903
[exit status 0, 5 s]
```

## Part C

```
$ PYTHONPATH=. python scripts/partC_customer_intelligence.py
recommender RMSE: global mean 1.1751 | item-based 1.0055
user 1 (7 ratings): top-5 [71, 58, 56, 46, 6]
user 2 (6 ratings): top-5 [42, 68, 10, 8, 59]
user 3 (3 ratings): top-5 [1, 11, 12, 13, 14]
wrote reports/partC_customer_intelligence.md
[exit status 0, 3 s]
```

## Part D index

```
$ PYTHONPATH=. python scripts/partD_build_index.py
[backends] embedding model unavailable (ProxyError): using TF-IDF stand-in
embeddings: TF-IDF stand-in (sentence-embedding model unavailable)
collection 'help_center' rebuilt in chroma_store/: 18 documents, dimension 201, space = cosine
[backends] cross-encoder unavailable (ProxyError): re-ranked row = hybrid row
metadata-filtered query (category = RF): [('ZPOL-RF-03', 0.2261), ('ZPOL-RF-02', 0.1738), ('ZPOL-RF-01', 0.0565)]
[exit status 0, 9 s]
```

## Part D assistant

```
$ PYTHONPATH=. python scripts/partD_support_assistant.py
[backends] LLM unavailable (OSError): using the deterministic stub
[backends] embedding model unavailable (ProxyError): using TF-IDF stand-in
[backends] cross-encoder unavailable (ProxyError): re-ranked row = hybrid row
few-shot examples are text-disjoint from the 100 evaluation tickets
triage accuracy: zero-shot 0.80 (invalid 0.03) | few-shot 0.68 (invalid 0.01)
  retriever  Hit Rate @3       MRR
0     dense         0.75  0.666146
1      bm25         0.75  0.622396
2    hybrid         0.75  0.666146
3    rerank         0.75  0.666146
threshold chosen 0.3
wrote reports/partD_support_assistant.md
Part D done; best retriever dense | threshold 0.3
  per_cmp = res_zero["per"].set_index("label")[["recall"]].join(res_few["per"].set_index("label")[["recall"]], lsuffix="_zero", rsuffix="_few")
[exit status 0, 11 s]
```

## Part E API checks

```
$ PYTHONPATH=. python tests/api_checks.py
OK both saved pipelines start with FunctionTransformer(build_features)
OK GET /, /health, /info return 200; /health -> {'status': 'ok'}
[backends] LLM unavailable (OSError): using the deterministic stub
[backends] embedding model unavailable (ProxyError): using TF-IDF stand-in
[backends] cross-encoder unavailable (ProxyError): re-ranked row = hybrid row
OK POST /predict/eta, /predict/cancel-risk, /support/ask return 200
OK invalid bodies (items = 0, weather = 'snow') return 422
   order 100376: API eta 50.026025 == offline 50.026025 | API p 0.01909805 == offline 0.01909805
   order 105045: API eta 58.911688 == offline 58.911688 | API p 0.20277694 == offline 0.20277694
   order 105272: API eta 57.541991 == offline 57.541991 | API p 0.01165808 == offline 0.01165808
   order 104708: API eta 37.382329 == offline 37.382329 | API p 0.00770504 == offline 0.00770504
   order 101619: API eta 58.083344 == offline 58.083344 | API p 0.54673024 == offline 0.54673024
OK API equals offline pipelines on 5 complete test rows (max |diff| eta 0.0e+00, p 0.0e+00)
OK injection attempt to /support/ask refused -> I can't help with that request. I can only answer questions about orders and our policies.
ALL API CHECKS PASSED
[exit status 0, 11 s]
```

## Part E release gates (passing run)

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
release gates on train=data/train.csv test=data/test.csv
[PASS] data-quality gate
    PASS: eta: no missing values after the pipeline's imputation
    PASS: eta: feature count 30 == expected 30
    PASS: cancel: no missing values after the pipeline's imputation
    PASS: cancel: feature count 30 == expected 30
    PASS: no constant feature (constant: none)
    PASS: cancelled is binary 0/1 (values [0, 1])
    PASS: minority-class share 0.0654 >= 0.05
[PASS] model gate
    PASS: ETA test RMSE 5.579 at least 30% below baseline 14.750 (limit 10.325)
    PASS: cancel PR-AUC 0.3293 >= 2 x positive rate 0.0656 = 0.1313
    PASS: predicted probabilities contain no NaN
[PASS] output gate
    PASS: cancel-risk labels only 0 or 1 (found [0, 1])
    PASS: ETA predictions all positive (min 21.97)
RESULT: ALL GATES PASSED
[exit status 0, 2 s]
```

## Part E drift

```
$ PYTHONPATH=. python mlops/drift.py
weather missing: train 193 of 9568, test 46 of 2392
shifted copy: 414 rows relabelled to reach 598 heavy_rain rows
(a) train vs test
         feature                role  bins used  KS statistic  KS p-value      PSI     flag
          items       model feature          6      0.008048    0.999620 0.000744 no drift
order_value_inr       model feature         10      0.013273    0.886114 0.001676 no drift
    distance_km       model feature         10      0.014177    0.847073 0.003085 no drift
  prep_time_min not a model feature         10      0.014361    0.832381 0.002971 no drift
     rider_load       model feature          5      0.004769    1.000000 0.000899 no drift
     promo_used       model feature          1      0.008048    0.999620 0.000000 no drift
        weather       model feature          4           NaN         NaN 0.000682 no drift
(b) train vs shifted test
         feature                role  bins used  KS statistic    KS p-value      PSI              flag
          items       model feature          6      0.008048  9.996197e-01 0.000744          no drift
order_value_inr       model feature         10      0.013273  8.861136e-01 0.001676          no drift
    distance_km       model feature         10      0.617845 3.409053e-321 4.894525 significant drift
  prep_time_min not a model feature         10      0.014361  8.323813e-01 0.002971          no drift
     rider_load       model feature          5      0.004769  1.000000e+00 0.000899          no drift
     promo_used       model feature          1      0.008048  9.996197e-01 0.000000          no drift
        weather       model feature          4           NaN           NaN 0.232559 significant drift
[exit status 0, 2 s]
```

## Part E report, load test and log lines

```
$ PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
load test: 200 predictions, 3 errors, P50 14.96 ms, P95 17.64 ms, P99 18.92 ms, flagged share (last 100 cancel-risk) 0.14
20 sample log lines:
{"ts": "2026-12-06T07:50:53.740+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 46.579, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 94.908}
{"ts": "2026-12-06T07:50:53.756+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.303774, "flag": 1}, "confidence": 0.6962, "latency_ms": 12.321}
{"ts": "2026-12-06T07:50:53.770+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 58.906, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 10.964}
{"ts": "2026-12-06T07:50:53.785+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.022752, "flag": 0}, "confidence": 0.9772, "latency_ms": 11.922}
{"ts": "2026-12-06T07:50:53.800+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 57.429, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 11.663}
{"ts": "2026-12-06T07:50:53.814+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013588, "flag": 0}, "confidence": 0.9864, "latency_ms": 11.378}
{"ts": "2026-12-06T07:50:53.830+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 52.791, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 11.36}
{"ts": "2026-12-06T07:50:53.846+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.059946, "flag": 0}, "confidence": 0.9401, "latency_ms": 12.24}
{"ts": "2026-12-06T07:50:53.860+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 84.656, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 11.501}
{"ts": "2026-12-06T07:50:53.881+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.03802, "flag": 0}, "confidence": 0.962, "latency_ms": 17.502}
{"ts": "2026-12-06T07:50:53.896+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 50.328, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 11.005}
{"ts": "2026-12-06T07:50:53.910+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.067612, "flag": 0}, "confidence": 0.9324, "latency_ms": 11.543}
{"ts": "2026-12-06T07:50:53.931+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 46.04, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 17.561}
{"ts": "2026-12-06T07:50:53.947+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.019465, "flag": 0}, "confidence": 0.9805, "latency_ms": 12.996}
{"ts": "2026-12-06T07:50:53.962+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 40.094, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 11.79}
{"ts": "2026-12-06T07:50:53.982+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.012456, "flag": 0}, "confidence": 0.9875, "latency_ms": 16.918}
{"ts": "2026-12-06T07:50:54.004+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 35.106, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 17.638}
{"ts": "2026-12-06T07:50:54.026+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.026498, "flag": 0}, "confidence": 0.9735, "latency_ms": 17.669}
{"ts": "2026-12-06T07:50:54.047+00:00", "model_version": "sha256:ab1735263f10", "endpoint": "/predict/eta", "prediction": 37.226, "confidence": {"plus_minus_min": 5.41}, "latency_ms": 17.225}
{"ts": "2026-12-06T07:50:54.065+00:00", "model_version": "sha256:3af6df25e2b8", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.014474, "flag": 0}, "confidence": 0.9855, "latency_ms": 14.727}
wrote reports/partE_serving_and_responsible_ai.md
wrote docs/model_card_eta.md, docs/model_card_cancel_risk.md
fairness: DP diff 0.0740, EO diff 0.1745, selection ratio 0.668 | bands 0.1 / 0.32
[exit status 0, 7 s]
```

## Part E release gates (deliberately failing run)

A copy of `data/train.csv` with `distance_km` set to 3.0 in every row (a constant feature):

```
$ PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant_distance.csv
release gates on train=/tmp/tmp03rkc305/train_constant_distance.csv test=data/test.csv
[FAIL] data-quality gate
    PASS: eta: no missing values after the pipeline's imputation
    PASS: eta: feature count 30 == expected 30
    PASS: cancel: no missing values after the pipeline's imputation
    PASS: cancel: feature count 30 == expected 30
    FAIL: no constant feature (constant: ['distance_km', 'distance_band'])
    PASS: cancelled is binary 0/1 (values [0, 1])
    PASS: minority-class share 0.0654 >= 0.05
[PASS] model gate
    PASS: ETA test RMSE 5.579 at least 30% below baseline 14.750 (limit 10.325)
    PASS: cancel PR-AUC 0.3293 >= 2 x positive rate 0.0656 = 0.1313
    PASS: predicted probabilities contain no NaN
[PASS] output gate
    PASS: cancel-risk labels only 0 or 1 (found [0, 1])
    PASS: ETA predictions all positive (min 21.97)
RESULT: RELEASE BLOCKED
[exit status 1]
```

## Docker

*To be filled in after running these on your machine (paste the real output under each command):*

```
$ docker build -t order-intel .

$ docker run --rm -d -p 8000:8000 --name order-intel order-intel

$ curl localhost:8000/health

```

If Docker cannot be installed on your machine, replace this file with one sentence saying so: the Dockerfile is
committed and graded by reading, and the same API runs locally with
`PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000`.
