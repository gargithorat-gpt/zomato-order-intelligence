# Remaining steps and commit plan

Deadline: `main` at 11:59 PM IST, 20 Dec 2026. Rule: at least 12 commits on at least 8 different days (1 to 20 Dec),
each message at least five words. Commit each Part on the day you have read it and can explain every line.

## Before you start committing
1. `brew install libomp`, create the Python 3.12 venv and run `pip install -r requirements.txt` (see the README).
2. Run `PYTHONPATH=. python scripts/reproduce_all.py` on your Mac. With internet access it downloads Qwen 2.5 0.5B,
   MiniLM and the cross-encoder, so the Part D numbers will change from the stub run. Check the backends table at
   the top of `reports/partD_support_assistant.md`.
3. Open `experiments/human_accuracy_grades.json`, give each of the 8 answers your own accuracy score (1 to 5), then
   re-run `PYTHONPATH=. python scripts/partD_support_assistant.py`.
4. Docker: run the three commands in the README, paste the commands and outputs into `docs/docker_evidence.md`, and
   re-run `scripts/reproduce_all.py` so the verification log includes them. If Docker can't be installed, write
   that in `docs/docker_evidence.md` instead.
5. Update README step 8's one-line result with what your run printed.

## Suggested commit schedule (one Part per sitting)
| day | commit(s) |
|---|---|
| 6 Dec | repository layout, generator and generated data; Part A cleaning, split and audit |
| 7 Dec | features.py with build_features and the leakage register |
| 8 Dec | Stage 1 ETA models, experiment log and report |
| 9 Dec | Stage 2 cancellation-risk classifier and threshold |
| 10 Dec | Stage 3 PyTorch neural challenger |
| 11 Dec | Part C segmentation, anomalies and recommender |
| 12 Dec | Part D prompts, retrieval index and retrievers |
| 13 Dec | Part D guardrails, evaluation and human grades |
| 14 Dec | Part E FastAPI service and API checks |
| 15 Dec | release gates, monitoring and drift detection |
| 16 Dec | responsible-AI report, model cards and decisions |
| 17-19 Dec | Dockerfile, requirements, README, verification log |
| 20 Dec | fresh-clone reproduction run and final README polish |
