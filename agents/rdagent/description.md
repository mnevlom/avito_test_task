# Avito ranking task

Rank the items in each search result. `train/train.csv` contains days 0–2 and
the `target` column; the unlabeled rows in `test/test.csv` are all from day 3.
Keep every `search_id,item_id` pair and produce a numeric, finite `score` in
`sample_submission.csv`; larger scores should rank items earlier.

## Validation protocol

Use chronological validation: train and tune on days 0–1, then evaluate on
day 2. Do not use a random row split. Use the task's exact `mean NDCG@10`
metric: average over search queries with at least one positive target, use
linear target gain, rank by descending score, and break score ties by the
ascending string representation of `item_id`. The supplied `valid.py` checks
only output keys and finite scores; it does not measure ranking quality.
Use the supplied `metric.py` function `mean_ndcg_at_10` for local validation.

The target values are 0, 1, and 3; 3 means contact, so contacts have weight 3
under linear target gain. Preserve these values.

Keep target-derived features fold-local: fit them strictly within each
training fold. Generate out-of-fold encodings for training rows so a row's
target cannot encode that same row. Do not fit a target encoder on all labeled
rows before producing out-of-fold or validation features. Fit calibration,
including isotonic calibration, using only training-fold predictions and
labels, then apply it to the held-out fold; never fit it on validation targets.
For inner out-of-fold folds used to build target-derived features, use
group-aware folds: keep all rows for a `search_id` together, never splitting
one query across fold training and held-out rows. After choosing the approach,
refit using days 0–2 only and produce predictions for day 3.

This task has millions of rows. Use vectorized or grouped operations and
bounded model complexity so the complete training and prediction pipeline fits
the available runtime. A debug-only `submission.csv` with placeholder scores
for most rows is not a finished candidate. Produce scores for every day-3 row.
The container exposes an NVIDIA GPU and XGBoost with CUDA support. When trying
XGBoost, use `tree_method="hist", device="cuda"`; compare its exact validation
NDCG and runtime with CPU alternatives such as LightGBM.

## Private evaluation

Only a successful score returned by `eval/avito-ranking/grade.py` through the
private grader counts as a private-grader result. Local metrics and
self-reported scores are not evidence that the private grader ran. Day 3 is a
development set: repeated private-grader feedback is adaptive tuning, not a
final holdout estimate. Do not seek or use hidden labels.
Submit the first complete, validated candidate to the private grader before
spending the remaining runtime on improvements.

The evaluation helper in `eval/avito-ranking/grade.py` sends the CSV bytes to
the private grader configured by `AVITO_GRADER_URL` and returns only the
aggregate NDCG@10 score.
