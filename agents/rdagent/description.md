# Avito ranking task

Rank items within each search result using the rows in `train/train.csv`.
The training file covers days 0–2 and includes the `target` column. The
unlabeled `test/test.csv` contains day 3. Use `sample_submission.csv` as the
prediction template: keep every `search_id,item_id` pair and fill in a finite
numeric `score`, where a higher value means an earlier rank.

To evaluate, submit the CSV bytes to the private grader's `/score` endpoint.
The response contains only the aggregate NDCG@10 score. The endpoint URL is
provided through `AVITO_GRADER_URL`.
