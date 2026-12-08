import json

import pandas as pd
import pytest

from avito_rank.baselines import pctr_baseline
from avito_rank.experiment import evaluate_run


def test_pctr_baseline_returns_only_keys_and_scores_without_mutating_input():
    frame = pd.DataFrame(
        {
            "search_id": ["q1", "q1", "q2"],
            "item_id": ["10", "2", "a"],
            "pctr": [0.2, 0.8, 0.4],
            "extra": [1, 2, 3],
        }
    )
    original = frame.copy(deep=True)

    predictions = pctr_baseline(frame)

    assert predictions.to_dict("list") == {
        "search_id": ["q1", "q1", "q2"],
        "item_id": ["10", "2", "a"],
        "score": [0.2, 0.8, 0.4],
    }
    pd.testing.assert_frame_equal(frame, original)


def test_evaluate_run_computes_ndcg_and_writes_reproducibility_artifacts(tmp_path):
    predictions = pd.DataFrame(
        {"search_id": ["q1", "q1", "q2"], "item_id": ["a", "b", "c"], "score": [0.9, 0.1, 0.2]}
    )
    answers = pd.DataFrame(
        {"search_id": ["q1", "q1", "q2"], "item_id": ["a", "b", "c"], "target": [1, 0, 0]}
    )

    score = evaluate_run(predictions, answers, tmp_path)

    assert score == pytest.approx(1.0)
    metadata = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert metadata["metric"] == "ndcg@10"
    assert metadata["score"] == pytest.approx(score)
    assert metadata["config"] == "config.yaml"
    assert metadata["code_revision"]
    assert metadata["artifacts"]["predictions"] == "predictions.parquet"
    assert metadata["artifacts"]["answers"] == "answers.parquet"
    assert metadata["seed"] == 17
    assert metadata["elapsed_seconds"] >= 0
    assert metadata["token_cost"] is None
    assert (tmp_path / "config.yaml").is_file()
    assert pd.read_parquet(tmp_path / "predictions.parquet").equals(predictions)
    assert pd.read_parquet(tmp_path / "answers.parquet").equals(answers)


@pytest.mark.parametrize(
    "predictions",
    [
        pd.DataFrame({"search_id": ["q1"], "item_id": ["a"], "score": [1.0]}),
        pd.DataFrame(
            {"search_id": ["q1", "q1"], "item_id": ["a", "a"], "score": [1.0, 0.0]}
        ),
    ],
    ids=["missing-pair", "duplicate-pair"],
)
def test_evaluate_run_rejects_pair_mismatch_before_creating_artifacts(predictions, tmp_path):
    answers = pd.DataFrame(
        {"search_id": ["q1", "q1"], "item_id": ["a", "b"], "target": [1, 0]}
    )

    with pytest.raises(ValueError, match="duplicate|exactly match"):
        evaluate_run(predictions, answers, tmp_path)

    assert not list(tmp_path.iterdir())
