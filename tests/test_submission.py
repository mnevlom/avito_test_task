import pandas as pd
import pytest

from avito_rank.submission import validate_submission


def test_predictions_are_aligned_to_template_row_order():
    template = pd.DataFrame({"search_id": [2, 1], "item_id": ["b", "a"]})
    predictions = pd.DataFrame(
        {"search_id": [1, 2], "item_id": ["a", "b"], "score": [0.1, 0.2]}
    )
    result = validate_submission(template, predictions)
    assert result[["search_id", "item_id"]].values.tolist() == [[2, "b"], [1, "a"]]
    assert result["score"].tolist() == [0.2, 0.1]


@pytest.mark.parametrize(
    "predictions",
    [
        pd.DataFrame({"search_id": [1, 1], "item_id": ["a", "a"], "score": [1.0, 2.0]}),
        pd.DataFrame({"search_id": [1], "item_id": ["a"], "score": [1.0]}),
    ],
    ids=["duplicate-pair", "missing-pair"],
)
def test_duplicate_or_missing_pairs_are_rejected(predictions):
    template = pd.DataFrame({"search_id": [1, 1], "item_id": ["a", "b"]})
    with pytest.raises(ValueError):
        validate_submission(template, predictions)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_scores_are_rejected(score):
    template = pd.DataFrame({"search_id": [1], "item_id": ["a"]})
    predictions = pd.DataFrame({"search_id": [1], "item_id": ["a"], "score": [score]})
    with pytest.raises(ValueError):
        validate_submission(template, predictions)
