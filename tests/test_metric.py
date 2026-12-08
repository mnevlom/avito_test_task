import math

import pandas as pd
import pytest

from avito_rank.metric import mean_ndcg_at_10


def test_exact_dcg_and_idcg_for_single_group():
    frame = pd.DataFrame(
        {
            "search_id": [1, 1, 1],
            "item_id": ["a", "b", "c"],
            "target": [3, 0, 1],
            "score": [2.0, 3.0, 1.0],
        }
    )
    expected = (3 / math.log2(3) + 1 / math.log2(4)) / (3 / math.log2(2) + 1 / math.log2(3))
    assert mean_ndcg_at_10(frame) == pytest.approx(expected)


def test_empty_positive_groups_are_excluded_from_mean():
    frame = pd.DataFrame(
        {
            "search_id": [1, 1, 2, 2],
            "item_id": ["a", "b", "c", "d"],
            "target": [1, 0, 0, 0],
            "score": [1.0, 0.0, 1.0, 0.0],
        }
    )
    assert mean_ndcg_at_10(frame) == pytest.approx(1.0)


def test_score_ties_use_lexicographic_string_item_id():
    frame = pd.DataFrame(
        {
            "search_id": [1, 1],
            "item_id": ["10", "2"],
            "target": [0, 1],
            "score": [1.0, 1.0],
        }
    )
    expected = 1 / math.log2(3)
    assert mean_ndcg_at_10(frame) == pytest.approx(expected)
