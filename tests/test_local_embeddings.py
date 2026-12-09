import math

import pytest

from avito_rank.local_embeddings import EMBEDDING_DIMENSION, embed_texts


def test_embed_texts_returns_fixed_size_finite_unit_vectors():
    vectors = embed_texts(["CatBoost depth 6", "CatBoost глубина 6"])

    assert len(vectors) == 2
    assert all(len(vector) == EMBEDDING_DIMENSION for vector in vectors)
    for vector in vectors:
        assert all(math.isfinite(value) for value in vector)
        assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_embed_texts_is_stable_and_empty_input_has_no_vectors():
    text = "Стабильная модель improves ranking"

    assert embed_texts([text]) == embed_texts([text])
    assert embed_texts([]) == []


def test_word_and_character_ngrams_make_related_hypotheses_similar():
    first, related, unrelated = embed_texts(
        [
            "CatBoost глубина 6 улучшает качество ранжирования",
            "CatBoost глубина 8 улучшает качество ранжирования",
            "Погода в Москве ожидается солнечной на следующей неделе",
        ]
    )

    related_similarity = sum(a * b for a, b in zip(first, related))
    unrelated_similarity = sum(a * b for a, b in zip(first, unrelated))
    assert related_similarity > unrelated_similarity
    assert related_similarity > 0.2


def test_embed_texts_rejects_non_string_items():
    with pytest.raises(TypeError):
        embed_texts(["valid", None])
