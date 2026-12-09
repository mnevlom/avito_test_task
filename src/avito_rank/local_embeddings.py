"""Deterministic local text embeddings for hypothesis similarity."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

EMBEDDING_DIMENSION = 2048
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_CHAR_NGRAM_SIZES = (3, 4, 5)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Encode each text as a fixed-size, L2-normalized feature-hash vector.

    Word unigrams and bigrams preserve lexical meaning, while character
    n-grams make related spellings and inflections share features. Hashing
    uses SHA-256 rather than Python's process-randomized ``hash()`` so the
    vectors stay stable across processes and runs.
    """
    if not isinstance(texts, list):
        raise TypeError("texts must be a list of strings")

    vectors: list[list[float]] = []
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("every item in texts must be a string")
        vectors.append(_embed_one(text))
    return vectors


def _embed_one(text: str) -> list[float]:
    words = _WORD_RE.findall(text.casefold())
    features: Counter[str] = Counter()

    for word in words:
        features[f"word:{word}"] += 1.0
    for left, right in zip(words, words[1:]):
        features[f"bigram:{left} {right}"] += 0.7

    # Include word boundaries, but omit spaces so morphology within each
    # multilingual token contributes directly to similarity.
    for word in words:
        padded = f"^{word}$"
        for size in _CHAR_NGRAM_SIZES:
            for start in range(len(padded) - size + 1):
                features[f"char{size}:{padded[start:start + size]}"] += 0.2

    # Punctuation-only and whitespace-only inputs still need a defined,
    # normalized representation.
    if not features:
        features["empty-text"] = 1.0

    vector = [0.0] * EMBEDDING_DIMENSION
    for feature, weight in features.items():
        digest = hashlib.sha256(feature.encode("utf-8")).digest()
        index = int.from_bytes(digest[:8], "big") % EMBEDDING_DIMENSION
        sign = 1.0 if digest[8] & 1 else -1.0
        vector[index] += sign * weight

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        # Hash collisions could theoretically cancel all features.
        digest = hashlib.sha256(b"empty-text").digest()
        vector[int.from_bytes(digest[:8], "big") % EMBEDDING_DIMENSION] = 1.0
        norm = 1.0
    return [value / norm for value in vector]
