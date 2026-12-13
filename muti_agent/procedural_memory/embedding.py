"""Dependency-free embeddings for offline experiment skeletons.

This is signed feature hashing over ASCII words and CJK unigrams/bigrams. It is
deterministic and good enough to demonstrate the recall/rerank pipeline; it is
not a semantic embedding model and must be swapped for one in production.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

DEFAULT_DIM = 256
_WORD = re.compile(r"[a-z0-9_]+")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    tokens = _WORD.findall(lowered)
    cjk = _CJK.findall(lowered)
    tokens.extend(cjk)
    tokens.extend(first + second for first, second in zip(cjk, cjk[1:]))
    return tokens


def embed(text: str, dim: int = DEFAULT_DIM) -> tuple[float, ...]:
    vector = [0.0] * dim
    for token, count in Counter(tokenize(text)).items():
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * count
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return tuple(vector)
    return tuple(value / norm for value in vector)


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must share the same dimension")
    return sum(a * b for a, b in zip(left, right))


def task_signature(text: str) -> str:
    # Sorted multiset: the signature is a dedupe key, order-insensitive on
    # purpose; semantic matching stays in the embedding vector.
    normalized = " ".join(sorted(tokenize(text)))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
