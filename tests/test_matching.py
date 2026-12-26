"""Tests for matching module"""

import numpy as np

from src.matching import FAISSIndex, ProductMatcher


def build_index():
    index = FAISSIndex()
    index.build_index(np.eye(512, dtype=np.float32)[:3], [
        {"product_id": "0", "product_name": "Tee", "category": "top"},
        {"product_id": "1", "product_name": "Tote", "category": "bag"},
        {"product_id": "2", "product_name": "Uncategorized", "category": ""},
    ])
    return index


def query(*weights):
    embedding = np.zeros(512, dtype=np.float32)
    embedding[:len(weights)] = weights
    return embedding / np.linalg.norm(embedding)


def test_match_types_follow_the_thresholds():
    matches = ProductMatcher(build_index(), exact_threshold=0.9, similar_threshold=0.3).match(query(1, 0.4))
    assert [(m["matched_product_id"], m["match_type"]) for m in matches] == [
        ("0", "exact"), ("1", "similar"), ("2", "no_match")]


def test_only_the_same_kind_of_item_is_matched():
    matcher = ProductMatcher(build_index())
    ids = lambda kind: {m["matched_product_id"] for m in matcher.match(query(1, 0.4), kind)}
    assert ids("bag") == {"1", "2"}
    assert ids("jacket") == {"0", "2"}  # jackets and tops are interchangeable
    assert ids("hat") == {"2"}
