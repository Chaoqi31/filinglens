"""Unit tests for the evaluation metrics — the layer everything else is judged against,
so it must be correct independent of any model or network."""

import math

from filinglens.eval.metrics import (
    aggregate_retrieval,
    ndcg_at_k,
    parse_number,
    recall_at_k,
    reciprocal_rank,
    score_choice,
    score_number,
    score_percent,
)

REV = 391_035_000_000  # Apple FY2024 total revenue


def test_parse_number_formats():
    assert parse_number("$391.0 billion") == 391_000_000_000
    assert parse_number("391,035 million") == 391_035_000_000
    assert parse_number("391035000000") == 391_035_000_000
    assert parse_number("$416.16B") == 416_160_000_000
    assert parse_number("-2.8%") == -2.8
    assert parse_number("33.3%") == 33.3
    assert parse_number("no number here") is None


def test_score_number_tolerance():
    # rounded answer still counts (within 1%)
    assert score_number("$391.0 billion", REV)["correct"]
    assert score_number("391,035,000,000", REV)["exact"]
    # off by >10% is wrong
    assert not score_number("$350 billion", REV)["correct"]


def test_score_percent():
    assert score_percent("-2.8%", -2.8)["correct"]
    assert score_percent("about -3%", -2.8)["correct"]  # within 0.5pp
    assert not score_percent("5%", -2.8)["correct"]


def test_score_choice():
    assert score_choice("JPMorgan Chase had higher cash.", "JPM", "JPMorgan Chase")["correct"]
    assert score_choice("The answer is JPM.", "JPM", "JPMorgan Chase")["correct"]
    assert not score_choice("Apple was higher.", "JPM", "JPMorgan Chase")["correct"]


def test_retrieval_metrics():
    ranked, gold = ["X", "A", "Y"], {"A"}
    assert recall_at_k(ranked, gold, 3) == 1.0
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert reciprocal_rank(ranked, gold) == 0.5
    assert math.isclose(ndcg_at_k(ranked, gold, 3), 1 / math.log2(3), rel_tol=1e-9)


def test_aggregate_retrieval():
    results = [(["A", "B"], {"A"}), (["B", "A"], {"A"})]
    agg = aggregate_retrieval(results, ks=(1, 2))
    assert agg["recall@2"] == 1.0
    assert agg["hit@1"] == 0.5
    assert math.isclose(agg["mrr"], 0.75)  # (1.0 + 0.5) / 2
