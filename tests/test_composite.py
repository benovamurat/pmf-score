"""Composite PMF score — boundedness and monotonicity."""

from __future__ import annotations

import pytest

from pmf_score.composite import DEFAULT_WEIGHTS, pmf_score


def test_score_is_bounded():
    lo = pmf_score(
        retention_flatten=0.0, nps=-100.0, sean_ellis=0.0, usage_depth=0.0
    )
    hi = pmf_score(
        retention_flatten=1.0, nps=100.0, sean_ellis=100.0, usage_depth=100.0
    )
    assert lo.score == pytest.approx(0.0, abs=1e-6)
    assert hi.score == pytest.approx(100.0, abs=1e-6)


def test_score_increases_with_each_component():
    base = dict(retention_flatten=0.3, nps=10.0, sean_ellis=25.0, usage_depth=40.0)
    base_score = pmf_score(**base).score
    for key, bump in (
        ("retention_flatten", 0.6),
        ("nps", 60.0),
        ("sean_ellis", 55.0),
        ("usage_depth", 80.0),
    ):
        kwargs = dict(base)
        kwargs[key] = bump
        better = pmf_score(**kwargs).score
        assert better > base_score, f"score did not improve when {key} was raised"


def test_weights_are_normalized():
    result = pmf_score(
        retention_flatten=0.5,
        nps=20.0,
        sean_ellis=30.0,
        usage_depth=50.0,
        weights={"retention": 2, "usage": 2, "nps": 1, "sean_ellis": 1},
    )
    total = sum(result.weights.values())
    assert total == pytest.approx(1.0, abs=1e-6)


def test_default_weights_sum_to_one():
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0, abs=1e-6)


def test_invalid_weights_raise():
    with pytest.raises(KeyError):
        pmf_score(0.5, 0.0, 30.0, 40.0, weights={"retention": 1})
    with pytest.raises(ValueError):
        pmf_score(
            0.5, 0.0, 30.0, 40.0,
            weights={"retention": -1, "usage": 1, "nps": 1, "sean_ellis": 1},
        )


def test_components_are_exposed_on_result():
    res = pmf_score(retention_flatten=0.8, nps=40, sean_ellis=50, usage_depth=70)
    for name in ("retention_component", "nps_component", "sean_ellis_component", "usage_component"):
        assert 0.0 <= getattr(res, name) <= 100.0
