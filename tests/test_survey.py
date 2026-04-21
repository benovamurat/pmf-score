"""NPS decomposition and Sean Ellis scoring."""

from __future__ import annotations

import numpy as np
import pytest

from pmf_score.survey import nps_decomposition, sean_ellis_score


def test_nps_sums_to_100():
    scores = [10] * 50 + [8] * 20 + [4] * 30
    result = nps_decomposition(scores)
    total = result.promoters + result.passives + result.detractors
    assert abs(total - 100.0) < 1e-6
    assert result.nps == pytest.approx(50 - 30, rel=0, abs=1e-6)


def test_nps_handles_mixed_distribution():
    rng = np.random.default_rng(3)
    scores = rng.integers(0, 11, size=500).tolist()
    res = nps_decomposition(scores)
    total = res.promoters + res.passives + res.detractors
    assert abs(total - 100.0) < 1e-6
    assert -100.0 <= res.nps <= 100.0
    assert 0.0 <= res.extreme_detractors <= res.detractors + 1e-6


def test_nps_rejects_out_of_range():
    with pytest.raises(ValueError):
        nps_decomposition([-1, 5, 9])
    with pytest.raises(ValueError):
        nps_decomposition([5, 11, 9])
    with pytest.raises(ValueError):
        nps_decomposition([])


def test_sean_ellis_basic_shares_sum_to_100():
    responses = ["very"] * 40 + ["somewhat"] * 35 + ["not"] * 25
    res = sean_ellis_score(responses)
    total = res.very_disappointed + res.somewhat_disappointed + res.not_disappointed
    assert abs(total - 100.0) < 1e-6
    assert res.very_disappointed == pytest.approx(40.0)
    assert res.meets_40_percent_threshold is True


def test_sean_ellis_threshold_below_40():
    responses = ["very"] * 39 + ["not"] * 61
    res = sean_ellis_score(responses)
    assert res.meets_40_percent_threshold is False


def test_sean_ellis_accepts_codes_and_strings():
    labels = ["very disappointed", "Somewhat-Disappointed", "NOT", 3, 2, 1]
    res = sean_ellis_score(labels)
    assert res.n_responses == 6
    assert res.very_disappointed == pytest.approx(2 / 6 * 100, rel=1e-6)


def test_sean_ellis_rejects_unknown_label():
    with pytest.raises(ValueError):
        sean_ellis_score(["maybe"])
