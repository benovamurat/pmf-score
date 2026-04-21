"""Diagnostic output: weakest dimension and stage labeling."""

from __future__ import annotations

import pytest

from pmf_score.composite import pmf_score
from pmf_score.diagnostic import diagnose


def test_flags_retention_as_weakest():
    composite = pmf_score(
        retention_flatten=0.05, nps=50.0, sean_ellis=55.0, usage_depth=80.0
    )
    diag = diagnose(composite)
    assert diag.weakest_dimension == "retention"
    assert diag.weakest_score < 20.0
    assert "retention" in diag.recommendation.lower()


def test_flags_nps_as_weakest():
    composite = pmf_score(
        retention_flatten=0.7, nps=-60.0, sean_ellis=55.0, usage_depth=70.0
    )
    diag = diagnose(composite)
    assert diag.weakest_dimension == "nps"


def test_flags_sean_ellis_as_weakest():
    composite = pmf_score(
        retention_flatten=0.7, nps=30.0, sean_ellis=2.0, usage_depth=70.0
    )
    diag = diagnose(composite)
    assert diag.weakest_dimension == "sean_ellis"


def test_flags_usage_as_weakest():
    composite = pmf_score(
        retention_flatten=0.7, nps=40.0, sean_ellis=45.0, usage_depth=5.0
    )
    diag = diagnose(composite)
    assert diag.weakest_dimension == "usage"


def test_accepts_mapping_input():
    diag = diagnose(
        {
            "retention": 80,
            "usage": 70,
            "nps": 20,
            "sean_ellis": 60,
            "composite": 65,
        }
    )
    assert diag.weakest_dimension == "nps"
    assert diag.composite == pytest.approx(65.0)


def test_mapping_requires_all_keys():
    with pytest.raises(KeyError):
        diagnose({"retention": 50, "usage": 50, "nps": 50})


def test_stage_labels_populated():
    low = diagnose(pmf_score(0.05, -80.0, 5.0, 10.0))
    high = diagnose(pmf_score(0.95, 80.0, 70.0, 90.0))
    assert "Pre-PMF" in low.stage
    assert "Dominant PMF" in high.stage or "Strong PMF" in high.stage
