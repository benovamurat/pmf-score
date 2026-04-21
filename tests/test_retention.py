"""Retention fitting and flattening score behavior."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pmf_score.retention import (
    fit_retention_curve,
    flattening_score,
    RetentionFit,
)


def _flat_curve(R_inf: float = 35.0, n: int = 13) -> pd.Series:
    t = np.arange(n, dtype=float)
    return pd.Series(
        (100.0 - R_inf) * np.exp(-0.6 * t) + R_inf, index=t
    )


def _decaying_curve(n: int = 13) -> pd.Series:
    t = np.arange(n, dtype=float)
    # Slower, near-zero asymptote; stays in declining regime over window.
    return pd.Series(95.0 * np.exp(-0.25 * t), index=t)


def test_fit_returns_expected_fields():
    curve = _flat_curve()
    fit = fit_retention_curve(retention=curve, method="power_law")
    assert isinstance(fit, RetentionFit)
    assert fit.method == "power_law"
    assert fit.fitted.shape == curve.shape
    assert 30.0 <= fit.R_inf <= 40.0
    assert fit.decay_rate > 0.0


def test_flattening_higher_on_asymptoting_curve():
    flat = flattening_score(_flat_curve())
    decaying = flattening_score(_decaying_curve())
    assert 0.0 <= decaying <= flat <= 1.0
    assert flat > decaying
    assert flat > 0.55       # clearly above mid-range
    assert decaying < 0.35   # clearly in the weak-PMF band


def test_flattening_accepts_fit_series_and_list():
    curve = _flat_curve()
    fit = fit_retention_curve(retention=curve, method="power_law")
    fs_a = flattening_score(fit)
    fs_b = flattening_score(curve)
    fs_c = flattening_score(curve.values.tolist())
    for s in (fs_a, fs_b, fs_c):
        assert 0.0 <= s <= 1.0
    assert abs(fs_a - fs_b) < 0.05


def test_kaplan_meier_method_runs_and_returns_fit():
    fit = fit_retention_curve(
        retention=_flat_curve(), method="kaplan_meier"
    )
    assert fit.method == "kaplan_meier"
    assert fit.fitted.shape == fit.times.shape
    assert 0.0 <= fit.R_inf <= 100.0


def test_proportion_input_autoscales():
    t = np.arange(10.0)
    proportion = (0.65 * np.exp(-0.5 * t)) + 0.30
    fit = fit_retention_curve(weeks=t, retention=proportion, method="power_law")
    assert fit.R_inf > 20.0   # auto-scaled from 0.30 proportion to percent


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        fit_retention_curve(retention=_flat_curve(), method="not_a_method")
