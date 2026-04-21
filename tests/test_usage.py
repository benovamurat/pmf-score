"""Usage depth scoring."""

from __future__ import annotations

import pandas as pd
import pytest

from pmf_score.usage import usage_depth_score


def _build_events(
    n_users: int,
    features_per_user: int,
    sessions_per_user: int,
    weeks: int = 4,
) -> pd.DataFrame:
    rows = []
    base = pd.Timestamp("2025-01-01")
    total_days = weeks * 7
    for uid in range(n_users):
        feats = [f"feature_{i}" for i in range(features_per_user)]
        for s in range(sessions_per_user):
            for f in feats:
                # Spread sessions uniformly across the full window so the
                # frequency metric actually varies with sessions_per_user.
                offset = int(
                    (s + 1) * total_days / max(sessions_per_user + 1, 1)
                )
                rows.append(
                    {
                        "user_id": f"u{uid:04d}",
                        "feature": f,
                        "timestamp": base + pd.Timedelta(days=offset),
                    }
                )
    return pd.DataFrame(rows)


def test_deep_engagement_scores_higher_than_shallow():
    # Widen the observation window for the shallow cohort so its
    # events-per-week lands below the 5/week benchmark.
    shallow = _build_events(
        n_users=200, features_per_user=1, sessions_per_user=1, weeks=8
    )
    deep = _build_events(
        n_users=200, features_per_user=5, sessions_per_user=6, weeks=4
    )
    u_shallow = usage_depth_score(shallow, frequency_weight=0.5)
    u_deep = usage_depth_score(deep, frequency_weight=0.5)
    assert u_deep.score > u_shallow.score
    assert u_deep.breadth_score > u_shallow.breadth_score
    assert u_deep.frequency_score >= u_shallow.frequency_score


def test_bounds_are_respected():
    events = _build_events(n_users=50, features_per_user=2, sessions_per_user=2)
    result = usage_depth_score(events, frequency_weight=0.5)
    assert 0.0 <= result.score <= 100.0
    assert 0.0 <= result.breadth_score <= 100.0
    assert 0.0 <= result.frequency_score <= 100.0


def test_frequency_weight_endpoints():
    events = _build_events(n_users=100, features_per_user=4, sessions_per_user=5)
    only_breadth = usage_depth_score(events, frequency_weight=0.0)
    only_freq = usage_depth_score(events, frequency_weight=1.0)
    assert only_breadth.score == pytest.approx(only_breadth.breadth_score)
    assert only_freq.score == pytest.approx(only_freq.frequency_score)


def test_missing_column_raises():
    df = pd.DataFrame({"user_id": ["a"], "feat": ["x"]})
    with pytest.raises(KeyError):
        usage_depth_score(df, feature_col="feature", user_col="user_id")


def test_empty_events_returns_zero_score():
    empty = pd.DataFrame(columns=["user_id", "feature", "timestamp"])
    result = usage_depth_score(empty)
    assert result.score == 0.0
    assert result.n_users == 0


def test_dau_mau_ratio_is_reasonable():
    events = _build_events(n_users=120, features_per_user=3, sessions_per_user=4)
    result = usage_depth_score(events, frequency_weight=0.5)
    assert result.dau_mau_ratio is None or 0.0 <= result.dau_mau_ratio <= 1.0
