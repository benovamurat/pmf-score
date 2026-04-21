"""Usage depth scoring from raw event logs.

The score blends two dimensions:

- **Feature breadth**: share of active users touching 3+ core features in
  the observed window.
- **Session frequency**: mean events-per-user-per-week, benchmarked so the
  "strong PMF" band from the companion essay (3+ weekly sessions in B2B,
  5+ in consumer) maps to ~1.0.

Both components are combined into a single 0-100 score using
``frequency_weight``. The default 0.5 weight mirrors the article's table 2
(feature breadth 35%, session metrics 40% of the usage depth column,
normalized to equal weight).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class UsageDepth:
    score: float
    breadth_score: float       # 0-100
    frequency_score: float     # 0-100
    dau_mau_ratio: Optional[float]
    features_per_user: float
    events_per_user_per_week: float
    n_users: int


def usage_depth_score(
    events_df: pd.DataFrame,
    feature_col: str = "feature",
    user_col: str = "user_id",
    *,
    time_col: Optional[str] = "timestamp",
    frequency_weight: float = 0.5,
    core_feature_threshold: int = 3,
    weeks: Optional[float] = None,
) -> UsageDepth:
    """Compute a 0-100 usage depth score from an event-level DataFrame.

    Parameters
    ----------
    events_df
        DataFrame with at least ``user_col`` and ``feature_col``; each row
        is one event. If ``time_col`` is present it is used to derive the
        observation window and the DAU/MAU ratio.
    feature_col
        Column with the feature/product area each event belongs to.
    user_col
        Column with the user identifier.
    time_col
        Column with timestamps (``datetime64``). Optional.
    frequency_weight
        Weight on the frequency component in [0, 1]. Breadth gets the
        remainder.
    core_feature_threshold
        Minimum distinct features a user needs to touch to count as
        "broadly engaged".
    weeks
        If given, overrides the window inferred from ``time_col`` when
        normalizing event rates.

    Returns
    -------
    UsageDepth
    """
    if not 0.0 <= frequency_weight <= 1.0:
        raise ValueError("frequency_weight must lie in [0, 1]")
    for col in (feature_col, user_col):
        if col not in events_df.columns:
            raise KeyError(f"events_df missing required column {col!r}")
    if events_df.empty:
        return UsageDepth(0.0, 0.0, 0.0, None, 0.0, 0.0, 0)

    users = events_df[user_col]
    n_users = int(users.nunique())

    # --- breadth: distinct features per user ---
    features_per_user_series = (
        events_df.groupby(user_col)[feature_col].nunique()
    )
    mean_features = float(features_per_user_series.mean())
    broad_share = float(
        (features_per_user_series >= core_feature_threshold).mean()
    )
    # Benchmark: 60%+ broad users == strong PMF -> map to 100.
    breadth_score = float(np.clip(broad_share / 0.60 * 100.0, 0.0, 100.0))

    # --- frequency: events per user per week ---
    if time_col is not None and time_col in events_df.columns:
        ts = pd.to_datetime(events_df[time_col])
        span_days = max((ts.max() - ts.min()).total_seconds() / 86400.0, 1.0)
        observed_weeks = span_days / 7.0
    else:
        observed_weeks = 1.0
    if weeks is not None:
        observed_weeks = float(weeks)
    observed_weeks = max(observed_weeks, 1e-6)

    events_per_user = len(events_df) / max(n_users, 1)
    events_per_user_per_week = events_per_user / observed_weeks
    # Benchmark: 5 sessions/week for consumer == strong PMF.
    frequency_score = float(
        np.clip(events_per_user_per_week / 5.0 * 100.0, 0.0, 100.0)
    )

    # --- DAU/MAU ratio (if timestamps exist) ---
    dau_mau = None
    if time_col is not None and time_col in events_df.columns:
        df = events_df.copy()
        df[time_col] = pd.to_datetime(df[time_col])
        df["_day"] = df[time_col].dt.floor("D")
        window_end = df[time_col].max()
        window_start_mau = window_end - pd.Timedelta(days=29)
        mau_mask = df[time_col] >= window_start_mau
        mau = df.loc[mau_mask, user_col].nunique()
        # Average daily actives across the MAU window.
        daily = (
            df.loc[mau_mask]
            .groupby("_day")[user_col]
            .nunique()
        )
        if mau > 0 and not daily.empty:
            dau_mau = float(daily.mean() / mau)

    score = (
        (1.0 - frequency_weight) * breadth_score
        + frequency_weight * frequency_score
    )
    score = float(np.clip(score, 0.0, 100.0))

    return UsageDepth(
        score=score,
        breadth_score=breadth_score,
        frequency_score=frequency_score,
        dau_mau_ratio=dau_mau,
        features_per_user=mean_features,
        events_per_user_per_week=float(events_per_user_per_week),
        n_users=n_users,
    )
