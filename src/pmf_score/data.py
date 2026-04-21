"""Synthetic data generator for end-to-end PMF scoring demos.

``generate_pmf_signals`` produces a bundle of signals that mirror the
structure of real product data: a cohort retention curve, NPS responses,
Sean Ellis responses, and an event log. Three regimes -- ``"low"``,
``"medium"``, ``"high"`` -- parameterize how strongly the composite score
should resolve.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass
class SyntheticSignals:
    regime: str
    retention_weeks: np.ndarray
    retention_values: np.ndarray        # percent, 0-100
    nps_responses: np.ndarray           # 0-10 integers
    sean_ellis_responses: list[str]     # "very" | "somewhat" | "not"
    events: pd.DataFrame                # columns: user_id, feature, timestamp


_REGIME_PRESETS = {
    "low": {
        "R0": 100.0,
        "R_inf": 3.0,
        "lam": 0.75,
        "nps_mix": (0.10, 0.25, 0.65),     # promoter/passive/detractor
        "sean_mix": (0.15, 0.40, 0.45),     # very/somewhat/not
        "n_users": 250,
        "features": 8,
        "active_features_mean": 1.3,
        "sessions_per_user_per_week": 0.8,
        "weeks": 12,
    },
    "medium": {
        "R0": 100.0,
        "R_inf": 18.0,
        "lam": 0.45,
        "nps_mix": (0.30, 0.40, 0.30),
        "sean_mix": (0.30, 0.45, 0.25),
        "n_users": 400,
        "features": 10,
        "active_features_mean": 2.6,
        "sessions_per_user_per_week": 2.5,
        "weeks": 12,
    },
    "high": {
        "R0": 100.0,
        "R_inf": 38.0,
        "lam": 0.35,
        "nps_mix": (0.60, 0.25, 0.15),
        "sean_mix": (0.55, 0.30, 0.15),
        "n_users": 600,
        "features": 10,
        "active_features_mean": 4.4,
        "sessions_per_user_per_week": 4.5,
        "weeks": 12,
    },
}


def generate_pmf_signals(
    pmf_regime: Literal["low", "medium", "high"] = "medium",
    *,
    seed: int = 0,
) -> SyntheticSignals:
    """Generate a full synthetic PMF signal bundle for a given regime."""
    if pmf_regime not in _REGIME_PRESETS:
        raise ValueError(
            f"pmf_regime must be one of {list(_REGIME_PRESETS)}, got {pmf_regime!r}"
        )
    cfg = _REGIME_PRESETS[pmf_regime]
    rng = np.random.default_rng(seed)

    weeks = np.arange(cfg["weeks"] + 1, dtype=float)
    noise = rng.normal(scale=1.2, size=weeks.size)
    retention = (
        (cfg["R0"] - cfg["R_inf"]) * np.exp(-cfg["lam"] * weeks) + cfg["R_inf"]
    )
    retention = retention + noise
    retention[0] = cfg["R0"]
    retention = np.clip(retention, 0.0, 100.0)

    # NPS responses
    n_nps = 300
    p_prom, p_pass, p_det = cfg["nps_mix"]
    buckets = rng.choice(
        ["prom", "pass", "det"], size=n_nps, p=[p_prom, p_pass, p_det]
    )
    nps_values = np.empty(n_nps, dtype=int)
    nps_values[buckets == "prom"] = rng.integers(
        9, 11, size=int((buckets == "prom").sum())
    )
    nps_values[buckets == "pass"] = rng.integers(
        7, 9, size=int((buckets == "pass").sum())
    )
    nps_values[buckets == "det"] = rng.integers(
        0, 7, size=int((buckets == "det").sum())
    )

    # Sean Ellis responses
    n_se = 200
    p_very, p_som, p_not = cfg["sean_mix"]
    se_labels = rng.choice(
        ["very", "somewhat", "not"], size=n_se, p=[p_very, p_som, p_not]
    ).tolist()

    # Event log
    n_users = cfg["n_users"]
    features = [f"feature_{i}" for i in range(cfg["features"])]
    start = pd.Timestamp("2025-01-01")
    mean_features = cfg["active_features_mean"]
    events_list: list[dict] = []
    for uid in range(n_users):
        n_feat = max(1, int(rng.poisson(mean_features)))
        n_feat = min(n_feat, cfg["features"])
        user_features = rng.choice(features, size=n_feat, replace=False)
        lam_events = cfg["sessions_per_user_per_week"] * cfg["weeks"]
        n_events = max(1, int(rng.poisson(lam_events)))
        for _ in range(n_events):
            feat = rng.choice(user_features)
            day = rng.integers(0, cfg["weeks"] * 7)
            ts = start + pd.Timedelta(days=int(day), minutes=int(rng.integers(0, 1440)))
            events_list.append(
                {"user_id": f"u{uid:05d}", "feature": feat, "timestamp": ts}
            )
    events_df = pd.DataFrame(events_list)
    if not events_df.empty:
        events_df = events_df.sort_values("timestamp").reset_index(drop=True)

    return SyntheticSignals(
        regime=pmf_regime,
        retention_weeks=weeks,
        retention_values=retention,
        nps_responses=nps_values,
        sean_ellis_responses=se_labels,
        events=events_df,
    )
