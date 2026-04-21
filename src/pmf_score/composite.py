"""Composite 0-100 PMF score.

The composite blends four dimensions -- retention flattening, NPS
decomposition, Sean Ellis intensity, and usage depth -- on a common 0-100
scale. The default weighting assigns 40% to retention (behavioral,
hardest to fake), 35% to usage depth, 15% to NPS, and 10% to the Sean
Ellis score. The latter two sum to the 25% the article's formula assigns
to the survey family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

DEFAULT_WEIGHTS: dict[str, float] = {
    "retention": 0.40,
    "usage": 0.35,
    "nps": 0.15,
    "sean_ellis": 0.10,
}


@dataclass
class CompositeScore:
    score: float
    retention_component: float   # 0-100
    nps_component: float         # 0-100
    sean_ellis_component: float  # 0-100
    usage_component: float       # 0-100
    weights: dict[str, float]


def _retention_component(retention_flatten: float) -> float:
    """Scale a flattening score in [0, 1] up to a 0-100 component."""
    x = float(np.clip(retention_flatten, 0.0, 1.0))
    return float(x * 100.0)


def _nps_component(nps: float) -> float:
    """Map NPS in [-100, 100] to [0, 100]. An NPS of 50 -> 75."""
    x = float(np.clip(nps, -100.0, 100.0))
    return float((x + 100.0) / 2.0)


def _sean_ellis_component(very_disappointed_pct: float) -> float:
    """Piecewise-linear map so 40% -> 70 (Ellis threshold) and 60% -> 100."""
    x = float(np.clip(very_disappointed_pct, 0.0, 100.0))
    if x <= 40.0:
        return x / 40.0 * 70.0
    return float(min(70.0 + (x - 40.0) / 20.0 * 30.0, 100.0))


def _normalize_weights(weights: Mapping[str, float]) -> dict[str, float]:
    required = {"retention", "nps", "sean_ellis", "usage"}
    missing = required - set(weights)
    if missing:
        raise KeyError(f"weights missing keys: {sorted(missing)}")
    vals = {k: float(weights[k]) for k in required}
    if any(v < 0 for v in vals.values()):
        raise ValueError("weights must be non-negative")
    total = sum(vals.values())
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    return {k: v / total for k, v in vals.items()}


def pmf_score(
    retention_flatten: float,
    nps: float,
    sean_ellis: float,
    usage_depth: float,
    weights: Optional[Mapping[str, float]] = None,
) -> CompositeScore:
    """Compute the composite PMF score.

    Parameters
    ----------
    retention_flatten
        Flattening score in [0, 1] (e.g. from
        ``retention.flattening_score``).
    nps
        Top-line NPS in [-100, 100].
    sean_ellis
        Sean Ellis "very disappointed" rate in percent (0-100).
    usage_depth
        Usage depth score in 0-100 (e.g. ``usage.usage_depth_score``).
    weights
        Optional overrides. Keys: ``retention``, ``usage``, ``nps``,
        ``sean_ellis``. Values are renormalized to sum to 1.

    Returns
    -------
    CompositeScore
    """
    ws = _normalize_weights(weights or DEFAULT_WEIGHTS)

    r = _retention_component(retention_flatten)
    n = _nps_component(nps)
    s = _sean_ellis_component(sean_ellis)
    u = float(np.clip(usage_depth, 0.0, 100.0))

    composite = (
        ws["retention"] * r
        + ws["nps"] * n
        + ws["sean_ellis"] * s
        + ws["usage"] * u
    )
    composite = float(np.clip(composite, 0.0, 100.0))
    return CompositeScore(
        score=composite,
        retention_component=r,
        nps_component=n,
        sean_ellis_component=s,
        usage_component=u,
        weights=ws,
    )
