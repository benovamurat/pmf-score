"""Diagnostic reports — which dimension is dragging the composite down."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union

from pmf_score.composite import CompositeScore


_RECOMMENDATIONS: dict[str, str] = {
    "retention": (
        "Retention is the weakest dimension. The curve is not flattening "
        "toward a durable asymptote, so few cohorts of users are finding "
        "the product indispensable. Focus on the onboarding-to-aha-moment "
        "path and on whether the activation milestone correlates with "
        "long-run retention before investing in acquisition."
    ),
    "usage": (
        "Usage depth is the weakest dimension. Users return but do not "
        "engage broadly or often. Investigate feature breadth: what share "
        "of users touch 3+ core features, and which features correlate "
        "with retention? A single-feature product with strong retention "
        "is a niche utility, not an expanding PMF."
    ),
    "nps": (
        "NPS is the weakest dimension. Users behave like retained users "
        "but do not speak like promoters. Decompose by segment and use "
        "case to isolate where sentiment diverges from behavior; treat "
        "high passives as the convertible cohort rather than a neutral "
        "middle."
    ),
    "sean_ellis": (
        "The Sean Ellis intensity score is the weakest dimension. Users "
        "would not be 'very disappointed' without the product in large "
        "enough numbers to clear the 40% bar. Interview the disappointed "
        "segment for the job-to-be-done and extend the feature set that "
        "makes them disappointed, rather than broadening into weaker "
        "segments."
    ),
}

_STAGES = [
    (0.0, 25.0, "Pre-PMF: focus on discovery over growth."),
    (25.0, 50.0, "Approaching PMF: narrow the target and deepen the fit."),
    (50.0, 70.0, "Segment PMF: extend fit to adjacent segments."),
    (70.0, 85.0, "Strong PMF: scale growth with confidence in retention."),
    (85.0, 100.01, "Dominant PMF: defend the segment while scaling aggressively."),
]


@dataclass
class Diagnosis:
    composite: float
    stage: str
    weakest_dimension: str
    weakest_score: float
    recommendation: str
    component_scores: dict[str, float]


def _stage_for(score: float) -> str:
    for lo, hi, label in _STAGES:
        if lo <= score < hi:
            return label
    return _STAGES[-1][2]


def diagnose(
    scores: Union[CompositeScore, Mapping[str, float]],
) -> Diagnosis:
    """Return the weakest dimension, the stage label, and a recommendation.

    ``scores`` can be a :class:`CompositeScore` or any mapping with the
    four component scores (``retention``, ``nps``, ``sean_ellis``,
    ``usage``). All component scores must be on the 0-100 scale already.
    """
    if isinstance(scores, CompositeScore):
        components = {
            "retention": scores.retention_component,
            "nps": scores.nps_component,
            "sean_ellis": scores.sean_ellis_component,
            "usage": scores.usage_component,
        }
        composite = float(scores.score)
    else:
        required = {"retention", "nps", "sean_ellis", "usage"}
        missing = required - set(scores)
        if missing:
            raise KeyError(
                f"scores mapping missing required keys: {sorted(missing)}"
            )
        components = {k: float(scores[k]) for k in required}
        # If caller did not include 'composite', compute with default
        # weights on the already-normalized component scores.
        if "composite" in scores:
            composite = float(scores["composite"])
        else:
            from pmf_score.composite import DEFAULT_WEIGHTS

            composite = sum(
                DEFAULT_WEIGHTS[k] * components[k] for k in DEFAULT_WEIGHTS
            )

    weakest = min(components, key=components.get)
    return Diagnosis(
        composite=composite,
        stage=_stage_for(composite),
        weakest_dimension=weakest,
        weakest_score=float(components[weakest]),
        recommendation=_RECOMMENDATIONS[weakest],
        component_scores=components,
    )
