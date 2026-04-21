"""NPS decomposition and Sean Ellis "very disappointed" scoring.

Both functions operate on lists of raw responses. ``nps_decomposition``
returns rates for promoters, passives, and detractors that always sum to
100, plus the top-line NPS. ``sean_ellis_score`` returns the share of
respondents in the "very disappointed" bucket along with a PMF diagnostic
relative to the 40% threshold popularized by Sean Ellis (2010) and
operationalized by Rahul Vohra (2018) at Superhuman.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence, Union

import numpy as np


@dataclass
class NPSDecomposition:
    promoters: float        # percent scoring 9-10
    passives: float         # percent scoring 7-8
    detractors: float       # percent scoring 0-6
    extreme_detractors: float  # percent scoring 0-3
    nps: float              # promoters - detractors
    n_responses: int


def nps_decomposition(scores: Sequence[Union[int, float]]) -> NPSDecomposition:
    """Decompose raw 0-10 NPS ratings into promoter/passive/detractor rates.

    The returned promoter / passive / detractor percentages sum to 100
    (modulo floating-point error). ``nps`` is the top-line score in
    [-100, 100] and ``extreme_detractors`` isolates the 0-3 tail that the
    companion essay flags as a distinct PMF warning.
    """
    arr = np.asarray(list(scores), dtype=float)
    if arr.size == 0:
        raise ValueError("nps_decomposition requires at least one response")
    if np.any(arr < 0) or np.any(arr > 10):
        raise ValueError("NPS scores must be in [0, 10]")
    n = arr.size
    promoters = float(np.mean(arr >= 9) * 100.0)
    passives = float(np.mean((arr >= 7) & (arr <= 8)) * 100.0)
    detractors = float(np.mean(arr <= 6) * 100.0)
    extreme = float(np.mean(arr <= 3) * 100.0)
    # Guarantee the three buckets sum to exactly 100 by normalizing the
    # largest component against the rounding residual.
    total = promoters + passives + detractors
    if total > 0 and not np.isclose(total, 100.0):
        scale = 100.0 / total
        promoters *= scale
        passives *= scale
        detractors *= scale
    nps = promoters - detractors
    return NPSDecomposition(
        promoters=promoters,
        passives=passives,
        detractors=detractors,
        extreme_detractors=extreme,
        nps=nps,
        n_responses=int(n),
    )


@dataclass
class SeanEllisResult:
    very_disappointed: float       # percent
    somewhat_disappointed: float
    not_disappointed: float
    meets_40_percent_threshold: bool
    n_responses: int


_SE_LABELS = {
    "very_disappointed": {"very_disappointed", "very disappointed", "very", 3},
    "somewhat_disappointed": {
        "somewhat_disappointed",
        "somewhat disappointed",
        "somewhat",
        2,
    },
    "not_disappointed": {
        "not_disappointed",
        "not disappointed",
        "not",
        "none",
        1,
    },
}


def sean_ellis_score(
    responses: Iterable[Union[str, int, float]],
) -> SeanEllisResult:
    """Compute the Sean Ellis PMF intensity score.

    ``responses`` may be text labels (``"very disappointed"``, etc.), the
    shorthands ``"very" / "somewhat" / "not"``, or the numeric codes
    ``3 / 2 / 1``. The returned ``very_disappointed`` rate is the headline
    number; ``meets_40_percent_threshold`` is the classic Ellis rule of
    thumb.
    """
    labels = list(responses)
    if not labels:
        raise ValueError("sean_ellis_score requires at least one response")

    buckets = {"very_disappointed": 0, "somewhat_disappointed": 0, "not_disappointed": 0}
    for r in labels:
        key = r
        if isinstance(r, str):
            key = r.strip().lower().replace("-", " ")
        matched = False
        for bucket, aliases in _SE_LABELS.items():
            if key in aliases:
                buckets[bucket] += 1
                matched = True
                break
        if not matched:
            raise ValueError(
                f"Unrecognized Sean Ellis response {r!r}; expected 'very', "
                f"'somewhat', or 'not' (or 3/2/1)."
            )
    n = sum(buckets.values())
    very = buckets["very_disappointed"] / n * 100.0
    somewhat = buckets["somewhat_disappointed"] / n * 100.0
    not_d = buckets["not_disappointed"] / n * 100.0
    return SeanEllisResult(
        very_disappointed=float(very),
        somewhat_disappointed=float(somewhat),
        not_disappointed=float(not_d),
        meets_40_percent_threshold=bool(very >= 40.0),
        n_responses=int(n),
    )
