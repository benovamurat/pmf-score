"""Diagnose a single hand-specified cohort.

Demonstrates computing component scores when you already have summary
data rather than raw events -- the common case when bringing the score
into a dashboard.
"""

from __future__ import annotations

import pandas as pd

from pmf_score import (
    diagnose,
    fit_retention_curve,
    flattening_score,
    nps_decomposition,
    pmf_score,
    sean_ellis_score,
    usage_depth_score,
)


def main() -> None:
    # A cohort that retains well but feels flat on NPS.
    retention_curve = pd.Series(
        [100, 68, 52, 45, 41, 38, 36, 35, 35, 34, 34, 34, 34],
        index=range(13),
    )
    fit = fit_retention_curve(retention=retention_curve, method="power_law")
    flatten = flattening_score(fit)

    nps_scores = (
        [10] * 42 + [9] * 18 + [8] * 10 + [7] * 10 + [6] * 4
        + [5] * 3 + [4] * 3 + [3] * 4 + [2] * 2 + [1] * 2 + [0] * 2
    )
    nps = nps_decomposition(nps_scores)

    ellis_responses = (
        ["very"] * 36 + ["somewhat"] * 44 + ["not"] * 20
    )
    ellis = sean_ellis_score(ellis_responses)

    # Synthetic event log so usage depth has a signal to read.
    rows = []
    base = pd.Timestamp("2025-01-01")
    for uid in range(300):
        n_feats = 3 + (uid % 4)
        for f in range(n_feats):
            for s in range(5 + (uid % 6)):
                rows.append(
                    {
                        "user_id": f"u{uid:04d}",
                        "feature": f"feature_{f}",
                        "timestamp": base
                        + pd.Timedelta(days=(uid + f + s) % 28),
                    }
                )
    events = pd.DataFrame(rows)
    usage = usage_depth_score(events, feature_col="feature", user_col="user_id")

    composite = pmf_score(
        retention_flatten=flatten,
        nps=nps.nps,
        sean_ellis=ellis.very_disappointed,
        usage_depth=usage.score,
    )
    diag = diagnose(composite)

    print("hand-specified cohort diagnosis")
    print(f"  retention asymptote: {fit.R_inf:.1f}%  flatten: {flatten:.3f}")
    print(
        f"  nps: {nps.nps:.1f} "
        f"(promoters {nps.promoters:.1f} / passives {nps.passives:.1f} / "
        f"detractors {nps.detractors:.1f})"
    )
    print(
        f"  sean ellis very-disappointed: {ellis.very_disappointed:.1f}% "
        f"(meets 40%: {ellis.meets_40_percent_threshold})"
    )
    print(f"  usage depth: {usage.score:.1f}")
    print(f"  COMPOSITE = {composite.score:.1f}  stage: {diag.stage}")
    print(
        f"  weakest dimension: {diag.weakest_dimension} "
        f"({diag.weakest_score:.1f})"
    )
    print(f"  recommendation: {diag.recommendation}")


if __name__ == "__main__":
    main()
