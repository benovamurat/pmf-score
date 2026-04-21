"""Quickstart: compute the composite PMF score for three synthetic cohorts.

Runs end-to-end in a few seconds with no external data. Prints component
scores, the composite, and a diagnostic report for each regime.
"""

from __future__ import annotations

from pmf_score import (
    diagnose,
    fit_retention_curve,
    flattening_score,
    generate_pmf_signals,
    nps_decomposition,
    pmf_score,
    sean_ellis_score,
    usage_depth_score,
)


def score_regime(regime: str) -> None:
    signals = generate_pmf_signals(pmf_regime=regime, seed=7)

    retention_fit = fit_retention_curve(
        weeks=signals.retention_weeks,
        retention=signals.retention_values,
        method="power_law",
    )
    flatten = flattening_score(retention_fit)
    nps = nps_decomposition(signals.nps_responses)
    ellis = sean_ellis_score(signals.sean_ellis_responses)
    usage = usage_depth_score(
        signals.events,
        feature_col="feature",
        user_col="user_id",
        time_col="timestamp",
        frequency_weight=0.5,
    )

    composite = pmf_score(
        retention_flatten=flatten,
        nps=nps.nps,
        sean_ellis=ellis.very_disappointed,
        usage_depth=usage.score,
    )
    diag = diagnose(composite)

    print(f"\n=== regime: {regime} ===")
    print(
        "  retention: "
        f"R_inf={retention_fit.R_inf:.1f}%  "
        f"lambda={retention_fit.decay_rate:.3f}  "
        f"ttf={retention_fit.time_to_flattening_weeks:.1f}w  "
        f"flatten={flatten:.3f}"
    )
    print(
        f"  nps: promoters={nps.promoters:.1f}% passives={nps.passives:.1f}% "
        f"detractors={nps.detractors:.1f}% NPS={nps.nps:.1f}"
    )
    print(
        f"  sean ellis: very={ellis.very_disappointed:.1f}% "
        f"(threshold={'yes' if ellis.meets_40_percent_threshold else 'no'})"
    )
    print(
        f"  usage: depth={usage.score:.1f}  "
        f"breadth={usage.breadth_score:.1f}  "
        f"freq={usage.frequency_score:.1f}  "
        f"dau_mau={usage.dau_mau_ratio}"
    )
    print(
        f"  COMPOSITE PMF = {composite.score:.1f}  (weakest: "
        f"{diag.weakest_dimension} @ {diag.weakest_score:.1f})"
    )
    print(f"  stage: {diag.stage}")
    print(f"  recommendation: {diag.recommendation}")


def main() -> None:
    print("PMF Score — quickstart on three synthetic regimes")
    for regime in ("low", "medium", "high"):
        score_regime(regime)


if __name__ == "__main__":
    main()
