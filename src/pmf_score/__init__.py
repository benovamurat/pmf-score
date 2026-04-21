"""pmf_score — composite Product-Market Fit scoring.

A quantitative framework for diagnosing product-market fit as a composite of
retention behavior, satisfaction distribution, and engagement depth. The
companion to https://productphilosophy.com/articles/product-market-fit-quantified.

Public surface:

- retention.fit_retention_curve(weeks, retention, method=...)
- retention.flattening_score(curve)
- survey.nps_decomposition(scores)
- survey.sean_ellis_score(responses)
- usage.usage_depth_score(events_df, ...)
- composite.pmf_score(...)
- diagnostic.diagnose(scores)
- data.generate_pmf_signals(pmf_regime=..., seed=...)
"""

from pmf_score.retention import (
    fit_retention_curve,
    flattening_score,
    RetentionFit,
)
from pmf_score.survey import (
    nps_decomposition,
    sean_ellis_score,
    NPSDecomposition,
)
from pmf_score.usage import usage_depth_score, UsageDepth
from pmf_score.composite import pmf_score, DEFAULT_WEIGHTS, CompositeScore
from pmf_score.diagnostic import diagnose, Diagnosis
from pmf_score.data import generate_pmf_signals, SyntheticSignals

__version__ = "0.1.0"

__all__ = [
    "fit_retention_curve",
    "flattening_score",
    "RetentionFit",
    "nps_decomposition",
    "sean_ellis_score",
    "NPSDecomposition",
    "usage_depth_score",
    "UsageDepth",
    "pmf_score",
    "DEFAULT_WEIGHTS",
    "CompositeScore",
    "diagnose",
    "Diagnosis",
    "generate_pmf_signals",
    "SyntheticSignals",
    "__version__",
]
