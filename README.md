# PMF Score

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Status: Beta](https://img.shields.io/badge/status-beta-orange.svg)](#limitations)
[![Stack: scipy · pandas · lifelines](https://img.shields.io/badge/stack-scipy%20%C2%B7%20pandas%20%C2%B7%20lifelines-1f4f82.svg)](#method)

A composite **Product-Market Fit score (0-100)** that combines retention
curve fitting, NPS decomposition, the Sean Ellis "very disappointed"
intensity score, and usage depth from event logs. Self-contained;
runs out of the box on synthetic data.

## What is this?

`pmf_score` is a small, honest Python library for turning the vague
question *"do we have product-market fit?"* into a structured
measurement with a composite number and -- more importantly -- a
diagnostic that points at which dimension is dragging the score down.

It implements the framework described in the companion essay
[Quantifying Product-Market Fit](https://productphilosophy.com/articles/product-market-fit-quantified):

- **Retention curve fitting** (shifted exponential + Kaplan-Meier) with a
  flattening score that detects whether a cohort is approaching a
  non-zero asymptote.
- **NPS decomposition** into promoter / passive / detractor rates plus
  an "extreme detractor" (0-3) tail.
- **Sean Ellis intensity** -- the share of users who would be *very
  disappointed* without the product, benchmarked against the classic 40%
  rule.
- **Usage depth** combining feature breadth (share of users touching 3+
  core features) and session frequency (events per user per week).
- **Composite PMF 0-100** -- a weighted blend with configurable weights
  and a diagnostic that names the weakest dimension and suggests a
  recommendation.

## Why this exists

The industry standard for diagnosing PMF is "ask the CEO how things
feel." That is not a measurement. The companion essay --
[Quantifying Product-Market Fit](https://productphilosophy.com/articles/product-market-fit-quantified)
-- argues that PMF is a measurable composite with a quantitative
signature across four dimensions. This library is the reference
implementation of the scoring model from that essay.

## Install

```bash
git clone https://github.com/benovamurat/pmf-score.git
cd pmf-score
pip install -e .
```

Or, if you just want the runtime dependencies:

```bash
pip install -r requirements.txt
```

Python 3.9 or newer.

## Quickstart

```python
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

# 1) Generate a cohort of synthetic PMF signals. Regime is 'low', 'medium',
#    or 'high' -- it seeds retention, NPS, Sean Ellis, and event data at
#    consistent strengths.
signals = generate_pmf_signals(pmf_regime="high", seed=7)

# 2) Fit the retention curve and score the flattening.
fit = fit_retention_curve(
    weeks=signals.retention_weeks,
    retention=signals.retention_values,
    method="power_law",
)
flatten = flattening_score(fit)

# 3) Decompose NPS and compute the Sean Ellis "very disappointed" rate.
nps = nps_decomposition(signals.nps_responses)
ellis = sean_ellis_score(signals.sean_ellis_responses)

# 4) Compute usage depth from a raw event log.
usage = usage_depth_score(
    signals.events,
    feature_col="feature",
    user_col="user_id",
    time_col="timestamp",
    frequency_weight=0.5,
)

# 5) Composite + diagnostic.
score = pmf_score(
    retention_flatten=flatten,
    nps=nps.nps,
    sean_ellis=ellis.very_disappointed,
    usage_depth=usage.score,
)
diag = diagnose(score)

print(f"Composite PMF = {score.score:.1f}")
print(f"Stage         = {diag.stage}")
print(f"Weakest       = {diag.weakest_dimension} ({diag.weakest_score:.1f})")
print(f"Recommendation: {diag.recommendation}")
```

Run the shipped example:

```bash
python examples/quickstart.py
```

## Method

### Retention fit

Fits

$$ R(t) = (R_0 - R_\infty) \cdot e^{-\lambda t} + R_\infty $$

by bounded non-linear least squares (`scipy.optimize.curve_fit`).
`R_inf` is the asymptote -- the PMF signal. `lambda` is the decay rate.
`time_to_flattening_weeks` is the time to approach within 5% of the
asymptote.

`method="kaplan_meier"` runs a non-parametric survival fit via
`lifelines.KaplanMeierFitter` and then back-fits the shifted exponential
on the KM curve so the API is the same.

### Flattening score

A unit-free 0-1 score combining:

1. Asymptote level (share of the 35% benchmark).
2. Tail slope over the last third of the window (how flat the curve is).

Weighted 60/40 toward the asymptote, because the asymptote is what the
essay argues actually matters.

### Composite formula

With default weights `retention=0.40, usage=0.35, nps=0.15,
sean_ellis=0.10`:

$$ \text{PMF} = 0.40\,R + 0.35\,U + 0.15\,N + 0.10\,S $$

where each component is rescaled to [0, 100] before weighting:

| Component | Input | Scaling |
| --- | --- | --- |
| Retention | flattening in [0,1] | `x * 100` |
| NPS       | NPS in [-100,100]   | `(x + 100) / 2` |
| Sean Ellis | % very disappointed | piecewise: 40% -> 70, 60% -> 100 |
| Usage | usage depth 0-100 | passthrough |

## API

| Function | Returns | Purpose |
| --- | --- | --- |
| `fit_retention_curve(weeks, retention, method=...)` | `RetentionFit` | Fit curve (`power_law` or `kaplan_meier`) |
| `flattening_score(curve)` | `float` in [0,1] | Quantify plateau strength |
| `nps_decomposition(scores)` | `NPSDecomposition` | Promoter/passive/detractor + NPS |
| `sean_ellis_score(responses)` | `SeanEllisResult` | "Very disappointed" share vs 40% bar |
| `usage_depth_score(events_df, ...)` | `UsageDepth` | Depth from event logs |
| `pmf_score(retention_flatten, nps, sean_ellis, usage_depth, weights=...)` | `CompositeScore` | Composite 0-100 |
| `diagnose(scores)` | `Diagnosis` | Weakest dimension + recommendation |
| `generate_pmf_signals(pmf_regime=..., seed=...)` | `SyntheticSignals` | Synthetic end-to-end data |

## Worked example

```python
from pmf_score import diagnose, pmf_score

# Pattern 1 from the essay: high retention, low NPS -- the 'necessary
# evil' shape. Users stay, but they do not feel good about it.
score = pmf_score(
    retention_flatten=0.78,   # strong plateau
    nps=-20.0,                # underwater
    sean_ellis=18.0,          # below the 40% bar
    usage_depth=65.0,         # moderate engagement
)
print(score.score)                 # ~50
print(diagnose(score).weakest_dimension)  # 'nps'
```

The composite lands in the "segment PMF" band, but the diagnostic
correctly flags NPS -- the dimension the single-metric view would have
missed.

## Limitations

1. **Category-specific benchmarks.** The thresholds in the scoring
   pipeline (35% retention asymptote, 60% feature breadth, 5 sessions
   per week) are rules of thumb drawn from consumer SaaS. B2B, prosumer,
   and marketplace products will want to adjust them.
2. **Survey sample bias.** Sean Ellis and NPS inputs are
   self-reported. In-product surveys over-represent engaged users, so a
   40% "very disappointed" rate on a response base of 5% of users is not
   the same as 40% on 60% of users. The library does not correct for
   this -- it is worth adjusting before you act on a borderline score.
3. **Founder bias.** Composite scores tend to move to whatever the
   person who chose the inputs hoped they would. The default weights
   deliberately favour behavioral signals (retention, usage) over
   self-reported ones to reduce this, but the user controls the weights.
4. **Snapshot vs trajectory.** A single score is less informative than
   the trajectory of scores over cohorts. The library computes a
   snapshot; tracking the trajectory is the caller's job.
5. **Marketplace liquidity.** Two-sided marketplaces need a liquidity
   dimension in addition to retention / NPS / usage. Out of scope for
   this release.

## References

- Andreessen, M. (2007). *The only thing that matters.* Pmarchive.
- Ellis, S. (2009). *The startup pyramid.* Startup Marketing.
- Hamilton, W. L., Ying, R., Leskovec, J. (2019). *Retention as a
  survival problem.* Working paper on cohort survival curves.
- Reichheld, F. F. (2003). *The one number you need to grow.* Harvard
  Business Review, 81(12), 46-54.
- Ries, E. (2011). *The Lean Startup.* Crown Business.
- Vohra, R. (2018). *How Superhuman built an engine to find
  product/market fit.* First Round Review.

### BibTeX

```bibtex
@article{ellis2009startup,
  author  = {Ellis, Sean},
  title   = {The Startup Pyramid},
  year    = {2009},
  journal = {Startup Marketing},
  note    = {Source of the 40\% ``very disappointed'' rule},
}

@article{reichheld2003,
  author  = {Reichheld, Frederick F.},
  title   = {The One Number You Need to Grow},
  journal = {Harvard Business Review},
  year    = {2003},
  volume  = {81},
  number  = {12},
  pages   = {46--54},
}

@article{hamilton2019retention,
  author  = {Hamilton, William L. and Ying, Rex and Leskovec, Jure},
  title   = {Retention as a Survival Problem},
  year    = {2019},
  note    = {Working paper on cohort survival curves},
}

@book{ries2011lean,
  author    = {Ries, Eric},
  title     = {The Lean Startup},
  year      = {2011},
  publisher = {Crown Business},
}

@article{vohra2018superhuman,
  author  = {Vohra, Rahul},
  title   = {How Superhuman Built an Engine to Find Product/Market Fit},
  journal = {First Round Review},
  year    = {2018},
}
```

## License

MIT. Copyright 2026 Murat Ova.
