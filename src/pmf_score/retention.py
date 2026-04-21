"""Retention curve fitting and flattening diagnostics.

Two fitting methods are supported:

- ``power_law``: an exponential decay with asymptote,
  R(t) = (R0 - R_inf) * exp(-lambda * t) + R_inf. Parameters are estimated
  by bounded non-linear least squares. Despite the method name (kept for
  API compatibility), this is the shifted exponential model described in
  the companion essay; the asymptote R_inf is the key diagnostic.
- ``kaplan_meier``: a non-parametric survival estimate via ``lifelines``.
  Accepts either a pre-computed retention curve (interpreted as the
  survival function on the given time grid) or raw (duration, event)
  tuples.

The flattening score in ``flattening_score`` is a unit-free measure of how
close the retention curve is to a non-zero asymptote. It combines the
asymptote level with the relative slope at the tail; a curve that bends
into a plateau scores near 1, and a curve that continues decaying toward
zero scores near 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


@dataclass
class RetentionFit:
    """Parameters and diagnostics of a fitted retention curve."""

    method: str
    times: np.ndarray
    retention: np.ndarray
    fitted: np.ndarray
    R0: float
    R_inf: float
    decay_rate: float
    time_to_flattening_weeks: float

    def as_series(self) -> pd.Series:
        return pd.Series(self.fitted, index=self.times, name="fitted_retention")


def _shifted_exponential(t, R0, R_inf, lam):
    """Retention model: shifted exponential decay toward an asymptote."""
    return (R0 - R_inf) * np.exp(-lam * t) + R_inf


def _coerce_curve(
    weeks: Optional[Sequence[float]],
    retention: Union[Sequence[float], pd.Series, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return (t, y) arrays from flexible input shapes."""
    if isinstance(retention, pd.Series):
        t = np.asarray(retention.index.values, dtype=float)
        y = np.asarray(retention.values, dtype=float)
        return t, y
    y = np.asarray(retention, dtype=float)
    if weeks is None:
        t = np.arange(len(y), dtype=float)
    else:
        t = np.asarray(list(weeks), dtype=float)
    if t.shape != y.shape:
        raise ValueError(
            f"time ({t.shape}) and retention ({y.shape}) shapes do not match"
        )
    return t, y


def fit_retention_curve(
    weeks: Optional[Sequence[float]] = None,
    retention: Optional[Union[Sequence[float], pd.Series, np.ndarray]] = None,
    *,
    method: str = "power_law",
    durations: Optional[Iterable[float]] = None,
    events: Optional[Iterable[int]] = None,
) -> RetentionFit:
    """Fit a retention curve and return parameters + fitted values.

    Parameters
    ----------
    weeks
        Optional array of time points (weeks). If ``retention`` is a Series
        its index is used instead.
    retention
        Retention values (percent 0-100 or proportion 0-1). Proportions are
        auto-detected and scaled to percent.
    method
        ``"power_law"`` for the shifted-exponential model, or
        ``"kaplan_meier"`` for the non-parametric survival estimate.
    durations, events
        Raw survival inputs for Kaplan-Meier. If provided they take
        precedence over ``retention``.

    Returns
    -------
    RetentionFit
    """
    method = method.lower()
    if method not in {"power_law", "kaplan_meier"}:
        raise ValueError(
            f"Unknown method {method!r}; expected 'power_law' or 'kaplan_meier'."
        )

    # Kaplan-Meier path: prefer raw survival data if supplied.
    if method == "kaplan_meier":
        from lifelines import KaplanMeierFitter

        kmf = KaplanMeierFitter()
        if durations is not None:
            dur = np.asarray(list(durations), dtype=float)
            ev = (
                np.ones_like(dur, dtype=int)
                if events is None
                else np.asarray(list(events), dtype=int)
            )
            kmf.fit(durations=dur, event_observed=ev)
            if weeks is None:
                t = np.sort(np.unique(dur))
            else:
                t = np.asarray(list(weeks), dtype=float)
            sf = kmf.survival_function_at_times(t).values * 100.0
            y_obs = sf.copy()
        else:
            if retention is None:
                raise ValueError(
                    "kaplan_meier requires either (durations, events) or a "
                    "retention series"
                )
            t, y_obs = _coerce_curve(weeks, retention)
            if np.nanmax(y_obs) <= 1.5:
                y_obs = y_obs * 100.0
            # Synthesize a pseudo-cohort consistent with the observed curve so
            # lifelines can give us a non-parametric fit.
            n0 = 1000
            alive = np.round(y_obs / 100.0 * n0).astype(int)
            alive = np.clip(alive, 0, n0)
            dur_list: list[float] = []
            evt_list: list[int] = []
            prev = n0
            for ti, a in zip(t, alive):
                dropped = max(prev - a, 0)
                for _ in range(dropped):
                    dur_list.append(float(ti))
                    evt_list.append(1)
                prev = a
            for _ in range(prev):
                dur_list.append(float(t[-1]))
                evt_list.append(0)
            kmf.fit(durations=np.array(dur_list), event_observed=np.array(evt_list))
            sf = kmf.survival_function_at_times(t).values * 100.0

        # Estimate the shifted-exponential parameters on the KM curve so we
        # expose a common (R0, R_inf, lam) interface.
        fit = _fit_shifted_exponential(t, sf)
        return RetentionFit(
            method="kaplan_meier",
            times=t,
            retention=y_obs,
            fitted=sf,
            R0=fit["R0"],
            R_inf=fit["R_inf"],
            decay_rate=fit["lam"],
            time_to_flattening_weeks=fit["ttf"],
        )

    # Power-law (shifted exponential) path.
    t, y = _coerce_curve(weeks, retention)
    if np.nanmax(y) <= 1.5:
        y = y * 100.0
    fit = _fit_shifted_exponential(t, y)
    fitted = _shifted_exponential(t, fit["R0"], fit["R_inf"], fit["lam"])
    return RetentionFit(
        method="power_law",
        times=t,
        retention=y,
        fitted=fitted,
        R0=fit["R0"],
        R_inf=fit["R_inf"],
        decay_rate=fit["lam"],
        time_to_flattening_weeks=fit["ttf"],
    )


def _fit_shifted_exponential(t: np.ndarray, y: np.ndarray) -> dict:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size < 3:
        raise ValueError("need at least 3 points to fit a retention curve")
    y0_guess = float(y[0]) if y[0] > 0 else 100.0
    r_inf_guess = float(np.nanmin(y[-3:])) if y.size >= 3 else float(np.nanmin(y))
    r_inf_guess = max(min(r_inf_guess, y0_guess - 1.0), 0.5)
    try:
        popt, _ = curve_fit(
            _shifted_exponential,
            t,
            y,
            p0=[y0_guess, r_inf_guess, 0.3],
            bounds=([0.0, 0.0, 1e-3], [100.0, 100.0, 5.0]),
            maxfev=10000,
        )
        R0, R_inf, lam = (float(popt[0]), float(popt[1]), float(popt[2]))
    except Exception:  # fall back to crude estimates if the solver fails
        R0 = y0_guess
        R_inf = r_inf_guess
        lam = 0.3
    # Time to flattening: weeks until within 5% of asymptote.
    if lam > 1e-6:
        ttf = float(-np.log(0.05) / lam)
    else:
        ttf = float("inf")
    return {"R0": R0, "R_inf": R_inf, "lam": lam, "ttf": ttf}


def flattening_score(curve: Union[RetentionFit, pd.Series, Sequence[float]]) -> float:
    """Score how thoroughly a retention curve flattens toward a plateau.

    Returns a value in [0, 1]. Near 1 means the tail of the curve is nearly
    flat at a non-trivial asymptote (strong plateau). Near 0 means the tail
    continues to decline and the asymptote is effectively zero.
    """
    if isinstance(curve, RetentionFit):
        t = curve.times
        y = curve.fitted
        R_inf = curve.R_inf
    elif isinstance(curve, pd.Series):
        t = np.asarray(curve.index.values, dtype=float)
        y = np.asarray(curve.values, dtype=float)
        if np.nanmax(y) <= 1.5:
            y = y * 100.0
        fit = _fit_shifted_exponential(t, y)
        R_inf = fit["R_inf"]
    else:
        arr = np.asarray(list(curve), dtype=float)
        t = np.arange(arr.size, dtype=float)
        if np.nanmax(arr) <= 1.5:
            arr = arr * 100.0
        fit = _fit_shifted_exponential(t, arr)
        y = arr
        R_inf = fit["R_inf"]

    if y.size < 3:
        return 0.0

    # Asymptote component: credit for plateau level up to a ~35% benchmark.
    asymptote_component = float(np.clip(R_inf / 35.0, 0.0, 1.0))

    # Tail slope component: the fractional change across the last third of
    # the observed window. A flat tail gives values near 0; a steeply
    # declining tail gives large negative deltas.
    tail_start = max(1, int(np.floor(y.size * 2 / 3)))
    tail = y[tail_start:]
    if tail.size < 2:
        tail = y[-2:]
    span = max(tail[0], 1e-6)
    delta = (tail[0] - tail[-1]) / span  # positive = declining
    flatness = float(np.clip(1.0 - max(delta, 0.0) / 0.5, 0.0, 1.0))

    # Convex combination weighted toward the asymptote, which is the PMF
    # signal the essay emphasises.
    score = 0.6 * asymptote_component + 0.4 * flatness
    return float(np.clip(score, 0.0, 1.0))
