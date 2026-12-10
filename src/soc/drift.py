"""Label-free drift signals, the same as in the replay experiment of
mlops-project-2026 (experiments/replay_cicids2018/replay.py)."""

import numpy as np
import pandas as pd

EPS = 1e-4


def _finite(values):
    values = np.asarray(values, dtype="float64")
    return values[np.isfinite(values)]


def psi_from_bins(edges, ref_shares, current):
    """Population Stability Index of one feature, with the bins (inner
    edges) and shares of a reference profile."""
    current = _finite(current)
    if len(current) == 0:
        return 0.0
    counts = np.bincount(np.searchsorted(edges, current, side="right"),
                         minlength=len(edges) + 1)
    c = np.clip(counts / len(current), EPS, None)
    r = np.clip(np.asarray(ref_shares, dtype="float64"), EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def bins(reference, n_bins=10):
    """Inner decile edges of a sample and its share of values per bin."""
    reference = _finite(reference)
    if len(reference) == 0:
        return np.array([]), np.array([1.0])
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))[1:-1]
    counts = np.bincount(np.searchsorted(edges, reference, side="right"),
                         minlength=len(edges) + 1)
    return edges, counts / len(reference)


def psi(reference, current, n_bins=10):
    """PSI of one feature, bins = deciles of the reference sample."""
    edges, shares = bins(reference, n_bins)
    return psi_from_bins(edges, shares, current)


def max_psi(per_feature):
    """(highest PSI, its feature) from a {feature: psi} mapping."""
    series = pd.Series(per_feature, dtype="float64")
    if series.empty:
        return 0.0, None
    return float(series.max()), str(series.idxmax())


def shares(attribution):
    """Attribution profile as a share of its total (mean absolute
    attribution per feature)."""
    series = pd.Series(attribution, dtype="float64").abs()
    total = series.sum()
    return series / total if total > 0 else series


def attribution_drift(profile, reference):
    """Total variation distance (0 to 1) between two attribution profiles."""
    a, b = shares(profile), shares(reference)
    a, b = a.align(b, fill_value=0.0)
    return float(0.5 * (a - b).abs().sum())
