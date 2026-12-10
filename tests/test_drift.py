import numpy as np
import pytest

from soc import drift


def test_psi_is_zero_for_the_same_distribution():
    values = np.random.default_rng(0).normal(size=5000)
    assert drift.psi(values, values) == pytest.approx(0, abs=1e-9)


def test_psi_grows_with_the_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=5000)
    small, large = drift.psi(ref, ref + 0.1), drift.psi(ref, ref + 2)
    assert 0 < small < 0.25 < large


def test_psi_ignores_missing_values():
    ref = np.arange(100, dtype=float)
    assert drift.psi(ref, np.r_[ref, np.nan, np.inf]) == pytest.approx(0, abs=1e-9)


def test_reference_bins_give_the_same_psi_as_the_sample():
    rng = np.random.default_rng(1)
    ref, cur = rng.exponential(size=4000), rng.exponential(2, size=4000)
    edges, shares = drift.bins(ref)
    assert drift.psi_from_bins(edges, shares, cur) == pytest.approx(drift.psi(ref, cur))


def test_attribution_drift_is_a_distance_between_shares():
    a = {"x": 2.0, "y": 2.0}
    assert drift.attribution_drift(a, {"x": 1.0, "y": 1.0}) == 0
    assert drift.attribution_drift(a, {"z": 5.0}) == pytest.approx(1)
    assert drift.attribution_drift({"x": 3.0, "y": 1.0}, a) == pytest.approx(0.25)


def test_max_psi():
    assert drift.max_psi({"a": 0.1, "b": 0.7}) == (0.7, "b")
    assert drift.max_psi({}) == (0.0, None)
