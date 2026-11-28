#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the bandwidth selection.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from KDEpy import bw_selection
from KDEpy.bw_selection import _bw_methods, improved_sheather_jones


@pytest.fixture(scope="module")
def data() -> np.ndarray:
    return np.random.randn(100, 1)


@pytest.mark.parametrize("method", _bw_methods.values())
def test_equal_weights_dont_changed_bw(data, method):
    weights = np.ones_like(data).squeeze() * 2
    bw_no_weights = method(data, weights=None)
    bw_weighted = method(data, weights=weights)
    np.testing.assert_almost_equal(bw_no_weights, bw_weighted)


def test_isj_bw_weights_single_zero_weighted_point(data):
    data_with_outlier = np.concatenate((data.copy(), np.array([[1000]])))
    weights = np.ones_like(data_with_outlier).squeeze()
    weights[-1] = 0

    np.testing.assert_array_almost_equal(
        improved_sheather_jones(data),
        improved_sheather_jones(data_with_outlier, weights),
    )


# multiple runs to allow a good spread of catching errors
@pytest.mark.parametrize("execution_number", range(5))
def test_isj_bw_weights_same_as_resampling(data, execution_number):
    sample_weights = np.random.randint(low=1, high=100, size=len(data))
    data_resampled = np.repeat(data, repeats=sample_weights).reshape((-1, 1))
    np.testing.assert_array_almost_equal(
        improved_sheather_jones(data_resampled),
        improved_sheather_jones(data, sample_weights),
    )


def _golden():
    rng = np.random.default_rng(42)
    normal = rng.standard_normal(1000)
    bimodal = np.concatenate([rng.normal(-3, 1, 500), rng.normal(3, 0.5, 500)])
    expo = rng.exponential(1.0, 1000)
    # Values recorded with the unmodified `_root`
    return [(normal, 0.08571777717825935), (bimodal, 0.09272748245179811), (expo, 0.024914196249134973)]


@pytest.mark.parametrize("data, expected", _golden())
def test_isj_unchanged_where_it_converged(data, expected):
    assert improved_sheather_jones(data.reshape(-1, 1)) == pytest.approx(expected, rel=1e-12)


def test_root_rejects_unconverged_brentq_result(monkeypatch):
    def fake(*args, **kwargs):
        return 0.5, SimpleNamespace(converged=False)

    monkeypatch.setattr(bw_selection, "brentq", fake)
    with pytest.raises(ValueError):
        improved_sheather_jones(np.random.randn(100, 1))


def test_root_raises_when_brentq_converges_to_nonpositive_root(monkeypatch):
    def fake(*args, **kwargs):
        return 0.0, SimpleNamespace(converged=True)

    monkeypatch.setattr(bw_selection, "brentq", fake)
    with pytest.raises(ValueError):
        improved_sheather_jones(np.random.randn(100, 1))


def _isj_or_error(data):
    # Degenerate inputs (e.g. zero range) make `_fixed_point` divide by zero
    # before ISJ raises; silence those floating-point warnings here.
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return improved_sheather_jones(data.reshape(-1, 1))
    except ValueError as err:
        return err


def _hard_inputs():
    rng = np.random.default_rng(0)
    two_far_normals = np.concatenate([rng.normal(-50, 1, 250), rng.normal(50, 1, 250)])
    cauchy = np.random.default_rng(0).standard_cauchy(1000)
    return [
        two_far_normals,
        cauchy,
        np.repeat([0.0, 1.0, 2.0, 3.0, 4.0], 200),
        np.array([0.0, 1.0, 3.0]),
        np.full(50, 2.0),  # zero range: ISJ raises ValueError
    ]


@pytest.mark.parametrize("data", _hard_inputs())
def test_isj_returns_positive_or_raises_on_hard_inputs(data):
    result = _isj_or_error(data)
    assert isinstance(result, ValueError) or (np.isfinite(result) and result > 0)


_SCALE_REASON = (
    "ISJ is not scale equivariant: bandwidth = sqrt(t_star) * R uses the data range R, but t_star is in "
    "units of the grid span R + 2*max(0.5R, 6); the absolute padding makes span/R scale-dependent"
)


@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(1e-3, marks=pytest.mark.xfail(strict=True, reason=_SCALE_REASON)),
        pytest.param(1e3, marks=pytest.mark.xfail(strict=True, reason=_SCALE_REASON)),
    ],
)
def test_isj_scale_equivariant(scale):
    x = np.random.default_rng(0).standard_normal((1000, 1))
    assert improved_sheather_jones(scale * x) == pytest.approx(scale * improved_sheather_jones(x), rel=1e-3)


if __name__ == "__main__":
    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[__file__, "--doctest-modules", "-v", "--durations=15"])
