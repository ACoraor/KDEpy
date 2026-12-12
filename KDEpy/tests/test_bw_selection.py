#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the bandwidth selection.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.optimize
from numpy.polynomial.hermite_e import hermeval

from KDEpy import bw_selection
from KDEpy.bw_selection import (
    _bw_methods,
    _diagonal_bandwidths_2d,
    _isj2d_coefficients,
    _isj_2d_from_coefficients,
    _psi_hat_2d,
    improved_sheather_jones,
    improved_sheather_jones_2d,
    isj_marginal,
)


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


def test_diagonal_bandwidths_match_numerical_amise_minimum():
    for psi20, psi02, psi11, N in [(3.0, 1.0, 0.5, 1000), (10.0, 0.2, 1.0, 500)]:
        t1, t2 = _diagonal_bandwidths_2d(psi20, psi02, psi11, N)

        def amise(s):
            return 1 / (4 * np.pi * N * np.exp(0.5 * (s[0] + s[1]))) + 0.25 * (
                np.exp(2 * s[0]) * psi20 + 2 * np.exp(s[0] + s[1]) * psi11 + np.exp(2 * s[1]) * psi02
            )

        s = scipy.optimize.minimize(amise, x0=np.log([t1, t2]) + 0.5, tol=1e-12).x
        assert np.allclose(np.exp(s), [t1, t2], rtol=1e-4)


def _gaussian_derivative(z, var, n):
    """n-th derivative of the N(0, var) density at z."""
    s = np.sqrt(var)
    coef = np.zeros(n + 1)
    coef[n] = 1.0
    phi = np.exp(-0.5 * (z / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return (-1) ** n * s ** (-n) * hermeval(z / s, coef) * phi


@pytest.mark.parametrize("i, j", [(2, 0), (1, 1), (0, 2), (3, 0), (2, 1)])
def test_psi_hat_matches_direct_double_sum(i, j):
    x = np.random.default_rng(5).standard_normal((200, 2)) * [1.0, 3.0]  # data units
    t = 2e-3  # unit coordinates
    b, spans = _isj2d_coefficients(x, None)
    # Direct double sum in data units, per-axis kernel variance v_a = 2 t spans[a]**2
    N = len(x)
    v = 2 * t * spans**2
    dx1 = x[:, 0][:, None] - x[:, 0][None, :]
    dx2 = x[:, 1][:, None] - x[:, 1][None, :]
    terms = _gaussian_derivative(dx1, v[0], 2 * i) * _gaussian_derivative(dx2, v[1], 2 * j)
    psi_data = (-1) ** (i + j) / N**2 * np.sum(terms)
    # Unit-coordinate relation: psi_unit = spans[0]**(2i+1) * spans[1]**(2j+1) * psi_data
    direct = spans[0] ** (2 * i + 1) * spans[1] ** (2 * j + 1) * psi_data
    assert _psi_hat_2d(b, i, j, t) == pytest.approx(direct, rel=2e-2)


def test_isj_2d_normal_close_to_amise_optimum():
    x = np.random.default_rng(6).normal(0, [1.0, 5.0], size=(5000, 2))
    h = improved_sheather_jones_2d(x)
    assert h == pytest.approx(np.array([1.0, 5.0]) * 5000 ** (-1 / 6), rel=0.2)


def test_isj_2d_scale_equivariant():
    x = np.random.default_rng(7).standard_normal((1000, 2))
    assert np.allclose(
        improved_sheather_jones_2d(x * [1e-3, 1e3]), improved_sheather_jones_2d(x) * [1e-3, 1e3], rtol=1e-6
    )


def test_isj_2d_k5_vs_k6_close():
    x = np.random.default_rng(9).normal(0, [1.0, 2.0], size=(2000, 2))
    b, spans = _isj2d_coefficients(x, None)
    h5 = _isj_2d_from_coefficients(b, spans, len(x), k=5)
    h6 = _isj_2d_from_coefficients(b, spans, len(x), k=6)
    assert np.allclose(h5, h6, rtol=0.05, atol=0)


def test_isj_2d_insensitive_to_padding():
    x = np.random.default_rng(10).normal(0, [1.0, 2.0], size=(2000, 2))
    h = [_isj_2d_from_coefficients(*_isj2d_coefficients(x, None, boundary_rel=rel), len(x)) for rel in (0.15, 0.35)]
    assert h[0] == pytest.approx(h[1], rel=0.05)


@pytest.mark.parametrize("execution_number", range(3))
def test_isj_2d_weights_same_as_resampling(execution_number):
    rng = np.random.default_rng(100 + execution_number)
    x = rng.standard_normal((200, 2))
    sample_weights = rng.integers(low=1, high=100, size=len(x))
    x_resampled = np.repeat(x, repeats=sample_weights, axis=0)
    np.testing.assert_array_almost_equal(
        improved_sheather_jones_2d(x_resampled),
        improved_sheather_jones_2d(x, sample_weights),
    )


def test_isj_2d_zero_weighted_outlier_ignored():
    x = np.random.default_rng(11).standard_normal((200, 2))
    x_with_outlier = np.concatenate((x, np.array([[1000.0, -1000.0]])))
    weights = np.ones(len(x_with_outlier))
    weights[-1] = 0
    np.testing.assert_array_almost_equal(
        improved_sheather_jones_2d(x),
        improved_sheather_jones_2d(x_with_outlier, weights),
    )


def test_isj_2d_constant_column_raises():
    x = np.random.default_rng(12).standard_normal((100, 2))
    x[:, 1] = 3.0
    with pytest.raises(ValueError, match="range"):
        improved_sheather_jones_2d(x)


def test_isj_2d_single_point_raises():
    with pytest.raises(ValueError, match="distinct"):
        improved_sheather_jones_2d(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError, match="distinct"):
        improved_sheather_jones_2d(np.tile([1.0, 2.0], (10, 1)))
    with pytest.raises(ValueError, match="distinct"):
        improved_sheather_jones_2d(np.random.default_rng(13).standard_normal((10, 2)), np.zeros(10))


def test_isj_2d_wrong_dims_raises():
    with pytest.raises(ValueError, match="2D"):
        improved_sheather_jones_2d(np.random.default_rng(14).standard_normal((10, 3)))


@pytest.mark.parametrize(
    "data",
    [
        np.random.default_rng(11).normal(0, [1.0, 3.0], (5, 2)),  # warned before the root search failed
        np.random.default_rng(10).normal(0, [1.0, 3.0], (5, 2)),  # raised ZeroDivisionError
        np.array([[i, j] for i in range(5) for j in range(5)], dtype=float).repeat(20, axis=0),  # lattice
    ],
)
def test_isj_2d_failure_raises_value_error_without_warnings(data):
    with pytest.raises(ValueError):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            try:
                improved_sheather_jones_2d(data)
            finally:
                assert len(record) == 0, [str(w.message) for w in record]


def test_isj_marginal_equals_per_column_isj():
    x = np.random.default_rng(9).standard_normal((800, 3))
    expected = [improved_sheather_jones(x[:, [i]]) for i in range(3)]
    assert np.allclose(isj_marginal(x), expected, rtol=0)


def test_isj_marginal_constant_column_raises():
    x = np.random.default_rng(15).standard_normal((100, 3))
    x[:, 1] = 3.0
    with pytest.raises(ValueError, match="axis 1"):
        isj_marginal(x)


@pytest.mark.parametrize("scale", [1e-4, 1e-2, 1e2, 1e4])
def test_isj_scales_with_data(scale):
    x = np.random.default_rng(0).standard_normal((1000, 1))
    assert improved_sheather_jones(scale * x) == pytest.approx(scale * improved_sheather_jones(x), rel=1e-6)


@pytest.mark.parametrize("n", [10000, 100000])
def test_isj_close_to_amise_optimum_on_normal_data(n):
    x = np.random.default_rng(0).standard_normal((n, 1))
    assert improved_sheather_jones(x) == pytest.approx((4 / 3) ** 0.2 * n**-0.2, rel=0.1)


@pytest.mark.parametrize("offset, scale", [(1e8, 1e-2), (1.7e9, 1.0)])
def test_isj_does_not_depend_on_location(offset, scale):
    x = np.random.default_rng(0).standard_normal((1000, 1))
    expected = scale * improved_sheather_jones(x)
    # Adding the offset keeps only about six significant digits of each point
    assert improved_sheather_jones(offset + scale * x) == pytest.approx(expected, rel=1e-3)


def test_isj_regression_value():
    # Pins the current result, so future changes to ISJ are deliberate
    x = np.random.default_rng(0).standard_normal((1000, 1))
    assert improved_sheather_jones(x) == pytest.approx(0.2789797875221029, rel=1e-6)


def test_isj_tiny_range_does_not_crash():
    x = (np.arange(100.0) * 5e-324).reshape(-1, 1)
    assert improved_sheather_jones(x) > 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_isj_non_finite_data_raises(bad):
    with pytest.raises(ValueError, match="finite data"):
        improved_sheather_jones(np.array([[0.0], [bad], [1.0]]))


def test_isj_zero_range_raises():
    with pytest.raises(ValueError, match="nonzero range"):
        improved_sheather_jones(np.full((50, 1), 2.0))


@pytest.mark.parametrize(
    "data, weights",
    [(np.empty((0, 1)), None), (np.array([[1.0], [2.0]]), np.array([0.0, 0.0]))],
)
def test_isj_no_positive_weight_raises(data, weights):
    with pytest.raises(ValueError, match="positive weight"):
        improved_sheather_jones(data, weights)


def test_isj_marginal_constant_among_positive_weights_raises():
    x = np.random.default_rng(1).standard_normal((50, 2))
    x[1:, 1] = 2.0  # axis 1 is constant except for row 0, which has zero weight
    weights = np.ones(50)
    weights[0] = 0.0
    with pytest.raises(ValueError, match="axis 1"):
        isj_marginal(x, weights)


if __name__ == "__main__":
    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[__file__, "--doctest-modules", "-v", "--durations=15"])
