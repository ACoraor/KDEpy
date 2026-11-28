#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the DCTKDE class.
"""

import itertools
import time

import numpy as np
import pytest
import scipy.stats

import KDEpy
from KDEpy.DCTKDE import DCTKDE, _FLAT_KERNEL_PERIODS, _sampled_gaussian_damping
from KDEpy.FFTKDE import FFTKDE
from KDEpy.NaiveKDE import NaiveKDE
from KDEpy.bw_selection import improved_sheather_jones, improved_sheather_jones_2d
from KDEpy.utils import autogrid


def _rms(a, b):
    return np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2))


def _exact_product_gaussian(data, weights, grid, bw_vec):
    """Brute-force product-Gaussian KDE evaluated at the rows of `grid`."""
    data = np.asarray(data, dtype=float).reshape(len(data), -1)
    grid = np.asarray(grid, dtype=float).reshape(len(grid), -1)
    if weights is None:
        weights = np.full(len(data), 1.0 / len(data))
    else:
        weights = np.asarray(weights, dtype=float) / np.sum(weights)
    out = np.zeros(len(grid))
    for point, weight in zip(data, weights):
        out += weight * np.prod(scipy.stats.norm.pdf(grid, loc=point, scale=bw_vec), axis=1)
    return out


def test_only_gaussian_kernel():
    with pytest.raises(ValueError):
        DCTKDE(kernel="epa")


@pytest.mark.parametrize("bounds", [(1.0, 0.0), (0.0, 0.0), [(0, 1), (0, 1)], "x"])
def test_invalid_bounds_1d(bounds):
    with pytest.raises(ValueError):
        DCTKDE(bw=1, bounds=bounds).fit(np.random.randn(50))


def test_bounds_normalized_per_axis():
    kde = DCTKDE(bw=1, bounds=[(0, None), None]).fit(np.random.rand(50, 2))
    assert kde._bounds == [(0.0, None), (None, None)]


def test_data_outside_bounds_raises():
    with pytest.raises(ValueError):
        DCTKDE(bw=1, bounds=(0, None)).fit(np.array([-1.0, 1.0]))


def test_per_axis_bw_wrong_length_raises():
    with pytest.raises(ValueError):
        DCTKDE(bw=[0.1, 0.2, 0.3]).fit(np.random.randn(50, 2))


def test_per_point_bw_array_rejected():
    with pytest.raises(ValueError):
        DCTKDE(bw=np.full(50, 0.3)).fit(np.random.randn(50, 2))


def test_obs_equal_dims_bw_is_per_axis():
    kde = DCTKDE(bw=[0.1, 0.2]).fit(np.random.randn(2, 2))
    assert np.allclose(kde._bw_vec, [0.1, 0.2])


def test_all_zero_weights_raise():
    with pytest.raises(ValueError):
        DCTKDE(bw=1).fit(np.random.randn(10), weights=np.zeros(10))


def test_isj_string_matches_existing_1d_selector():
    x = np.random.default_rng(1).standard_normal(500)
    assert DCTKDE(bw="ISJ").fit(x)._bw_vec[0] == improved_sheather_jones(x.reshape(-1, 1))


def test_dctkde_isj_2d_uses_selector():
    x = np.random.default_rng(8).standard_normal((500, 2))
    assert np.allclose(DCTKDE(bw="ISJ").fit(x)._bw_vec, improved_sheather_jones_2d(x))


def test_exported():
    assert "DCTKDE" in KDEpy.__all__


@pytest.mark.parametrize(
    "d, n_grid, bw",
    [(1, 2**10, 0.1), (1, 2**10, 1.0), (1, 2**10, 100.0), (2, (128, 128), 0.3), (3, (40, 40, 40), 0.5)],
)
def test_accuracy_class_matches_fftkde(d, n_grid, bw):
    data = np.random.default_rng(0).standard_normal((300, d))
    grid, y_dct = DCTKDE(bw=bw).fit(data).evaluate(n_grid)
    y_fft = FFTKDE("gaussian", bw=bw).fit(data).evaluate(grid)
    y_naive = NaiveKDE("gaussian", bw=bw).fit(data).evaluate(grid)
    assert _rms(y_dct, y_naive) <= 1.5 * _rms(y_fft, y_naive) + 1e-8


def test_bw_below_grid_spacing():
    data = np.random.default_rng(0).standard_normal((300, 1))
    grid = np.linspace(-6, 6, 2**10)
    bw = 0.5 * 12 / (2**10 - 1)
    y_dct = DCTKDE(bw=bw).fit(data).evaluate(grid)
    y_fft = FFTKDE("gaussian", bw=bw).fit(data).evaluate(grid)
    y_naive = NaiveKDE("gaussian", bw=bw).fit(data).evaluate(grid)
    assert _rms(y_dct, y_naive) <= 1.5 * _rms(y_fft, y_naive) + 1e-8


def test_no_negative_density():
    rng = np.random.default_rng(1)
    data = np.concatenate([-1 + 1e-3 * rng.standard_normal(50), 1 + 1e-3 * rng.standard_normal(50)])
    _, y = DCTKDE(bw=0.01).fit(data).evaluate(2**10)
    assert np.all(y >= 0)


def test_per_axis_bandwidth_matches_product_kernel():
    data = np.random.default_rng(2).standard_normal((300, 2))
    grid, y = DCTKDE(bw=[0.3, 0.8]).fit(data).evaluate((256, 256))
    assert _rms(y, _exact_product_gaussian(data, None, grid, np.array([0.3, 0.8]))) < 1e-3


def test_weights_match_naive():
    rng = np.random.default_rng(3)
    data = rng.standard_normal((300, 1))
    weights = rng.uniform(0, 1, 300)
    grid, y_dct = DCTKDE(bw=0.5).fit(data, weights).evaluate(2**10)
    y_fft = FFTKDE("gaussian", bw=0.5).fit(data, weights).evaluate(grid)
    y_naive = NaiveKDE("gaussian", bw=0.5).fit(data, weights).evaluate(grid)
    assert _rms(y_dct, y_naive) <= 1.5 * _rms(y_fft, y_naive) + 1e-8


@pytest.mark.parametrize(
    "data, split_index", list(itertools.product([[-1, 0, 1, 10], [1, 2, 3, 4], [1, 1, 1, 2]], [1, 2, 3]))
)
def test_additivity(data, split_index):
    x = np.linspace(-10, 12)

    # Fit to all data
    y = DCTKDE().fit(data).evaluate(x)

    # Fit to splits, and compensate for smaller data using weights
    weight_1 = split_index / len(data)
    y_1 = DCTKDE().fit(data[:split_index]).evaluate(x) * weight_1

    weight_2 = (len(data) - split_index) / len(data)
    y_2 = DCTKDE().fit(data[split_index:]).evaluate(x) * weight_2

    # Additive property of the functions
    assert np.allclose(y, y_1 + y_2)


def test_constant_column_with_supplied_bw():
    data = np.column_stack([np.random.randn(100), np.full(100, 2.0)])
    grid, y = DCTKDE(bw=0.5).fit(data).evaluate((64, 64))
    assert np.all(np.isfinite(y))


def test_single_point_is_one_gaussian():
    grid, y = DCTKDE(bw=0.5).fit(np.array([0.0])).evaluate(2**10 + 1)  # odd: 0 is a node
    ref = scipy.stats.norm(0, 0.5).pdf(grid)
    assert np.max(np.abs(y - ref)) < 1e-4 * np.max(ref)


def test_auto_grid_padded_for_negligible_reflection():
    grid, y = DCTKDE(bw=1.0).fit(np.array([0.0])).evaluate(2**10 + 1)
    assert grid[0] <= -8.0 and grid[-1] >= 8.0


def test_auto_grid_padded_per_axis_for_anisotropic_bw():
    data = np.random.default_rng(6).normal(0, [1, 1000], (500, 2))
    bw = np.array([0.2, 200.0])
    grid, y = DCTKDE(bw=bw).fit(data).evaluate((128, 128))
    # Each axis is padded by its own bandwidth, not by the largest one
    assert grid[:, 0].min() == pytest.approx(data[:, 0].min() - 8 * 0.2)
    assert grid[:, 1].min() == pytest.approx(data[:, 1].min() - 8 * 200.0)
    y_ref = _exact_product_gaussian(data, None, grid, bw)
    assert _rms(y, y_ref) < 1e-3 * np.max(y_ref)


def test_auto_grid_padding_at_least_fraction_of_range():
    data = np.random.default_rng(7).uniform(0, 100, 200)
    grid, _ = DCTKDE(bw=0.1).fit(data).evaluate(64)
    assert np.isclose(grid[0], data.min() - 0.05 * np.ptp(data))
    assert np.isclose(grid[-1], data.max() + 0.05 * np.ptp(data))


@pytest.mark.parametrize("data_dims, grid_dims", [(1, 2), (2, 1), (2, 3)])
def test_grid_columns_must_match_data_dims(data_dims, grid_dims):
    data = np.random.default_rng(8).standard_normal((50, data_dims))
    grid = autogrid(np.zeros((1, grid_dims)), 5.0, 8)
    with pytest.raises(ValueError, match="columns"):
        DCTKDE(bw=1).fit(data).evaluate(grid)


def test_unsorted_or_non_equidistant_grid_raises():
    data = np.random.randn(50)
    with pytest.raises(ValueError):
        DCTKDE(bw=1).fit(data).evaluate(np.array([-5.0, -1.0, 0.0, 5.0]))


@pytest.mark.parametrize(
    "grid, data",
    [
        (np.array([0.0, 1e-9, 5e-9, 6e-9]), np.array([3e-9])),  # non-equidistant on a tiny scale
        (np.linspace(-10, 10, 11)[::-1].copy(), np.zeros(1)),  # unsorted (descending)
        (np.linspace(-10, 10, 11)[[0, 2, 1, 3, 4, 5, 6, 7, 8, 9, 10]], np.zeros(1)),  # unsorted
    ],
)
def test_bad_user_grids_raise(grid, data):
    with pytest.raises(ValueError):
        DCTKDE(bw=1).fit(data).evaluate(grid)


def test_large_bw_on_small_user_grid_is_flat_and_fast():
    start = time.perf_counter()
    y = DCTKDE(bw=1e6).fit([0.0]).evaluate(np.linspace(-1, 1, 10))
    assert time.perf_counter() - start < 2.0
    assert np.allclose(y, 0.5, rtol=1e-12, atol=0)


@pytest.mark.parametrize("n, dx", [(2, 1.0), (10, 0.2), (1025, 0.01)])
def test_flat_damping_shortcut_matches_folding_at_threshold(n, dx):
    unit = np.zeros(n)
    unit[0] = 1.0
    threshold = _FLAT_KERNEL_PERIODS * 2 * (n - 1) * dx
    # Just below the threshold the folding is used, and already gives the unit vector
    below = _sampled_gaussian_damping(n, dx, threshold * (1 - 1e-9))
    assert np.allclose(below, unit, rtol=0, atol=1e-13)
    # At and above the threshold the shortcut returns it exactly
    assert np.array_equal(_sampled_gaussian_damping(n, dx, threshold), unit)
    assert np.array_equal(_sampled_gaussian_damping(n, dx, 10 * threshold), unit)


def test_non_cartesian_grid_raises():
    # KDEpy's N-D linear_binning wraps out-of-grid points, so grid checks are required
    data = np.random.default_rng(4).standard_normal((50, 2))
    grid = autogrid(data, 4.0, (16, 16))[:-1]
    with pytest.raises(ValueError):
        DCTKDE(bw=1).fit(data).evaluate(grid)


def _trapezoid(y, x, axis=-1):
    """Trapezoid rule along axis, independent of the NumPy version."""
    y = np.moveaxis(np.asarray(y, dtype=float), axis, -1)
    return np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1)


def test_reflection_matches_mirrored_naive():
    data = np.random.default_rng(3).exponential(1.0, 1000)
    grid, y = DCTKDE(bw=0.2, bounds=(0, None)).fit(data).evaluate(2**10)
    assert grid[0] == 0.0
    y_ref = 2 * NaiveKDE("gaussian", bw=0.2).fit(np.concatenate([data, -data])).evaluate(grid)
    ratio = np.max(np.abs(y - y_ref)) / np.max(y_ref)
    assert ratio < 1e-3


def test_mass_conserved_bounded_1d():
    data = np.random.default_rng(3).exponential(1.0, 1000)
    grid, y = DCTKDE(bw=0.2, bounds=(0, None)).fit(data).evaluate(2**10)
    mass = _trapezoid(y, grid)
    assert abs(mass - 1) < 1e-10


def test_mass_conserved_bounded_2d():
    data = np.random.default_rng(4).beta(2, 5, size=(2000, 2))
    grid, y = DCTKDE(bw=0.05, bounds=[(0, 1), (0, 1)]).fit(data).evaluate((128, 128))
    assert grid[0, 0] == 0.0 and grid[-1, 1] == 1.0
    z = y.reshape(128, 128)
    xs, ys = np.unique(grid[:, 0]), np.unique(grid[:, 1])
    mass = _trapezoid(_trapezoid(z, ys, axis=1), xs)
    assert abs(mass - 1) < 1e-10


def test_zero_bound_is_a_bound_and_open_side_is_padded():
    data = np.random.default_rng(5).uniform(0.5, 2, 100)
    grid, _ = DCTKDE(bw=0.1, bounds=(0, None)).fit(data).evaluate(64)
    assert grid[0] == 0.0
    assert np.isclose(grid[-1], data.max() + 8 * 0.1)


def test_apply_bounds_to_grid_cartesian_order():
    from KDEpy.DCTKDE import _apply_bounds_to_grid
    from KDEpy.utils import cartesian

    grid = cartesian([np.linspace(0.2, 0.8, 4), np.linspace(-3, 3, 5)])
    out = _apply_bounds_to_grid(grid, [(0, 1), (None, None)])
    expected = cartesian([np.linspace(0, 1, 4), np.linspace(-3, 3, 5)])
    assert np.array_equal(out, expected)


def test_user_grid_must_end_at_bounds():
    data = np.random.rand(100)
    with pytest.raises(ValueError):
        DCTKDE(bw=0.1, bounds=(0, 1)).fit(data).evaluate(np.linspace(-0.5, 1.5, 256))
    # A grid ending exactly at the bounds is accepted
    y = DCTKDE(bw=0.1, bounds=(0, 1)).fit(data).evaluate(np.linspace(0, 1, 256))
    assert y.shape == (256,)


def test_dctkde_isj_marginal_3d_runs():
    x = np.random.default_rng(10).standard_normal((800, 3))
    grid, y = DCTKDE(bw="ISJ-marginal").fit(x).evaluate((32, 32, 32))
    assert np.all(np.isfinite(y))


def test_dctkde_isj_on_3d_points_to_marginal():
    with pytest.raises(ValueError, match="ISJ-marginal"):
        DCTKDE(bw="ISJ").fit(np.random.randn(100, 3))
