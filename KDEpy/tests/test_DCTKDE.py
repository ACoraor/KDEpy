#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Tests for the DCTKDE class.
"""

import numpy as np
import pytest

import KDEpy
from KDEpy.DCTKDE import DCTKDE
from KDEpy.bw_selection import improved_sheather_jones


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


def test_exported():
    assert "DCTKDE" in KDEpy.__all__
