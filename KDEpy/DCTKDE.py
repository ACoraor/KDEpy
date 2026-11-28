#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module for the DCTKDE.
"""

import numbers
from typing import Callable, Optional, Sequence, Union

import numpy as np

from KDEpy import bw_selection
from KDEpy.BaseKDE import BaseKDE
from KDEpy.bw_selection import improved_sheather_jones


def _dctkde_isj(data: np.ndarray, weights: Optional[np.ndarray] = None) -> Union[float, np.ndarray]:
    """
    Improved Sheather Jones bandwidth selection for the DCTKDE.

    In one dimension this delegates to ``improved_sheather_jones``. Higher
    dimensions are not supported yet.

    Parameters
    ----------
    data: array-like
        Data of shape (obs, dims).
    weights: array-like or None
        One weight per data point.

    Returns
    -------
    bw
        The selected bandwidth.

    Examples
    --------
    >>> bw = _dctkde_isj(np.random.randn(200, 1))
    >>> assert bw > 0
    """
    data = np.asarray(data)
    if data.ndim == 2 and data.shape[1] == 1:
        return improved_sheather_jones(data, weights)
    raise ValueError("ISJ bandwidth selection in DCTKDE is only available for one-dimensional data.")


def _normalize_axis_bounds(spec, axis: int) -> tuple:
    """Convert the bounds specification of one axis to a tuple (lo, hi), with None for open sides."""
    if spec is None:
        return (None, None)
    if isinstance(spec, str) or not isinstance(spec, (tuple, list, np.ndarray)) or len(spec) != 2:
        raise ValueError("Bounds for axis {} must be None or a pair (lo, hi).".format(axis))
    out = []
    for value in spec:
        if value is None:
            out.append(None)
        elif isinstance(value, numbers.Real) and not isinstance(value, bool) and np.isfinite(value):
            out.append(float(value))
        else:
            raise ValueError("Bounds for axis {} must be finite numbers or None.".format(axis))
    lo, hi = out
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError("Bounds for axis {} must satisfy lo < hi.".format(axis))
    return (lo, hi)


class DCTKDE(BaseKDE):
    r"""
    This class implements a DCT (discrete cosine transform) based computation
    of a Gaussian KDE with reflecting boundaries, in the spirit of the
    diffusion estimator of Botev, Grotowski and Kroese (2010). The data are
    binned on an equidistant grid, transformed with a DCT, smoothed by
    multiplication with the Gaussian kernel in the frequency domain and
    transformed back.

    The edges of the grid act as reflecting boundaries: probability mass that
    would leave the grid is reflected back into it. Supplying `bounds` places
    the edges of the grid on known support limits of the data, so that the
    estimate does not leak mass outside of them.

    Only the Gaussian kernel is available. The bandwidth is constant, but may
    differ between axes.

    Parameters
    ----------
    kernel : str
        Kernel function. Only ``'gaussian'`` is available.
    bw : float, str or array-like
        Bandwidth or bandwidth selection method. If a float is passed, it
        is the standard deviation of the kernel on every axis. If a sequence
        of length `dims` is passed, it holds one bandwidth per axis. If a
        string is passed, it is the bandwidth selection method, see
        cls._bw_methods.keys() for choices.
    bounds : None, tuple or sequence, optional
        Known support limits. For one dimension, a pair ``(lo, hi)`` where
        either side may be None (open). For several dimensions, a sequence of
        length `dims` of such pairs, or None for an unbounded axis. The
        default None means every axis is open.

    Examples
    --------
    >>> data = np.random.randn(2**8)
    >>> kde = DCTKDE(bw=0.5).fit(data)
    >>> isinstance(kde, DCTKDE)
    True
    >>> kde = DCTKDE(bw=0.5, bounds=(-5, None)).fit(data)

    References
    ----------
    - Botev, Z. I., J. F. Grotowski, and D. P. Kroese. Kernel Density
      Estimation via Diffusion. The Annals of Statistics 38, no. 5 (2010):
      2916-2957.
    - Wand, M. P., and M. C. Jones. Kernel Smoothing.
      London ; New York: Chapman and Hall/CRC, 1995.

    """

    _bw_methods = {**bw_selection._bw_methods, "ISJ": _dctkde_isj}

    def __init__(
        self,
        kernel: Union[str, Callable] = "gaussian",
        bw: Union[float, str, Sequence] = 1,
        bounds: Optional[Union[tuple, Sequence]] = None,
    ):
        if not (isinstance(kernel, str) and kernel.strip().lower() == "gaussian"):
            raise ValueError("DCTKDE only supports the 'gaussian' kernel.")
        self.bounds = bounds
        super().__init__(kernel, bw)

    def fit(self, data: np.ndarray, weights: Optional[np.ndarray] = None) -> "DCTKDE":
        """
        Fit the KDE to the data. This validates the data, the bounds and the
        bandwidth, and stores them. Computations are performed upon evaluation.

        Parameters
        ----------
        data: array-like
            The data points.
        weights: array-like
            One weight per data point. Must have same shape as the data.

        Returns
        -------
        self
            Returns the instance.

        Examples
        --------
        >>> data = [1, 3, 4, 7]
        >>> weights = [3, 4, 2, 1]
        >>> kde = DCTKDE(bw=0.5).fit(data, weights=None)
        >>> kde = DCTKDE(bw=0.5).fit(data, weights=weights)
        """
        # Reject all-zero weights before the parent normalizes them
        if weights is not None and not np.any(self._process_sequence(weights)):
            raise ValueError("Weights must not all be zero.")

        # Sets self.data, self.weights and self.bw
        super().fit(data, weights)
        dims = self.data.shape[1]

        self._bounds = self._normalize_bounds(self.bounds, dims)
        for axis, (lo, hi) in enumerate(self._bounds):
            column = self.data[:, axis]
            if lo is not None and column.min() < lo:
                raise ValueError("Data on axis {} lies below the lower bound.".format(axis))
            if hi is not None and column.max() > hi:
                raise ValueError("Data on axis {} lies above the upper bound.".format(axis))

        try:
            bw_vec = np.array(self.bw, dtype=float).ravel()
        except (TypeError, ValueError):
            raise ValueError("The bw must be a positive number or a sequence of positive numbers.")
        if bw_vec.size == 1:
            bw_vec = np.full(dims, bw_vec[0])
        elif bw_vec.size != dims:
            raise ValueError("The bw must be a scalar or have one entry per axis ({}).".format(dims))
        if not (np.all(np.isfinite(bw_vec)) and np.all(bw_vec > 0)):
            raise ValueError("The bw must be finite and positive.")
        self._bw_vec = bw_vec

        return self

    @staticmethod
    def _normalize_bounds(bounds, dims: int) -> list:
        """Return a list of `dims` tuples (lo, hi), with None for open sides."""
        if bounds is None:
            return [(None, None)] * dims
        if isinstance(bounds, str) or not isinstance(bounds, (tuple, list, np.ndarray)):
            raise ValueError("bounds must be None or a sequence.")
        if dims == 1:
            # Either a pair (lo, hi), or a list holding a single pair
            if len(bounds) == 1:
                return [_normalize_axis_bounds(bounds[0], 0)]
            return [_normalize_axis_bounds(bounds, 0)]
        if len(bounds) != dims:
            raise ValueError("bounds must have one entry per axis ({}).".format(dims))
        return [_normalize_axis_bounds(spec, axis) for axis, spec in enumerate(bounds)]

    def evaluate(self, grid_points: Optional[Union[np.ndarray, int, tuple]] = None) -> Union[np.ndarray, tuple]:
        """
        Evaluate the KDE on equidistant grid points. Not implemented yet.
        """
        super().evaluate(grid_points)
        raise NotImplementedError("DCTKDE.evaluate is not implemented yet.")


if __name__ == "__main__":
    import pytest

    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[".", "--doctest-modules", "-v", "--capture=sys"])
