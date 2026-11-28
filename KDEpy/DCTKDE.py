#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module for the DCTKDE.
"""

import numbers
from typing import Optional, Sequence, Union

import numpy as np
from scipy import fftpack

from KDEpy import bw_selection
from KDEpy.BaseKDE import BaseKDE
from KDEpy.binning import linear_binning
from KDEpy.bw_selection import improved_sheather_jones, improved_sheather_jones_2d, isj_marginal
from KDEpy.utils import cartesian

# noinspection PyProtectedMember, PyUnresolvedReferences
from KDEpy._cutils import grid_is_sorted

# On every axis the automatic grid extends at least this many bandwidths of
# that axis beyond the data, so that reflection at the edges of the grid has a
# negligible effect on the estimate
_AUTOGRID_BW_MULTIPLE = 8

# On every axis the automatic grid also extends at least this fraction of the
# data range of that axis beyond the data (as in ``KDEpy.utils.autogrid``)
_AUTOGRID_RANGE_FRACTION = 0.05

# The sampled Gaussian is truncated this many standard deviations from zero.
# exp(-0.5 * 40**2) = exp(-800) underflows to 0 in double precision, so the
# truncation has no numerical effect
_GAUSSIAN_TRUNCATION = 40

# When the bandwidth is at least this many periods 2 (n - 1) dx of the folded
# kernel, the damping factors for k >= 1 are below 1e-34 and the damping is
# returned as [1, 0, ..., 0] (see _sampled_gaussian_damping)
_FLAT_KERNEL_PERIODS = 2


def _sampled_gaussian_damping(n: int, dx: float, h: float) -> np.ndarray:
    """
    Damping factors that smooth one axis of a DCT-I transformed grid with a
    sampled Gaussian kernel and reflecting edges.

    The Gaussian pdf with standard deviation `h` is sampled at the offsets
    ``j * dx``. Every sample is folded onto ``j = 0, ..., n - 1`` with period
    ``2 (n - 1)`` (the method of images), so that a kernel wider than the
    grid reflects repeatedly at both edges. The DCT-I of the folded samples,
    divided by its k = 0 entry, gives the factors. Multiplying the DCT-I of
    the data by them convolves the data with the normalized sampled kernel.

    Parameters
    ----------
    n: int
        Number of grid points on the axis, at least 2.
    dx: float
        Grid spacing.
    h: float
        Bandwidth (standard deviation of the Gaussian).

    Returns
    -------
    damping
        Array of length `n`, with ``damping[0] == 1``.

    Examples
    --------
    >>> damping = _sampled_gaussian_damping(5, 1.0, 1.0)
    >>> damping.shape
    (5,)
    >>> float(damping[0])
    1.0
    """
    period = 2 * (n - 1)

    # Bound the work for kernels much wider than the grid. By Poisson
    # summation, the DFT (over one period P = 2 (n - 1)) of the folded samples
    # is sum_l exp(-2 pi^2 s^2 (k / P + l)^2) with s = h / dx. For
    # 1 <= k <= n - 1 we have |k / P + l| >= 1 / P, so with s >= 2 P every
    # factor for k >= 1 is at most about exp(-8 pi^2) ~ 5e-35 relative to the
    # k = 0 factor: zero to machine precision. When this shortcut is not taken,
    # the fold loop below runs at most 2 * (2 * 40 + 1) + 1 = 163 times.
    if h >= _FLAT_KERNEL_PERIODS * period * dx:
        damping = np.zeros(n)
        damping[0] = 1.0
        return damping

    # Number of whole periods needed on each side to cover the truncated kernel
    num_periods = int(np.ceil(_GAUSSIAN_TRUNCATION * h / (dx * period))) + 1
    offsets = np.arange(period, dtype=float)
    folded = np.zeros(period)
    for q in range(-num_periods, num_periods + 1):
        z = (offsets + q * period) * dx / h
        folded += np.exp(-0.5 * z * z)
    # The folded sequence is even and periodic; its first n entries define it
    damping = fftpack.dct(folded[:n], type=1)
    return damping / damping[0]


def _neumann_gaussian_smooth(masses: np.ndarray, dx: np.ndarray, bw: np.ndarray) -> np.ndarray:
    """
    Smooth binned masses with a product Gaussian kernel and reflecting
    (Neumann) edges, using the DCT-I.

    Parameters
    ----------
    masses: array-like
        Masses at the nodes of an equidistant grid, shaped like the grid and
        summing to 1.
    dx: array-like
        Grid spacing on every axis.
    bw: array-like
        Bandwidth on every axis.

    Returns
    -------
    density
        The density at the nodes, with the same shape as `masses`. Its
        trapezoid-rule integral equals the total mass.

    Examples
    --------
    >>> masses = np.zeros(65)
    >>> masses[32] = 1.0
    >>> y = _neumann_gaussian_smooth(masses, np.array([0.25]), np.array([1.0]))
    >>> trapezoid = 0.25 * (np.sum(y) - 0.5 * (y[0] + y[-1]))
    >>> bool(np.isclose(trapezoid, 1.0))
    True
    """
    dens = np.array(masses, dtype=float) / np.prod(dx)
    shape = dens.shape

    # End nodes appear once in the even extension, interior nodes twice
    for axis in range(dens.ndim):
        index = [slice(None)] * dens.ndim
        index[axis] = [0, shape[axis] - 1]
        dens[tuple(index)] *= 2

    for axis in range(dens.ndim):
        dens = fftpack.dct(dens, type=1, axis=axis)

    for axis in range(dens.ndim):
        damping = _sampled_gaussian_damping(shape[axis], dx[axis], bw[axis])
        broadcast_shape = [1] * dens.ndim
        broadcast_shape[axis] = shape[axis]
        dens *= damping.reshape(broadcast_shape)

    for axis in range(dens.ndim):
        dens = fftpack.dct(dens, type=1, axis=axis) / (2 * (shape[axis] - 1))

    return dens


def _dctkde_isj(data: np.ndarray, weights: Optional[np.ndarray] = None) -> Union[float, np.ndarray]:
    """
    Improved Sheather Jones bandwidth selection for the DCTKDE.

    In one dimension this delegates to ``improved_sheather_jones``, in two
    dimensions to ``improved_sheather_jones_2d`` (one bandwidth per axis).
    Higher dimensions are not supported.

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
    if data.ndim == 2 and data.shape[1] == 2:
        return improved_sheather_jones_2d(data, weights)
    raise ValueError(
        "ISJ bandwidth selection in DCTKDE is only available for one- and two-dimensional data. "
        'For more dimensions use bw="ISJ-marginal".'
    )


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


def _apply_bounds_to_grid(grid_points: np.ndarray, bounds: list) -> np.ndarray:
    """
    Move the edges of an equidistant grid onto known support limits.

    Every bounded axis is rebuilt as ``linspace(lo, hi, n)`` with the same
    number of points `n`. A side that is None keeps the current minimum or
    maximum of the axis. A bound of 0 is a real bound.

    Parameters
    ----------
    grid_points: array-like
        Grid of shape (obs, dims), the sorted cartesian product of its axes.
    bounds: list
        One pair (lo, hi) per axis, with None for open sides.

    Returns
    -------
    grid
        Grid of shape (obs, dims) in the order of ``cartesian``.

    Examples
    --------
    >>> grid = np.linspace(0.2, 0.8, 4).reshape(-1, 1)
    >>> _apply_bounds_to_grid(grid, [(0, 1)]).ravel().round(3).tolist()
    [0.0, 0.333, 0.667, 1.0]
    """
    grid_points = np.asarray(grid_points, dtype=float)
    axes = []
    for i, (lo, hi) in enumerate(bounds):
        coords = np.unique(grid_points[:, i])
        lo = coords[0] if lo is None else lo
        hi = coords[-1] if hi is None else hi
        axes.append(np.linspace(lo, hi, len(coords)))
    return cartesian(axes)


class DCTKDE(BaseKDE):
    r"""
    This class implements a DCT (discrete cosine transform) based computation
    of a Gaussian KDE with reflecting boundaries, in the spirit of the
    diffusion estimator of Botev, Grotowski and Kroese (2010). The data are
    binned on an equidistant grid, transformed with a DCT, smoothed by
    multiplication with the Gaussian kernel in the frequency domain and
    transformed back.

    The edges of the grid always act as reflecting boundaries: probability
    mass that would leave the grid is reflected back into it. With
    ``bounds=None`` the automatic grid extends beyond the data on every axis
    by 8 bandwidths of that axis (or 5% of the data range of that axis, if
    larger), so that this reflection is negligible. Supplying `bounds` places
    the edges of the grid exactly on known support limits of the data, so that
    reflection implements the boundary and the estimate does not leak mass
    outside of them. When evaluating on your own grid, each bounded axis must
    start and end at its bounds.

    Automatic grids follow KDEpy's convention of about 1024 points in total
    (for example 1024 points in 1D, 32 x 32 in 2D and 10 x 10 x 10 in 3D).
    Pass a tuple with the number of points per axis for finer grids. With a
    bound far from the data, the automatic grid spans from the bound to the
    data, so its resolution is spread over that whole range.

    Only the Gaussian kernel is available; other kernels raise a ValueError.
    The bandwidth is constant, but may differ between axes.

    Parameters
    ----------
    kernel : str
        Kernel function. Only ``'gaussian'`` is available.
    bw : float, str or array-like
        Bandwidth or bandwidth selection method. If a float is passed, it
        is the standard deviation of the kernel on every axis. If a sequence
        of length `dims` is passed, it holds one bandwidth per axis. If a
        string is passed, it is the bandwidth selection method, see
        cls._bw_methods.keys() for choices. ``'ISJ'`` handles 1D and 2D data;
        ``'ISJ-marginal'`` applies 1D ISJ per axis and works in any dimension.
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
    >>> # Evaluate on an automatic grid, or on a supplied equidistant grid
    >>> x, y = DCTKDE(bw=0.5).fit(data).evaluate(2**10)
    >>> y = DCTKDE(bw=[0.5, 1.0]).fit(np.random.randn(2**8, 2)).evaluate((64, 64))[1]
    >>> y = DCTKDE(bw=0.5).fit(data).evaluate(np.linspace(-10, 10, num=2**10))

    References
    ----------
    - Botev, Z. I., J. F. Grotowski, and D. P. Kroese. Kernel Density
      Estimation via Diffusion. The Annals of Statistics 38, no. 5 (2010):
      2916-2957.
    - Wand, M. P., and M. C. Jones. Kernel Smoothing.
      London ; New York: Chapman and Hall/CRC, 1995.

    """

    _bw_methods = {**bw_selection._bw_methods, "ISJ": _dctkde_isj, "ISJ-marginal": isj_marginal}

    def __init__(
        self,
        kernel: str = "gaussian",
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
        Evaluate on an equidistant grid. The edges of the grid act as
        reflecting boundaries.

        Parameters
        ----------
        grid_points: array-like, int, tuple or None
            A grid (mesh) to evaluate on. High dimensional grids must have
            shape (obs, dims) and be the sorted cartesian product of
            equidistant axes. If an integer is passed, it's the number of grid
            points on an equidistant grid. If a tuple is passed, it's the
            number of grid points in each dimension. If None, a grid will be
            automatically created.

        Returns
        -------
        y: array-like
            If a grid is supplied, `y` is returned. If no grid is supplied,
            a tuple (`x`, `y`) is returned.

        Examples
        --------
        >>> kde = DCTKDE(bw=1).fit([1, 3, 4, 7])
        >>> x, y = kde.evaluate()  # (1) Auto grid
        >>> x, y = kde.evaluate(256)  # (2) Auto grid with 256 points
        >>> x_grid = np.linspace(-10, 25, num=2**10)  # (3) Custom equidistant grid
        >>> y = kde.evaluate(x_grid)  # Only y is returned
        """
        # Sets self.grid_points and self._user_supplied_grid
        super().evaluate(grid_points)
        dims = self.grid_points.shape[1]
        if dims != self.data.shape[1]:
            raise ValueError(
                "The grid has {} columns, but the data has {} dimensions.".format(dims, self.data.shape[1])
            )

        if not self._user_supplied_grid:
            # Rebuild the automatic grid with per-axis padding, so that
            # reflection at the edges of the grid is negligible on every axis
            num_points = [len(np.unique(self.grid_points[:, i])) for i in range(dims)]
            minimums, maximums = self.data.min(axis=0), self.data.max(axis=0)
            pads = np.maximum(_AUTOGRID_RANGE_FRACTION * (maximums - minimums), _AUTOGRID_BW_MULTIPLE * self._bw_vec)
            self.grid_points = cartesian(
                [np.linspace(lo - pad, hi + pad, num) for lo, hi, pad, num in zip(minimums, maximums, pads, num_points)]
            )
            # Bounded sides sit exactly at the bound, open sides keep their padding
            self.grid_points = _apply_bounds_to_grid(self.grid_points, self._bounds)
        else:
            for i, (lo, hi) in enumerate(self._bounds):
                column = self.grid_points[:, i]
                if lo is not None and not np.isclose(column.min(), lo):
                    raise ValueError("The grid on axis {} must start at the lower bound.".format(i))
                if hi is not None and not np.isclose(column.max(), hi):
                    raise ValueError("The grid on axis {} must end at the upper bound.".format(i))

        if not grid_is_sorted(self.grid_points):
            raise ValueError("The grid must be sorted.")

        # The grid must be the cartesian product of equidistant axes
        axes = [np.unique(self.grid_points[:, i]) for i in range(dims)]
        grid_shape = tuple(len(coords) for coords in axes)
        if min(grid_shape) < 2:
            raise ValueError("The grid must have at least two points on every axis.")
        if len(self.grid_points) != np.prod(grid_shape) or not np.array_equal(self.grid_points, cartesian(axes)):
            raise ValueError("The grid must be the cartesian product of its axes.")
        dx = np.array([(coords[-1] - coords[0]) / (len(coords) - 1) for coords in axes])
        for coords, step in zip(axes, dx):
            if not np.allclose(np.diff(coords), step, rtol=1e-5, atol=0):
                raise ValueError("The grid must be equidistant.")

        # Every data point must be inside the grid (N-D linear binning wraps around)
        min_grid = np.array([coords[0] for coords in axes])
        max_grid = np.array([coords[-1] for coords in axes])
        if not ((min_grid <= self.data.min(axis=0)).all() and (max_grid >= self.data.max(axis=0)).all()):
            raise ValueError("Every data point must be inside of the grid.")

        masses = linear_binning(self.data, grid_points=self.grid_points, weights=self.weights)
        masses = np.asarray(masses, dtype=float).reshape(grid_shape)
        dens = _neumann_gaussian_smooth(masses, dx, self._bw_vec)

        # Clamp round-off negatives
        dens = np.maximum(dens, 0.0)
        return self._evalate_return_logic(dens.ravel(), self.grid_points)


if __name__ == "__main__":
    import pytest

    # --durations=10  <- May be used to show potentially slow tests
    pytest.main(args=[".", "--doctest-modules", "-v", "--capture=sys"])
