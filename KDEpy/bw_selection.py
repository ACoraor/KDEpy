#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Functions for bandwidth selection.
"""

import warnings

import numpy as np
import scipy
from scipy import fftpack
from scipy.optimize import brentq

from KDEpy.binning import linear_binning
from KDEpy.utils import autogrid

# Choose the largest available float on the system
try:
    FLOAT = scipy.float128
except AttributeError:
    FLOAT = np.float64


def _fixed_point(t, N, I_sq, a2):
    r"""
    Compute the fixed point as described in the paper by Botev et al.

    .. math:

        t = \xi \gamma^{5}(t)

    Parameters
    ----------
    t : float
        Initial guess.
    N : int
        Number of data points.
    I_sq : array-like
        The numbers [1, 2, 9, 16, ...]
    a2 : array-like
        The DCT of the original data, divided by 2 and squared.

    Examples
    --------
    >>> # From the matlab code
    >>> ans = _fixed_point(0.01, 50, np.arange(1, 51), np.arange(1, 51))
    >>> assert np.allclose(ans, 0.0099076220293967618515)
    >>> # another
    >>> ans = _fixed_point(0.07, 25, np.arange(1, 11), np.arange(1, 11))
    >>> assert np.allclose(ans, 0.068342291525717486795)

    References
    ----------
     - Implementation by Daniel B. Smith, PhD, found at
       https://github.com/Daniel-B-Smith/KDE-for-SciPy/blob/master/kde.py
    """

    # This is important, as the powers might overflow if not done
    I_sq = np.asarray(I_sq, dtype=FLOAT)
    a2 = np.asarray(a2, dtype=FLOAT)

    # ell = 7 corresponds to the 5 steps recommended in the paper
    ell = 7

    # Fast evaluation of |f^l|^2 using the DCT, see Plancherel theorem
    f = (0.5) * np.pi ** (2 * ell) * np.sum(np.power(I_sq, ell) * a2 * np.exp(-I_sq * np.pi**2 * t))

    # Norm of a function, should never be negative
    if f <= 0:
        return -1
    for s in reversed(range(2, ell)):
        # This could also be formulated using the double factorial n!!,
        # but this is faster so and requires an import less

        # Step one: estimate t_s from |f^(s+1)|^2
        # odd_numbers_prod = np.product(np.arange(1, 2 * s + 1, 2, dtype=FLOAT))
        odd_numbers_prod = np.prod(np.arange(1, 2 * s + 1, 2, dtype=FLOAT))
        K0 = odd_numbers_prod / np.sqrt(2 * np.pi)
        const = (1 + (1 / 2) ** (s + 1 / 2)) / 3
        time = np.power((2 * const * K0 / (N * f)), (2.0 / (3.0 + 2.0 * s)))

        # Step two: estimate |f^s| from t_s
        f = (0.5) * np.pi ** (2 * s) * np.sum(np.power(I_sq, s) * a2 * np.exp(-I_sq * np.pi**2 * time))

    # This is the minimizer of the AMISE
    t_opt = np.power(2 * N * np.sqrt(np.pi) * f, -2.0 / 5)

    # Return the difference between the original t and the optimal value
    return t - t_opt


def _root(function, N, args):
    """
    Root finding algorithm. Based on MATLAB implementation by Botev et al.

    >>> # From the matlab code
    >>> ints = np.arange(1, 51)
    >>> ans = _root(_fixed_point, N=50, args=(50, ints, ints))
    >>> np.allclose(ans, 9.237610787616029e-05)
    True
    """
    # From the implementation by Botev, the original paper author
    # Rule of thumb of obtaining a feasible solution
    N = max(min(1050, N), 50)
    tol = 10e-12 + 0.01 * (N - 50) / 1000
    # While a solution is not found, increase the tolerance and try again
    found = 0
    while found == 0:
        try:
            # Other viable solvers include: [brentq, brenth, ridder, bisect]
            x, res = brentq(function, 0, tol, args=args, full_output=True, disp=False)
            if not res.converged or x <= 0:
                # Treat like a failed bracket: widen the interval and retry
                raise ValueError("brentq did not converge to a positive root")
            found = 1
        except ValueError:
            x = 0
            tol *= 2.0
            found = 0

        # If the tolerance grows too large, minimize the function
        if tol >= 1:
            raise ValueError("Root finding did not converge. Need more data.")

    if not x > 0:
        raise ValueError("Root finding failed to find positive solution.")
    return x


def improved_sheather_jones(data, weights=None):
    """
    The Improved Sheater Jones (ISJ) algorithm from the paper by Botev et al.
    This algorithm computes the optimal bandwidth for a gaussian kernel,
    and works very well for bimodal data (unlike other rules). The
    disadvantage of this algorithm is longer computation time, and the fact
    that this implementation does not always converge if very few data
    points are supplied.

    Understanding this algorithm is difficult, see:
    https://books.google.no/books?id=Trj9HQ7G8TUC&pg=PA328&lpg=PA328&dq=
    sheather+jones+why+use+dct&source=bl&ots=1ETdKd_6EF&sig=jZk4R515GB1xsn-
    VZVnjr-JfjSI&hl=en&sa=X&ved=2ahUKEwi1_czNncTcAhVGhqYKHaPiBtcQ6AEwA3oEC
    AcQAQ#v=onepage&q=sheather%20jones%20why%20use%20dct&f=false

    Parameters
    ----------
    data: array-like
        The data points. Data must have shape (obs, 1).
    weights: array-like, optional
        One weight per data point. Must have shape (obs,). If None is
        passed, uniform weights are used.

    Raises
    ------
    ValueError
        If the data is not one-dimensional, contains NaN or inf, has no
        observations (with positive weight), has zero range, or if the root
        finding does not converge (typical when there are very few distinct
        values, roughly fewer than 10). In those cases, use a numeric
        bandwidth or a rule of thumb such as 'silverman'.
    """
    obs, dims = data.shape
    if not dims == 1:
        raise ValueError("ISJ is only available for 1D data.")

    n = 2**10

    # weights <= 0 still affect calculations unless we remove them
    if weights is not None:
        data = data[weights > 0]
        weights = weights[weights > 0]

    if data.size == 0:
        raise ValueError("ISJ needs at least one observation (with positive weight, if weights are given).")
    if not np.all(np.isfinite(data)):
        raise ValueError("ISJ needs finite data (no NaN or inf).")
    data_range = np.ptp(data)
    if data_range == 0:
        raise ValueError("ISJ needs data with a nonzero range; use a numeric bw or 'silverman' instead.")
    if not np.isfinite(data_range):
        raise ValueError("The range of the data overflows; rescale the data before using ISJ.")

    # The bandwidth does not depend on the location of the data and scales
    # with its range. Mapping the data onto [0, 1] keeps the grid spacing well
    # above the floating point resolution for data with a large offset (e.g.
    # timestamps) or a tiny range; the bandwidth is scaled back at the end.
    data = (data - np.min(data)) / data_range

    # Pad the grid relative to the data range only. An absolute padding (in
    # data units) makes the grid too coarse for small-valued data, so the
    # selected bandwidth would not scale with the data.
    xmesh = autogrid(data, boundary_abs=0, num_points=n, boundary_rel=0.5)
    data = data.ravel()
    xmesh = xmesh.ravel()

    # Create an equidistant grid
    R = xmesh[-1] - xmesh[0]
    # dx = R / (n - 1)
    data = data.ravel()
    N = len(np.unique(data))

    # Use linear binning to bin the data on an equidistant grid, this is a
    # prerequisite for using the FFT (evenly spaced samples)
    initial_data = linear_binning(data.reshape(-1, 1), xmesh, weights)
    assert np.allclose(initial_data.sum(), 1)

    # Compute the type 2 Discrete Cosine Transform (DCT) of the data
    a = fftpack.dct(initial_data)

    # Compute the bandwidth
    # The definition of a2 used here and in `_fixed_point` correspond to
    # the one cited in this issue:
    # https://github.com/tommyod/KDEpy/issues/95
    I_sq = np.power(np.arange(1, n, dtype=FLOAT), 2)
    a2 = a[1:] ** 2

    # Solve for the optimal (in the AMISE sense) t
    t_star = _root(_fixed_point, N, args=(N, I_sq, a2))

    # The remainder of the algorithm computes the actual density
    # estimate, but this function is only used to compute the
    # bandwidth, since the bandwidth may be used for other kernels
    # apart from the Gaussian kernel

    # Smooth the initial data using the computed optimal t
    # Multiplication in frequency domain is convolution
    # integers = np.arange(n, dtype=float)
    # a_t = a * np.exp(-integers**2 * np.pi ** 2 * t_star / 2)

    # Diving by 2 done because of the implementation of fftpack.idct
    # density = fftpack.idct(a_t) / (2 * R)

    # Due to overflow, some values might be smaller than zero, correct it
    # density[density < 0] = 0.

    # map [0, 1] back to xmesh grid, then back to the units of the data
    bandwidth = np.sqrt(t_star) * R * data_range
    return bandwidth


def _isj2d_coefficients(data, weights, num_points=256, boundary_rel=0.25):
    """
    Cosine-series coefficients of the linearly binned 2D density, mapped to
    the unit square.

    The density on the unit square is approximated by
    f(u) = sum_{k1, k2} b[k1, k2] cos(pi k1 u1) cos(pi k2 u2).

    Parameters
    ----------
    data: array-like
        The data points, shape (obs, 2).
    weights: array-like or None
        One weight per data point, shape (obs,). Rows with weight <= 0 are
        dropped before the grid is built.
    num_points: int
        Grid points per axis.
    boundary_rel: float
        How far the grid extends past the data, relative to the data range.

    Returns
    -------
    b
        Coefficients, shape (num_points, num_points).
    spans
        Grid span per axis in data units, shape (2,).

    Examples
    --------
    >>> x = np.random.default_rng(0).standard_normal((50, 2))
    >>> b, spans = _isj2d_coefficients(x, None, num_points=64)
    >>> b.shape, spans.shape
    ((64, 64), (2,))
    >>> bool(np.isclose(b[0, 0], 1.0))  # the density integrates to one
    True
    """
    data = np.asarray(data, dtype=float)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        data = data[weights > 0]
        weights = weights[weights > 0]

    n = num_points
    grid = autogrid(data, boundary_abs=0, num_points=n, boundary_rel=boundary_rel)
    spans = grid.max(axis=0) - grid.min(axis=0)
    masses = linear_binning(data, grid, weights).reshape(n, n)

    # Density in unit coordinates: cell area is (1 / (n - 1))**2
    dens = masses * (n - 1) ** 2

    # DCT-I convention (as in DCTKDE): end nodes appear once in the even
    # extension, interior nodes twice, so double the first and last slices
    dens[[0, -1], :] *= 2
    dens[:, [0, -1]] *= 2
    c = fftpack.dct(fftpack.dct(dens, type=1, axis=0), type=1, axis=1)

    # Convert the unnormalized DCT-I output to cosine-series coefficients
    scale = np.full(n, 1.0 / (n - 1))
    scale[[0, -1]] = 1.0 / (2 * (n - 1))
    b = c * scale[:, None] * scale[None, :]
    return b, spans


def _psi_hat_2d(b, i, j, t):
    r"""
    Estimate the density functional

    .. math::

        \psi_{ij} = \int (\partial_1^i \partial_2^j f)^2 \, du

    on the unit square from cosine-series coefficients `b`, with each axis
    smoothed by a Gaussian of variance `t`; equivalently the eq. 53 double
    sum (Botev et al. 2010) with kernel variance `2 t`, in spectral form.

    Examples
    --------
    >>> b = np.zeros((4, 4))
    >>> b[0, 0], b[1, 0] = 1.0, 0.5
    >>> # Only k1 = 1 contributes for i = 1: w_1 * w_0 * 0.25 * pi**2
    >>> bool(np.isclose(_psi_hat_2d(b, 1, 0, 0.0), 0.125 * np.pi**2))
    True
    """
    n1, n2 = b.shape
    k1 = np.arange(n1, dtype=float)
    k2 = np.arange(n2, dtype=float)
    w1 = np.where(k1 == 0, 1.0, 0.5)
    w2 = np.where(k2 == 0, 1.0, 0.5)
    f1 = w1 * (np.pi * k1) ** (2 * i) * np.exp(-(np.pi**2) * k1**2 * t)
    f2 = w2 * (np.pi * k2) ** (2 * j) * np.exp(-(np.pi**2) * k2**2 * t)
    return float(np.sum(f1[:, None] * f2[None, :] * b**2))


def _diagonal_bandwidths_2d(psi20, psi02, psi11, N):
    """
    Squared bandwidths (t1, t2) minimizing the AMISE of a 2D Gaussian KDE
    with a diagonal bandwidth matrix diag(t1, t2), given the functionals
    psi20, psi02, psi11 (Botev et al. 2010 Appendix E, Wand and Jones p. 111).

    Examples
    --------
    >>> t1, t2 = _diagonal_bandwidths_2d(1.0, 1.0, 0.0, 100)
    >>> bool(np.isclose(t1, t2))
    True
    """
    root = np.sqrt(psi20 * psi02)
    t1 = (psi02**0.75 / (4 * np.pi * N * psi20**0.75 * (psi11 + root))) ** (1 / 3)
    t2 = (psi20**0.75 / (4 * np.pi * N * psi02**0.75 * (psi11 + root))) ** (1 / 3)
    return t1, t2


def _q_2d(j):
    """The constant q(j) of Botev et al. (2010) eq. 54: (-1)**j (2j - 1)!! / sqrt(2 pi)."""
    return (-1) ** j * np.prod(np.arange(1, 2 * j, 2, dtype=float)) / np.sqrt(2 * np.pi)


def _stage_bandwidth_2d(i, j, N, psi_a, psi_b):
    r"""
    Squared pilot bandwidth for estimating psi_{i,j}, Botev et al. (2010)
    eq. 57, with `psi_a` = psi_{i+1,j} and `psi_b` = psi_{i,j+1}:

    .. math::

        t_{ij} = \left( \frac{1 + 2^{-i-j-1}}{3}
                 \frac{2 |q(i) q(j)|}{N (\psi_{i+1,j} + \psi_{i,j+1})}
                 \right)^{1 / (2 + i + j)}

    The paper prints -2 q(i) q(j), which is negative whenever i + j is even
    because its psi are nonnegative. Equating the bias terms of the
    estimators in eq. 54 and eq. 55 with opposite signs gives the magnitude
    form used here.

    Examples
    --------
    >>> # i = j = 0: q(0)**2 = 1 / (2 pi), constant (1 + 1/2) / 3 = 1/2
    >>> t = _stage_bandwidth_2d(0, 0, 100, 1.0, 1.0)
    >>> bool(np.isclose(t, (0.5 * 2 / (2 * np.pi) / 200) ** 0.5))
    True
    """
    const = (1 + 2.0 ** (-i - j - 1)) / 3
    return (const * 2 * abs(_q_2d(i) * _q_2d(j)) / (N * (psi_a + psi_b))) ** (1 / (2 + i + j))


def _gamma_2d(t, N, b, k=5):
    """
    The function gamma(t) of Botev et al. (2010) Appendix E, steps 1-5.

    All psi with i + j = k are estimated at squared bandwidth `t` (unit
    coordinates), then eq. 57 steps down one order at a time to i + j = 2.

    Returns
    -------
    gamma_t, psi20, psi02, psi11
        gamma(t) = (2 pi N (psi02 + psi20 + 2 psi11))**(-1/3), and the final
        i + j = 2 estimates from inside the recursion.

    Examples
    --------
    >>> b, _ = _isj2d_coefficients(np.random.default_rng(0).standard_normal((200, 2)), None, num_points=64)
    >>> gamma_t, psi20, psi02, psi11 = _gamma_2d(1e-3, 200, b)
    >>> bool(gamma_t > 0 and min(psi20, psi02, psi11) > 0)
    True
    """
    psi = {(i, k - i): _psi_hat_2d(b, i, k - i, t) for i in range(k + 1)}
    for order in range(k - 1, 1, -1):
        psi = {
            (i, order - i): _psi_hat_2d(
                b,
                i,
                order - i,
                _stage_bandwidth_2d(i, order - i, N, psi[(i + 1, order - i)], psi[(i, order - i + 1)]),
            )
            for i in range(order + 1)
        }
    psi20, psi02, psi11 = psi[(2, 0)], psi[(0, 2)], psi[(1, 1)]
    # NumPy scalar, so that a zero sum gives inf (not ZeroDivisionError) and
    # the root search treats it like any other failed bracket
    gamma_t = np.float64(2 * np.pi * N * (psi02 + psi20 + 2 * psi11)) ** (-1 / 3)
    return gamma_t, psi20, psi02, psi11


def _fixed_point_2d(t, N, b, k):
    """
    The 2D fixed-point equation t - gamma(t) of Botev et al. (2010) Appendix E.

    Examples
    --------
    >>> b, _ = _isj2d_coefficients(np.random.default_rng(0).standard_normal((200, 2)), None, num_points=64)
    >>> bool(_fixed_point_2d(0.0, 200, b, 5) < 0)
    True
    """
    return t - _gamma_2d(t, N, b, k)[0]


def _isj_2d_from_coefficients(b, spans, N, k=5):
    """
    Solve t = gamma(t), then apply the closed-form diagonal step of Botev et
    al. (2010) Appendix E to the final i + j = 2 functionals.

    The fixed point of gamma is not guaranteed to be unique; this returns
    the root found by `_root`'s widening bracket search, and with several
    roots, which one is returned is not guaranteed. The selected bandwidth
    increases slightly with `k` and stabilizes for k >= 5. If no root is
    found, a ValueError is raised.

    Parameters
    ----------
    b: np.ndarray
        Cosine-series coefficients from `_isj2d_coefficients`.
    spans: np.ndarray
        Grid span per axis in data units, shape (2,).
    N: int
        Effective number of data points.
    k: int
        Highest order i + j of the recursion (k >= 3).

    Returns
    -------
    np.ndarray
        Bandwidths (standard deviations) per axis in data units, shape (2,).

    Examples
    --------
    >>> x = np.random.default_rng(0).standard_normal((500, 2))
    >>> b, spans = _isj2d_coefficients(x, None)
    >>> h = _isj_2d_from_coefficients(b, spans, 500)
    >>> h.shape, bool(np.all(h > 0))
    ((2,), True)
    """
    # On degenerate data (e.g. too few points, or points on a lattice) the
    # fixed-point function divides by zero or overflows while the bracket is
    # widened; the root search then fails with a ValueError, so these
    # floating-point warnings are only noise
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t_star = _root(_fixed_point_2d, N, args=(N, b, k))
        _, psi20, psi02, psi11 = _gamma_2d(t_star, N, b, k)
    t1, t2 = _diagonal_bandwidths_2d(psi20, psi02, psi11, N)
    return np.sqrt([t1, t2]) * np.asarray(spans, dtype=float)


def improved_sheather_jones_2d(data, weights=None):
    """
    Two-dimensional Improved Sheather Jones bandwidth selection with a
    diagonal bandwidth matrix, from Botev et al. (2010) Appendix E: an
    isotropic fixed point t = gamma(t), followed by a closed-form diagonal
    step.

    Parameters
    ----------
    data: array-like
        The data points, shape (obs, 2).
    weights: array-like, optional
        One weight per data point, shape (obs,). Rows with weight <= 0 are
        ignored. Weights act like resampling: the effective number of points
        is the number of distinct rows with positive weight.

    Returns
    -------
    np.ndarray
        Bandwidths (standard deviations) per axis in data units, shape (2,).

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(0, [1.0, 3.0], size=(1000, 2))
    >>> h = improved_sheather_jones_2d(x)
    >>> bool(h[1] > h[0] > 0)
    True
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError("improved_sheather_jones_2d requires 2D data of shape (obs, 2).")

    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        data = data[weights > 0]
        weights = weights[weights > 0]

    N = len(np.unique(data, axis=0))
    if N < 2:
        raise ValueError("2D ISJ needs at least 2 distinct data points with positive weight.")
    if np.any(np.ptp(data, axis=0) == 0):
        raise ValueError("2D ISJ needs a nonzero data range on every axis.")

    b, spans = _isj2d_coefficients(data, weights)
    return _isj_2d_from_coefficients(b, spans, N)


def isj_marginal(data, weights=None):
    """
    Marginal Improved Sheather Jones bandwidth selection: the one-dimensional
    ISJ of Botev et al. (2010), applied to every column separately. This
    works for any number of dimensions.

    Parameters
    ----------
    data: array-like
        The data points, shape (obs, dims).
    weights: array-like, optional
        One weight per data point, shape (obs,).

    Returns
    -------
    np.ndarray
        Bandwidths (standard deviations) per axis in data units, shape (dims,).

    Examples
    --------
    >>> x = np.random.default_rng(0).normal(0, [1.0, 3.0, 2.0], size=(1000, 3))
    >>> isj_marginal(x).shape
    (3,)
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("isj_marginal requires data of shape (obs, dims).")
    used = data if weights is None else data[np.asarray(weights).ravel() > 0]
    for axis, data_range in enumerate(np.ptp(used, axis=0)):
        if data_range == 0:
            raise ValueError("isj_marginal needs a nonzero data range on every axis; axis {} is constant.".format(axis))
    return np.array([improved_sheather_jones(data[:, [i]], weights) for i in range(data.shape[1])])


def scotts_rule(data, weights=None):
    """
    Scotts rule.

    Scott (1992, page 152)
    Scott, D.W. (1992) Multivariate Density Estimation. Theory, Practice and
    Visualization. New York: Wiley.

    Examples
    --------
    >>> data = np.arange(9).reshape(-1, 1)
    >>> ans = scotts_rule(data)
    >>> assert np.allclose(ans, 1.76474568962182)
    """
    if not len(data.shape) == 2:
        raise ValueError("Data must be of shape (obs, dims).")

    if weights is not None:
        warnings.warn("Scott's rule currently ignores all weights")

    obs, dims = data.shape
    if not dims == 1:
        raise ValueError("Scotts rule is only available for 1D data.")
    sigma = np.std(data, ddof=1)
    # scipy.norm.ppf(.75) - scipy.norm.ppf(.25) -> 1.3489795003921634
    IQR = (np.percentile(data, q=75) - np.percentile(data, q=25)) / 1.3489795003921634

    sigma = min(sigma, IQR)
    return sigma * np.power(obs, -1.0 / (dims + 4))


def silvermans_rule(data, weights=None):
    """
    Returns optimal smoothing (standard deviation) if the data is close to
    normal.

    TODO: Extend to multidimensional:
        https://docs.scipy.org/doc/scipy-0.13.0/reference/generated/scipy.
        stats.gaussian_kde.html#r216

    Examples
    --------
    >>> data = np.arange(9).reshape(-1, 1)
    >>> ans = silvermans_rule(data)
    >>> assert np.allclose(ans, 1.8692607078355594)
    """
    if not len(data.shape) == 2:
        raise ValueError("Data must be of shape (obs, dims).")
    obs, dims = data.shape
    if not dims == 1:
        raise ValueError("Silverman's rule is only available for 1D data.")

    if weights is not None:
        warnings.warn("Silverman's rule currently ignores all weights")

    if obs == 1:
        return 1
    if obs < 1:
        raise ValueError("Data must be of length > 0.")

    sigma = np.std(data, ddof=1)
    # scipy.stats.norm.ppf(.75) - scipy.stats.norm.ppf(.25) -> 1.3489795003921634
    IQR = (np.percentile(data, q=75) - np.percentile(data, q=25)) / 1.3489795003921634

    sigma = min(sigma, IQR)

    # The logic below is not related to silverman's rule, but if the data is constant
    # it's nice to return a value instead of getting an error. A warning will be raised.
    if sigma > 0:
        return sigma * (obs * 3 / 4.0) ** (-1 / 5)
    else:
        # stats.norm.ppf(.99) - stats.norm.ppf(.01) = 4.6526957480816815
        IQR = (np.percentile(data, q=99) - np.percentile(data, q=1)) / 4.6526957480816815
        if IQR > 0:
            bw = IQR * (obs * 3 / 4.0) ** (-1 / 5)
            warnings.warn("Silverman's rule failed. Too many idential values. \
Setting bw = {}".format(bw))
            return bw

        # Here, all values are basically constant
        warnings.warn("Silverman's rule failed. Too many idential values. Setting bw = 1.0")
        return 1.0


_bw_methods = {
    "silverman": silvermans_rule,
    "scott": scotts_rule,
    "ISJ": improved_sheather_jones,
}
