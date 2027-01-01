"""Robust statistics helpers used by HISPEC DRP primitives.

Biweight estimators, weighted moments, outlier-resistant summary stats, and
posterior mode / uncertainty extraction.
"""

from numba import njit
import numpy as np
from scipy.interpolate import interp1d


__all__ = [
    "biweight_location",
    "biweight_midvariance",
    "get_err_from_posterior",
    "get_noiseless_errors",
    "mad",
    "robust_stats",
    "weighted_mean",
    "weighted_quantile",
    "weighted_stddev",
]

from .array_utils import all_sc


def get_noiseless_errors(
    err: np.ndarray,
    value: float,
    valid: np.ndarray | None = None,
    noiseless: bool | None = None,
) -> tuple[np.ndarray, bool]:
    """
    Returns the errors a primitive should use, and whether the input is noiseless.

    Noiseless (infinite SNR) data, such as noiseless simulations, have every valid
    error equal to zero. For those, this returns an array of the same shape filled
    with ``value``, so that the primitive weights every pixel equally and its sigma
    clipping uses a threshold of the size ``value``. The primitive should then set
    its output errors to zero. For other data, the errors are returned unchanged.

    Parameters
    ----------
    err : np.ndarray
        The input errors.
    value : float
        The error to use in place of zero. Pick one of the size of the primitive's
        real noise in the units of ``err``.
    valid : np.ndarray or None, optional
        A boolean mask of the same shape as ``err`` that is True for the pixels to
        check, such as those with finite data and no ``DO_NOT_USE`` flag. Real data
        can have zero errors on bad pixels, so leaving them out keeps this from
        raising. Errors that are not finite are never checked. If None, every
        finite error is checked. Default is None.
    noiseless : bool or None, optional
        Whether the data are known to be noiseless, usually ``meta.noiseless`` of the
        input model. If True or False, the errors are not checked. If None, the
        errors decide. Default is None.

    Returns
    -------
    err_used : np.ndarray
        The errors to use: ``err`` itself, or an array filled with ``value``.
    noiseless : bool
        True if every valid error is zero.

    Raises
    ------
    ValueError
        If some valid errors are zero and others are not.
    """
    err = np.asarray(err)
    if noiseless is not None:
        if noiseless:
            return np.full(err.shape, value, dtype=err.dtype), True
        return err, False
    check = np.isfinite(err)
    if valid is not None:
        check &= np.asarray(valid, dtype=bool)
    Nzero = np.count_nonzero(check & (err == 0))
    if Nzero == 0:
        return err, False
    Ncheck = np.count_nonzero(check)
    if Nzero != Ncheck:
        raise ValueError(
            f"{Nzero} of {Ncheck} valid errors are zero. "
            "The errors must be all zero (noiseless data) or none zero.",
        )
    return np.full(err.shape, value, dtype=err.dtype), True


def robust_stats(
    x: np.ndarray,
    w: np.ndarray | None = None,
    n_sigma: float = 4.0,
    maxiters: int = 100,
) -> tuple[float, float]:
    """
    Compute robust mean and standard deviation using iterative outlier rejection
    based on biweight location and midvariance. Final mean and standard deviation
    are computed using the remaining good data points based on the weighted mean
    and weighted standard deviation.

    Args:
        x (np.ndarray): Input array of values.
        w (np.ndarray, optional): Weights for each value. If None, uniform weights are used.
        n_sigma (float, optional): Sigma threshold for outlier rejection. Defaults to 4.0.
        maxiters (int, optional): Maximum iterations for convergence. Defaults to 100.

    Returns:
        float: Robust weighted mean.
        float: Robust weighted standard deviation.
    """
    if w is None:
        w = np.ones_like(x)

    good = np.isfinite(x) & (w > 0)
    last_good = good.copy()

    for _ in range(maxiters):
        x_good = x[good]
        w_good = w[good]

        if x_good.size == 0:
            return np.nan, np.nan, good
        if x_good.size == 1:
            return x_good[0], 0.0, good

        mu = biweight_location(x_good)
        sig = np.sqrt(biweight_midvariance(x_good, M=mu))

        if sig == 0 or not np.isfinite(sig):
            return mu, sig, good

        # Outlier rejection
        good = np.abs(x - mu) < n_sigma * sig
        good &= np.isfinite(x) & (w > 0)

        if all_sc(good == last_good):
            break
        last_good = good.copy()

    x_good = x[good]
    w_good = w[good]
    w_sum = np.sum(w_good)

    if x_good.size < 2 or w_sum == 0:
        return np.nan, np.nan, good
    mu_final = weighted_mean(x_good, w_good)
    sig_final = weighted_stddev(x_good, w_good, mu=mu_final)

    return mu_final, sig_final, good


@njit(nogil=True)
def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    """
    Calculate the weighted mean of an array.

    Parameters
    ----------
    x : np.ndarray
        Array of values.
    w : np.ndarray
        Array of weights.

    Returns
    -------
    float
        Weighted mean.
    """
    w_sum = np.sum(w)
    if w_sum == 0:
        return np.nan
    w = w / w_sum
    return np.sum(x * w)


@njit(nogil=True)
def weighted_stddev(x: np.ndarray, w: np.ndarray, mu: float | None = None):
    """
    Calculate the weighted standard deviation of an array.

    Parameters
    ----------
    x : np.ndarray
        Array of values.
    w : np.ndarray
        Array of weights.
    mu : float | None, optional
        Pre-computed weighted mean. If None, it will be calculated from x and w.

    Returns
    -------
    float
        Weighted standard deviation or NaN if no valid data.
    """
    w_sum = np.sum(w)
    if w_sum == 0:
        return np.nan
    w = w / w_sum
    if mu is None:
        mu = np.sum(x * w) / w_sum
    dev = x - mu
    bias_estimator = 1.0 - np.nansum(w**2)
    var = np.nansum(dev**2 * w) / bias_estimator
    return np.sqrt(var)


@njit(nogil=True)
def biweight_location(
    x: np.ndarray,
    M: float | None = None,
    c: float = 6.0,
) -> float:
    """
    Calculate the biweight location of an array.

    Args:
        x (np.ndarray): Array of values.
        c (float): Tuning constant for biweight estimator (default=9.0). See astropy documentation for details.
        M (float | None): Initial guess of the location. If None, it will be calculated as the median location of x.
    """

    # Flatten
    x = x.ravel()

    # Median value
    if M is None:
        M = np.nanmedian(x)

    # MAD
    mad_val = mad(x, M)
    if mad_val == 0.0 or not np.isfinite(mad_val):
        return M

    # Center the data
    n = x.size
    result_num = 0
    result_den = 0
    for i in range(n):
        u = (x[i] - M) / (c * mad_val)
        if np.abs(u) < 1:
            w = (1 - u**2) ** 2
            result_num += (x[i] - M) * w
            result_den += w

    if result_den == 0:
        return M

    return M + result_num / result_den


@njit(nogil=True)
def biweight_midvariance(
    x: np.ndarray,
    M: float | None = None,
    c: float = 9.0,
) -> float:
    """
    Calculate the biweight midvariance of an array.

    See https://docs.astropy.org/en/latest/api/astropy.stats.biweight_midvariance.html for details.

    Parameters
    ----------
    x : np.ndarray
        Array of values.
    c : float
        Tuning constant for biweight estimator (default=9.0). See astropy documentation for details.
    M : float | None
        Initial guess of the location. If None, it will be calculated as the median location of x.
    """

    # Flatten
    x = x.ravel()

    # Median value
    if M is None:
        M = np.nanmedian(x)

    # Center the data
    d = x - M
    mad_val = mad(x, M=M)

    if mad_val == 0.0 or not np.isfinite(mad_val):
        return mad_val

    u = d / (c * mad_val)
    u2 = u * u

    good = np.where((np.abs(u) < 1.0) & np.isfinite(u))[0]
    n_good = len(good)

    f1 = 0
    f2 = 0
    for i in range(n_good):
        ii = good[i]
        t = 1 - u2[ii]
        f1 += d[ii] * d[ii] * t**4
        f2 += t * (1.0 - 5.0 * u2[ii])
    return n_good * f1 / (f2 * f2)


@njit(nogil=True)
def mad(x: np.ndarray, M: float | None = None):
    """
    Calculate the median absolute deviation of an array.

    Args:
        x: Array of values.
        M: Optional median value. If None, it will be calculated as the median of x.

    Returns:
        np.ndarray: Median absolute deviation of the array.
    """
    if M is None:
        M = np.nanmedian(x)
    return np.nanmedian(np.abs(x - M))


@njit(nogil=True)
def weighted_quantile(x: np.ndarray, w: np.ndarray | None = None, q: float = 0.5):
    """
    Calculate the weighted quantile of an array.

    Args:
        x (np.ndarray): Array of values.
        w (np.ndarray): Array of weights (defaults to uniform weights).
        q (float): Quantile to compute (0 <= q <= 1).
    """

    # Default weights
    if w is None:
        w = np.ones(x.shape, dtype=np.float64)

    # Flatten
    x = x.ravel()
    w = w.ravel()

    # Edge cases
    if q == 0:
        return np.nanmin(x)
    if q == 1:
        return np.nanmax(x)

    sorted_indices = np.argsort(x)
    sorted_values = x[sorted_indices]
    sorted_weights = w[sorted_indices]

    total_weight = np.nansum(sorted_weights)
    target_weight = q * total_weight

    weight_sum = 0.0
    i = 0

    while i < len(sorted_weights) and weight_sum < target_weight:
        weight_sum += sorted_weights[i]
        i += 1

    if weight_sum == target_weight and i < len(sorted_weights):
        return (sorted_values[i - 1] + sorted_values[i]) / 2.0
    elif i > 0:
        return sorted_values[i - 1]
    else:
        return sorted_values[0]


def get_err_from_posterior(x, posterior):
    """Return the mode, and the left and right errors of a distribution. The errors are defined with a 68% confidence level.

    Note: Copy pasted from BREADS https://github.com/jruffio/breads

    Parameters
    ----------
    x : Sampling of the 1D posterior
    posterior : Posterior array

    Returns
    -------
        Mode, left error, right error

    """
    ind = np.argsort(posterior)
    cum_posterior = np.zeros(np.shape(posterior))
    cum_posterior[ind] = np.cumsum(posterior[ind])
    cum_posterior = cum_posterior / np.max(cum_posterior)
    argmax_post = np.argmax(cum_posterior)
    if len(x[0 : np.min([argmax_post + 1, len(x)])]) < 2:
        lx = x[0]
    else:
        tmp_cumpost = cum_posterior[0 : np.min([argmax_post + 1, len(x)])]
        tmp_x = x[0 : np.min([argmax_post + 1, len(x)])]
        deriv_tmp_cumpost = np.insert(
            tmp_cumpost[1::] - tmp_cumpost[0 : np.size(tmp_cumpost) - 1],
            np.size(tmp_cumpost) - 1,
            0,
        )
        try:
            whereinflection = np.where(deriv_tmp_cumpost < 0)[0][0]
            where2keep = np.where(
                (tmp_x <= tmp_x[whereinflection]) + (tmp_cumpost >= tmp_cumpost[whereinflection]),
            )
            tmp_cumpost = tmp_cumpost[where2keep]
            tmp_x = tmp_x[where2keep]
        except IndexError:
            pass
        lf = interp1d(tmp_cumpost, tmp_x, bounds_error=False, fill_value=x[0])
        lx = lf(1 - 0.6827)
    if len(x[argmax_post::]) < 2:
        rx = x[-1]
    else:
        tmp_cumpost = cum_posterior[argmax_post::]
        tmp_x = x[argmax_post::]
        deriv_tmp_cumpost = np.insert(
            tmp_cumpost[1::] - tmp_cumpost[0 : np.size(tmp_cumpost) - 1],
            np.size(tmp_cumpost) - 1,
            0,
        )
        try:
            whereinflection = np.where(deriv_tmp_cumpost > 0)[0][0]
            where2keep = np.where(
                (tmp_x >= tmp_x[whereinflection]) + (tmp_cumpost >= tmp_cumpost[whereinflection]),
            )
            tmp_cumpost = tmp_cumpost[where2keep]
            tmp_x = tmp_x[where2keep]
        except IndexError:
            pass
        rf = interp1d(tmp_cumpost, tmp_x, bounds_error=False, fill_value=x[-1])
        rx = rf(1 - 0.6827)
    return x[argmax_post], x[argmax_post] - lx, rx - x[argmax_post]
