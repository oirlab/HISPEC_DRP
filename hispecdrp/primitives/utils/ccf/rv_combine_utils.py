"""Helpers for combining per-chunk RV estimates into aggregates."""

from astropy.stats import mad_std
import numpy as np


__all__ = [
    "calc_weighted_mean",
    "combine_rvs_median_mad",
]


def calc_weighted_mean(
    values: np.ndarray,
    errs: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    """
    Returns the weighted mean of the chunk values and its error, the way the chunk RVs are combined.

    The mean is :math:`\\sum w_i x_i / \\sum w_i`. The error is the propagated error of that mean,
    :math:`\\sqrt{\\sum w_i^2 \\sigma_i^2} / \\sum w_i`.

    Parameters
    ----------
    values, errs : np.ndarray
        The value of each chunk and its error.
    weights : np.ndarray
        The weight of each chunk.

    Returns
    -------
    mean, err : float
        The weighted mean and its error.
    """
    mean = np.sum(weights * values) / np.sum(weights)
    err = np.sqrt(np.sum(weights**2 * errs**2)) / np.sum(weights)
    return mean, err


def combine_rvs_median_mad(
    rvs: np.ndarray,
    rv_errs: np.ndarray,
    outlier_sigma: float = 4.0,
) -> tuple[np.ndarray, float, float]:
    """
    Error-aware robust outlier mask on per-chunk RVs.

    Chunks with finite ``rvs`` and finite, non-negative ``rv_errs`` set the rejection
    center (their median) and the ensemble MAD. A chunk is kept when

    ``|RV − center| <= outlier_sigma * max(MAD, σ_i)``

    so points that agree within the MAD are never rejected, while points that are
    both outside the MAD envelope and inconsistent with their own formal ``σ_i``
    are rejected. Invalid chunks are marked not inlier. The chunks of a noiseless
    spectrum have zero errors, so they are judged by the MAD alone.
    """
    valid = np.isfinite(rvs) & np.isfinite(rv_errs) & (rv_errs >= 0)
    if not np.any(valid):
        return np.zeros_like(rvs, dtype=bool), np.nan, np.nan
    rv_valid = rvs[valid]
    median_rv = float(np.nanmedian(rv_valid))
    mad_rv = mad_std(rv_valid, ignore_nan=True)
    # Per-chunk threshold: MAD floor keeps mutually consistent points; larger
    # formal σ widens the gate so noisy chunks are not rejected on scatter alone.
    thresh = float(outlier_sigma) * np.maximum(float(mad_rv), np.asarray(rv_errs, dtype=np.float64))
    inlier = valid & (np.abs(rvs - median_rv) <= thresh)
    return inlier, float(median_rv), float(mad_rv)
