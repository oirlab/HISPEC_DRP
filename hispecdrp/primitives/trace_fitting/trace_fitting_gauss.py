"""Gaussian fits to the cross-dispersion profile of a trace, one detector row at a time."""

import numpy as np

from ..line_fitting.fit_lines import fit_line_gauss


__all__ = ["fit_trace_profile_gauss", "walk_trace_gauss"]


def fit_trace_profile_gauss(
    pixels: np.ndarray,
    profile: np.ndarray,
    dq: np.ndarray,
    center: float,
    window_size_half: int,
) -> tuple[float, float, float]:
    """
    Fits a Gaussian plus a constant background to the cross-dispersion profile of one detector row
    around ``center`` and returns the Gaussian's center, its FWHM and the summed flux of the good
    pixels in the window.

    The window holds the pixels from ``round(center) - window_size_half`` to
    ``round(center) + window_size_half``. Only pixels with ``dq == 0`` enter the fit and the flux.
    The fit uses :func:`~hispecdrp.primitives.line_fitting.fit_lines.fit_line_gauss` without
    errors, seeded at ``center``. The center and FWHM are NaN and the flux is 0 when the window
    runs off the detector; the center and FWHM are NaN when the fit fails, for example when too
    few good pixels are left.

    Parameters
    ----------
    pixels : np.ndarray
        The cross-dispersion pixel coordinates of the row, with shape ``(Ncols,)``.
    profile : np.ndarray
        The flux of the row, with shape ``(Ncols,)``.
    dq : np.ndarray
        The data-quality flags of the row, with shape ``(Ncols,)``. Nonzero flags are bad.
    center : float
        The expected center of the trace in pixels.
    window_size_half : int
        The number of pixels on each side of the center that go into the fit.

    Returns
    -------
    mu : float
        The center of the fitted Gaussian in pixels.
    fwhm : float
        The FWHM of the fitted Gaussian in pixels.
    flux : float
        The summed flux of the good pixels in the window.
    """
    i0 = int(np.round(center)) - window_size_half
    i1 = int(np.round(center)) + window_size_half + 1
    if i0 < 0 or i1 > profile.size:
        return np.nan, np.nan, 0.0
    good = dq[i0:i1] == 0
    flux = np.sum(profile[i0:i1][good])
    fit = fit_line_gauss(
        pixels[i0:i1],
        profile[i0:i1],
        None,
        dq[i0:i1],
        mu_guess=center,
        background_poly_deg=0,
        absorption=False,
    )
    return fit.mu, fit.fwhm, flux


def walk_trace_gauss(
    pixels: np.ndarray,
    data: np.ndarray,
    dq: np.ndarray,
    row0: int,
    center0: float,
    disp_range: tuple,
    window_size_half: int,
    max_step: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Follows one trace along the dispersion axis from row ``row0`` down to ``disp_range[0]`` and
    up to ``disp_range[1]``, and returns the Gaussian center, FWHM and windowed flux of the trace
    in every row.

    Each row is fit with :func:`fit_trace_profile_gauss`, seeded at the last accepted center, so a
    row with no real signal cannot start a drift. A center that moves more than ``max_step``
    pixels from that seed is rejected, which stops the walk from hopping to the next order. Rows
    outside ``disp_range`` and rejected rows have NaN center and FWHM.

    Parameters
    ----------
    pixels : np.ndarray
        The cross-dispersion pixel coordinates, with shape ``(Ncols,)``.
    data : np.ndarray
        The image with the dispersion axis first, with shape ``(Nrows, Ncols)``.
    dq : np.ndarray
        The data-quality flags of ``data``, with shape ``(Nrows, Ncols)``.
    row0 : int
        The row the walk starts from.
    center0 : float
        The center of the trace in row ``row0``, from the peak finding.
    disp_range : tuple
        The first and last rows to walk to.
    window_size_half : int
        The number of pixels on each side of the center that go into each fit.
    max_step : float
        The largest accepted move of the center from one row to the next, in pixels.

    Returns
    -------
    centers : np.ndarray
        The center of the trace in each row in pixels, with shape ``(Nrows,)``.
    fwhms : np.ndarray
        The FWHM of the trace in each row in pixels, with shape ``(Nrows,)``.
    fluxes : np.ndarray
        The summed flux of the good pixels in the fit window of each row, with shape ``(Nrows,)``.
    """
    Nrows = data.shape[0]
    centers = np.full(Nrows, np.nan)
    fwhms = np.full(Nrows, np.nan)
    fluxes = np.full(Nrows, np.nan)

    mu, fwhm, flux = fit_trace_profile_gauss(
        pixels,
        data[row0],
        dq[row0],
        center0,
        window_size_half,
    )
    centers[row0], fwhms[row0], fluxes[row0] = mu, fwhm, flux
    start = mu if np.isfinite(mu) else center0

    for rows in (range(row0 - 1, disp_range[0] - 1, -1), range(row0 + 1, disp_range[1] + 1)):
        seed = start
        for row in rows:
            mu, fwhm, flux = fit_trace_profile_gauss(
                pixels,
                data[row],
                dq[row],
                seed,
                window_size_half,
            )
            fluxes[row] = flux
            if np.isfinite(mu) and abs(mu - seed) <= max_step:
                centers[row], fwhms[row] = mu, fwhm
                seed = mu

    return centers, fwhms, fluxes
