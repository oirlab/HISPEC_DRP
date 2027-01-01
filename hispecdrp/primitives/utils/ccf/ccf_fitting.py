from dataclasses import dataclass
import math

import numpy as np

from hispecdrp.primitives.line_fitting.fit_lines import SIGMA_TO_FWHM, fit_line_gauss

from .ccf_bisector import calc_bisector_inverse_slope


__all__ = ["CCFMetrics", "calc_ccf_metrics"]


@dataclass
class CCFMetrics:
    """
    Results of a CCF Gaussian fit plus bisector analysis.

    ``rv`` / ``rv_err`` come from the Gaussian line fit (peak location, width, and
    amplitude) and are the pipeline chunk / aggregate RV. ``bis`` / ``bis_err`` are the Queloz et al. (2001)
    bisector-inverse-slope (``v_shallow - v_core``) and its uncertainty.
    ``bis_shallow`` / ``bis_core`` (and ``bisector`` / ``bis_levels``) come from the
    same Queloz construction.
    """

    contrast: float
    contrast_err: float
    rv: float
    rv_err: float
    fwhm: float
    fwhm_err: float
    offset: float
    offset_err: float
    bis: float | None = None
    bis_err: float | None = None
    bis_shallow: float | None = None
    bis_shallow_err: float | None = None
    bis_core: float | None = None
    bis_core_err: float | None = None
    bis_levels: np.ndarray | None = None
    bisector: np.ndarray | None = None
    bis_quant_shallow: tuple[float, float] | None = None
    bis_quant_core: tuple[float, float] | None = None

    @property
    def sigma(self) -> float:
        return self.fwhm / SIGMA_TO_FWHM

    @property
    def sigma_err(self) -> float:
        return self.fwhm_err / SIGMA_TO_FWHM

    @property
    def popt(self) -> np.ndarray:
        return np.array([self.contrast, self.rv, self.fwhm, self.offset])

    @property
    def perr(self) -> np.ndarray:
        return np.array([self.contrast_err, self.rv_err, self.fwhm_err, self.offset_err])

    def to_row(self) -> dict:
        return {
            "contrast": self.contrast,
            "contrast_err": self.contrast_err,
            "rv": self.rv,
            "rv_err": self.rv_err,
            "fwhm": self.fwhm,
            "fwhm_err": self.fwhm_err,
            "offset": self.offset,
            "offset_err": self.offset_err,
            "bis": self.bis,
            "bis_err": self.bis_err,
        }


def _calc_rv_fwhm_errs_from_ccf(
    vel_grid: np.ndarray,
    ccf_err: np.ndarray,
    amplitude: float,
    rv: float,
    fwhm: float,
    pix_size: float | None = None,
) -> tuple[float, float]:
    """
    Returns the Cramér-Rao bounds on the RV and FWHM of the Gaussian-plus-offset fit to a CCF, in m/s,
    following Bouchy et al. (2001, https://www.aanda.org/articles/aa/pdf/2001/29/aa1316.pdf).

    The fitted model is :math:`G(v) = A \\exp(-4 \\ln 2\\, (v - v_0)^2 / w^2) + c`, with amplitude
    :math:`A`, center :math:`v_0`, FWHM :math:`w` and offset :math:`c`. The Fisher information matrix
    of these four parameters is
    :math:`\\mathcal{I}_{pq} = \\sum_i (\\partial G/\\partial p)_i (\\partial G/\\partial q)_i / (N_{sp} \\sigma_i^2)`
    for :math:`p, q \\in \\{A, v_0, w, c\\}`, over every point of the grid with a finite error. Its
    inverse is the covariance matrix of the parameters, and the RV and FWHM errors are
    :math:`\\sqrt{(\\mathcal{I}^{-1})_{v_0 v_0}}` and :math:`\\sqrt{(\\mathcal{I}^{-1})_{ww}}`, so they
    include the correlations with the other parameters.

    :math:`N_{sp}` is the number of grid points per pixel, ``pix_size`` over the grid step. It
    accounts for the CCF points being correlated when the grid is finer than a pixel, and is less
    than 1 when the grid is coarser, so each grid point then counts for more than one pixel and the
    errors don't depend on the grid step.

    Parameters
    ----------
    vel_grid : np.ndarray
        The velocity grid of the CCF in m/s.
    ccf_err : np.ndarray
        The error of each CCF point.
    amplitude, rv, fwhm : float
        The fitted amplitude, center in m/s and FWHM in m/s of the Gaussian.
    pix_size : float or None, optional
        The width of a pixel in m/s; None applies no oversampling correction.

    Returns
    -------
    rv_err, fwhm_err : float
        The RV and FWHM errors in m/s. They are 0 when every error is zero (a noiseless CCF), and
        NaN when the fit failed or any error is not positive.
    """
    if not (np.isfinite(amplitude) and np.isfinite(rv) and np.isfinite(fwhm)) or fwhm <= 0:
        return np.nan, np.nan

    # The points with a finite error
    good = np.isfinite(ccf_err)
    vel = vel_grid[good]
    err = ccf_err[good]
    if np.all(err == 0):
        return 0.0, 0.0
    if np.any(err <= 0):
        return np.nan, np.nan

    # Correction factor for oversampling
    nsp = 1.0
    if pix_size is not None:
        nsp = pix_size / (vel_grid[1] - vel_grid[0])

    # The derivatives of G = amplitude * exp(-z^2 / 2) + offset, with z = (v - rv) / sigma
    sigma = fwhm / SIGMA_TO_FWHM
    z = (vel - rv) / sigma
    g = np.exp(-0.5 * z**2)
    jac = np.column_stack(
        [g, amplitude * g * z / sigma, amplitude * g * z**2 / fwhm, np.ones_like(vel)],
    )

    # The Fisher matrix and its inverse, the covariance of the parameters
    var = nsp * err**2
    fisher = jac.T @ (jac / var[:, None])
    cov = np.linalg.inv(fisher)
    return math.sqrt(cov[1, 1]), math.sqrt(cov[2, 2])


def calc_ccf_metrics(
    vel_grid: np.ndarray,
    ccf: np.ndarray,
    mu_guess: float,
    line_fwhm: float,
    ccf_err: np.ndarray | None = None,
    pix_size: float | None = None,
    absorption: bool = False,
    calc_bis: bool = True,
    n_levels_bis: int = 100,
    bis_quant_shallow: tuple[float, float] | None = (0.10, 0.40),
    bis_quant_core: tuple[float, float] | None = (0.55, 0.90),
) -> CCFMetrics:
    """
    Fit a Gaussian to a CCF and (by default) run full bisector analysis.

    Always computes the Gaussian peak (``rv``, ``fwhm``, ``contrast``, ``offset``) so
    the CCF width and amplitude are available; ``rv`` / ``rv_err`` are the pipeline
    chunk RV. The FWHM of the Gaussian starts at ``line_fwhm`` and is bounded between 0.5 and 4
    times it. When ``line_fwhm`` is NaN, the FWHM is bounded between 1 km/s and 80% of the span of
    ``vel_grid`` and starts in the middle of those bounds. The center is bounded to within 20% of
    the span of ``vel_grid`` of ``mu_guess``. The fit is done on the velocities relative to
    ``mu_guess``, so the same CCF gets the same fit at any RV.
    When ``calc_bis`` is True, it also computes the Queloz BIS ``bis`` /
    ``bis_err`` (slope ``v_shallow - v_core``), plus ``bis_shallow`` / ``bis_core`` /
    ``bisector`` / ``bis_levels``.

    Parameters
    ----------
    vel_grid : ndarray
        Array of velocity trial values for the CCF.
    ccf : ndarray
        Array of CCF values corresponding to `vel_grid`.
    mu_guess : float
        The starting velocity of the Gaussian fit in m/s, from the inputs (the center
        of the velocity grid).
    line_fwhm : float
        The mean observed FWHM in m/s of the mask lines of the chunk, each line's ``LINE_WIDTH``
        and the star's vsini added in quadrature, or NaN when the mask has no ``LINE_WIDTH``. The
        fitted FWHM is bounded between 0.5 and 4 times this width.
    ccf_err : ndarray, optional
        Array of 1-sigma uncertainties on the CCF values.
    absorption : bool, optional
        Whether to fit an absorption line (True) or emission line (False). Default False.
    pix_size : float, optional
        Size of a pixel in the velocity grid (m/s) to account for oversampling the CCF.
    calc_bis : bool, optional
        Whether to compute the Queloz BIS. Default True.
    n_levels_bis : int, optional
        Number of levels to use for the Queloz bisector curve. Default 100.
    bis_quant_shallow : tuple[float, float], optional
        Lower/upper depth fractions (0-1, measured from the continuum) bounding
        the shallow (near-continuum) region used for ``v_shallow``.
        Defaults to (0.10, 0.40).
    bis_quant_core : tuple[float, float], optional
        Lower/upper depth fractions (0-1, measured from the continuum) bounding
        the core (near-core) region used for ``v_core``.
        Defaults to (0.55, 0.90).

    Returns
    -------
    result : CCFMetrics
        Fully populated Gaussian + bisector metrics when ``calc_bis`` is True.
    """

    # Default CCF error (use |ccf|: a negated mask CCF is entirely negative)
    if ccf_err is None:
        ccf_err = np.sqrt(np.maximum(np.abs(ccf), 1e-30))

    # Oversample correction (naive), for the bisector errors
    if pix_size is not None:
        delta_vel = vel_grid[1] - vel_grid[0]
        nsp = pix_size / delta_vel
        ccf_err_eff = ccf_err * np.sqrt(nsp)
    else:
        ccf_err_eff = ccf_err

    # Fit CCF with an unweighted gaussian; the errors only set rv_err below. Its FWHM stays between
    # 0.5 and 4 times the mean FWHM of the mask lines, which are unconvolved, and starts at that
    # FWHM. Without a line FWHM, it stays between 1 km/s and 80% of the velocity grid's span and
    # starts in the middle of those bounds. The center stays within 20% of the grid's span of
    # mu_guess. The fit sees the velocities relative to mu_guess and starts at 0, since
    # least_squares sizes its first step from the starting values, so the same CCF gets the same
    # fit at any RV.
    vel_span = vel_grid[-1] - vel_grid[0]
    if np.isnan(line_fwhm):
        fwhm_bounds = (1000.0, 0.8 * vel_span)
        fwhm_guess = 0.5 * (fwhm_bounds[0] + fwhm_bounds[1])
    else:
        fwhm_bounds = (0.5 * line_fwhm, 4.0 * line_fwhm)
        fwhm_guess = line_fwhm
    fit_result = fit_line_gauss(
        vel_grid - mu_guess,
        ccf,
        None,
        fwhm_bounds=fwhm_bounds,
        fwhm_guess=fwhm_guess,
        mu_guess=0.0,
        mu_bounds=(-0.2 * vel_span, 0.2 * vel_span),
        background_poly_deg=0,
        absorption=absorption,
    )
    rv = fit_result.mu + mu_guess

    # The RV and FWHM errors from the Fisher matrix of the fitted Gaussian; an absorption fit is
    # the emission model with a negative amplitude
    amplitude = -fit_result.amplitude if absorption else fit_result.amplitude
    rv_err, fwhm_err = _calc_rv_fwhm_errs_from_ccf(
        vel_grid,
        ccf_err,
        amplitude,
        rv,
        fit_result.fwhm,
        pix_size=pix_size,
    )

    bis = None
    bis_err = None
    bis_shallow = None
    bis_shallow_err = None
    bis_core = None
    bis_core_err = None
    bis_levels = None
    bisector = None

    if calc_bis:
        # Queloz BIS: first return is the *slope* (v_shallow - v_core), not absolute RV.
        (
            _bis_slope,
            _bis_slope_err,
            bis_shallow,
            bis_shallow_err,
            bis_core,
            bis_core_err,
            bis_levels,
            bisector,
        ) = calc_bisector_inverse_slope(
            vel_grid,
            ccf,
            ccf_err_eff,
            n_levels=n_levels_bis,
            quant_shallow=bis_quant_shallow,
            quant_core=bis_quant_core,
        )
        if math.isfinite(float(_bis_slope)):
            bis = float(_bis_slope)
        if math.isfinite(float(_bis_slope_err)):
            bis_err = float(_bis_slope_err)

    return CCFMetrics(
        contrast=fit_result.amplitude,
        contrast_err=fit_result.amplitude_err,
        rv=rv,
        rv_err=rv_err,
        fwhm=fit_result.fwhm,
        fwhm_err=fwhm_err,
        offset=fit_result.background_coeffs[0],
        offset_err=fit_result.background_coeffs_err[0],
        bis=bis,
        bis_err=bis_err,
        bis_shallow=bis_shallow,
        bis_shallow_err=bis_shallow_err,
        bis_core=bis_core,
        bis_core_err=bis_core_err,
        bis_levels=bis_levels,
        bisector=bisector,
        bis_quant_shallow=bis_quant_shallow,
        bis_quant_core=bis_quant_core,
    )
