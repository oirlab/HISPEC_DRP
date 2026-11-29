"""
Builds the stellar line masks for the line-mask CCF from PHOENIX spectra.

Each PHOENIX model has two kinds of mask:

- The **intrinsic** mask holds the absorption lines found directly in the PHOENIX spectrum at its
  native, very high resolution. :func:`make_line_mask_from_template` makes it.
- The **rvbias-corrected** mask moves each line of the intrinsic mask by the RV that the DRP
  measures for that line alone, on a spectrum simulated at zero velocity, so that each line then
  measures zero. This is circular on purpose: it removes systematics of single lines that the DRP
  does not model, such as non-Gaussian line shapes. :func:`make_rvbias_corrected_line_mask` makes it,
  from spectra simulated as L1 or as L0 rate maps, and the two are separate masks.

Both masks are tophat masks, with each line a segment of fixed velocity width. The line-mask CCF of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` uses only the line
centers and sets the line width with its ``mask_line_width`` parameter. The masks are saved as
``.mas`` files next to the PHOENIX download and are read with
:class:`~hispecdrp.utils.line_mask_utils.MaskLines`.
"""

import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np
import scipy.constants
from astropy.table import vstack
from scipy.interpolate import CubicSpline

from ...calibrations import WavelengthSolutionSelector
from ...pipelines.stage1.stage1_pipeline import Stage1Pipeline
from ...simulations.simulate_level0 import simulate_L0
from ...simulations.simulate_level1 import simulate_L1
from ...utils.line_mask_utils import MaskLines
from ..blaze_correction.blaze_correction_primitive import BlazeCorrectionPrimitive
from ..stellar_rv.stellar_rv_primitive import StellarRVCCFPrimitive
from .phoenix import download_phoenix, get_phoenix_spectrum

__all__ = [
    "correct_line_mask_rvbias",
    "find_lines",
    "get_line_mask_path",
    "make_line_mask_from_template",
    "make_rvbias_corrected_line_mask",
]

# Vacuum wavelength range searched for lines, in microns. It covers BSPEC and RSPEC.
_WAVE_MIN = 0.95
_WAVE_MAX = 2.5

# Full width in m/s of the window whose largest flux sample is the continuum at a line.
_CONTINUUM_WIDTH = 225.0e3

# Lines shallower than this depth below the continuum (1 - F / F_c) are dropped.
_MIN_DEPTH = 0.1

# Lines whose bottom is below this fraction of the continuum are saturated and are dropped.
_SATURATION = 1.0e-4

# Half-width in m/s of each tophat segment. It is the half-width law of the old BT-Settl tophat
# masks, half_width = 7.033348083502036e-6 * wavelength (DEFAULT_WIDTH_CALIBRATION_K2_ALL in
# line_mask_utils), written as a velocity.
_HALF_WIDTH = 7.033348083502036e-6 * scipy.constants.c

# A line-by-line RVCCF row belongs to a mask line when its wavelength is within this many m/s of
# the line center.
_MATCH_TOLERANCE = 10.0


def find_lines(wave: np.ndarray, flux: np.ndarray, min_separation: float = 10.0e3) -> tuple[np.ndarray, np.ndarray]:
    """
    Finds the absorption lines in a very high resolution spectrum and returns their centers and depths.

    The spectrum is interpolated with a cubic spline on its own samples. The line centers are the
    roots of the spline's first derivative where its second derivative is positive, which are the
    bottoms of the lines. The continuum at a line is the largest flux sample within
    ``_CONTINUUM_WIDTH`` centered on the line, and the line's depth is 1 minus the spline at the
    center divided by the continuum. Lines shallower than ``_MIN_DEPTH`` are dropped, and so are
    saturated lines, whose bottom is below ``_SATURATION`` of the continuum. Neighboring lines closer
    than ``min_separation`` are grouped into blends, and only the deepest line of each blend is kept.

    Every width is a velocity, so the lines don't depend on the sampling as long as it resolves them.

    Parameters
    ----------
    wave : np.ndarray
        The wavelengths of the spectrum in strictly increasing order, in any unit.
    flux : np.ndarray
        The flux of the spectrum, in any unit.
    min_separation : float
        The separation in m/s below which neighboring lines are one blend.

    Returns
    -------
    centers : np.ndarray
        The line centers in increasing order, in the unit of ``wave``.
    depths : np.ndarray
        The depths of the lines below the continuum, 1 - F / F_c.
    """
    # The line bottoms are where the spline's slope is zero and its curvature is positive.
    spline = CubicSpline(wave, flux)
    roots = np.unique(spline.derivative().roots(extrapolate=False))
    centers = roots[spline(roots, 2) > 0]

    # The continuum is the largest flux sample in the window around each center. Reducing over the
    # pairs (start, end) gives the maximum of flux[start:end] at the even positions, and the -inf
    # padding lets a window end at the last sample.
    half_width = 0.5 * _CONTINUUM_WIDTH / scipy.constants.c
    start = np.searchsorted(wave, centers * (1 - half_width))
    end = np.searchsorted(wave, centers * (1 + half_width))
    continuum = np.maximum.reduceat(np.append(flux, -np.inf), np.ravel([start, end], order="F"))[::2]
    depths = 1 - spline(centers) / continuum

    # Drop the shallow and the saturated lines.
    keep = (depths >= _MIN_DEPTH) & (depths <= 1 - _SATURATION)
    centers = centers[keep]
    depths = depths[keep]

    # Keep the deepest line of each blend.
    separations = scipy.constants.c * np.diff(np.log(centers))
    blend = np.concatenate([[0], np.cumsum(separations >= min_separation)])
    order = np.lexsort((-depths, blend))
    deepest = order[np.concatenate([[True], np.diff(blend[order]) != 0])]
    return centers[deepest], depths[deepest]


def get_line_mask_path(params: dict, rvbias_level: str | None = None) -> Path:
    """
    Returns the path of the line mask of a PHOENIX model, next to its PHOENIX download.

    The intrinsic mask is ``<PHOENIX file stem>.mas``, and the rvbias-corrected masks are
    ``<PHOENIX file stem>.rvbias_L1.mas`` and ``<PHOENIX file stem>.rvbias_L0.mas``, for the
    corrections measured from L1 and from L0 spectra. The PHOENIX spectrum is downloaded if it isn't
    cached.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    rvbias_level : str or None
        The level the rvbias correction was measured from, 'L1' or 'L0', or None for the intrinsic mask.

    Returns
    -------
    Path
        The path of the mask file. The file exists only once the mask has been made.
    """
    spectrum_path = download_phoenix(params)
    suffix = ".mas" if rvbias_level is None else f".rvbias_{rvbias_level}.mas"
    return spectrum_path.with_name(spectrum_path.stem + suffix)


def make_line_mask_from_template(params: dict, min_separation: float = 10.0e3, use_cached: bool = True) -> MaskLines:
    """
    Makes the intrinsic line mask of a PHOENIX model, saves it and returns it.

    The lines are found with :func:`find_lines` in the PHOENIX spectrum between ``_WAVE_MIN`` and
    ``_WAVE_MAX``, at its native resolution. Each line becomes a tophat segment of half-width
    ``_HALF_WIDTH`` around its center, weighted by its depth, and the weights sum to 1. The mask is
    saved at :func:`get_line_mask_path`.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    min_separation : float
        The separation in m/s below which neighboring lines are one blend, for :func:`find_lines`.
    use_cached : bool
        Whether to load the saved mask when there is one made with the same ``min_separation``,
        instead of making it again.

    Returns
    -------
    MaskLines
        The intrinsic line mask, with vacuum wavelengths.
    """
    path = get_line_mask_path(params)
    if use_cached and path.exists():
        line_mask = MaskLines.load(str(path))
        if line_mask.metadata.get("min_separation_m_s") == min_separation:
            return line_mask

    wave, flux = get_phoenix_spectrum(params)
    wave = wave.to_value(u.micron)
    flux = flux.value
    keep = (wave >= _WAVE_MIN) & (wave <= _WAVE_MAX)
    centers, depths = find_lines(wave[keep], flux[keep], min_separation=min_separation)

    half_width = centers * _HALF_WIDTH / scipy.constants.c
    line_mask = MaskLines.from_tophat_segment_edges_um(
        centers - half_width,
        centers + half_width,
        depths / depths.sum(),
        metadata={
            "generator": "hispecdrp.primitives.utils.line_masks.make_line_mask_from_template",
            "phoenix_file": path.stem,
            "wave_min_um": _WAVE_MIN,
            "wave_max_um": _WAVE_MAX,
            "continuum_width_m_s": _CONTINUUM_WIDTH,
            "min_depth": _MIN_DEPTH,
            "saturation": _SATURATION,
            "min_separation_m_s": min_separation,
            "half_width_m_s": _HALF_WIDTH,
            "weight": "depth 1 - F / F_c, summing to 1",
        },
    )
    line_mask.save(output_path=str(path))
    return line_mask


def correct_line_mask_rvbias(line_mask: MaskLines, rvccf, max_rv_bias: float = 500.0) -> MaskLines:
    """
    Moves each line of a mask by its measured RV bias and returns the corrected mask.

    ``rvccf`` is the line-by-line RVCCF table of
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`, run with
    ``line_mask`` and ``window_line_by_line=True`` on a spectrum simulated with ``vel_star=0`` and
    ``vel_bc=0``, so each row's RV is the bias of one line in one order. A line's bias is the
    inverse-variance mean of its rows over the orders it falls in. Each line with a bias of at most
    ``max_rv_bias`` is moved by its bias, λ' = λ (1 + bias / c), and the other lines are dropped,
    including the lines with no rows. The weights are renormalized to sum to 1.

    Dropping lines changes the line-by-line windows of their neighbors, and with them the neighbors'
    RVs. Measuring the corrected mask again and correcting it a second time removes most of what is left.

    Parameters
    ----------
    line_mask : MaskLines
        The tophat line mask the RVs were measured with.
    rvccf : astropy.table.Table
        The line-by-line RVCCF table, with the columns ``WAVELENGTH`` (microns), ``RV`` and
        ``RV_ERR`` (m/s). Tables from several spectrographs can be stacked into one.
    max_rv_bias : float
        The largest absolute bias in m/s of a line that is kept. Larger biases are failed fits.

    Returns
    -------
    MaskLines
        The rvbias-corrected line mask.
    """
    centers = line_mask.line_lambda_um
    wave = np.asarray(rvccf["WAVELENGTH"], dtype=float)
    rv = np.asarray(rvccf["RV"], dtype=float)
    rv_err = np.asarray(rvccf["RV_ERR"], dtype=float)

    # Match each row to the nearest line.
    i = np.clip(np.searchsorted(centers, wave), 1, len(centers) - 1)
    i = np.where(np.abs(centers[i - 1] - wave) < np.abs(centers[i] - wave), i - 1, i)
    good = np.isfinite(rv) & np.isfinite(rv_err) & (rv_err > 0)
    good &= np.abs(scipy.constants.c * (wave - centers[i]) / centers[i]) < _MATCH_TOLERANCE

    # Average each line's bias over its orders.
    inv_var = np.bincount(i[good], weights=1 / rv_err[good] ** 2, minlength=len(centers))
    weighted_rv = np.bincount(i[good], weights=rv[good] / rv_err[good] ** 2, minlength=len(centers))
    with np.errstate(invalid="ignore", divide="ignore"):
        bias = weighted_rv / inv_var
    keep = (inv_var > 0) & (np.abs(bias) <= max_rv_bias)

    shift = 1 + bias[keep] / scipy.constants.c
    weight = line_mask.weight[keep]
    return MaskLines.from_tophat_segment_edges_um(
        line_mask.line_left_edge.to_value(u.micron)[keep] * shift,
        line_mask.line_right_edge.to_value(u.micron)[keep] * shift,
        weight / weight.sum(),
        metadata={
            **line_mask.metadata,
            "generator": "hispecdrp.primitives.utils.line_masks.correct_line_mask_rvbias",
            "max_rv_bias_m_s": max_rv_bias,
            "n_lines_before_correction": len(centers),
        },
    )


def make_rvbias_corrected_line_mask(params: dict, level: str, min_separation: float = 10.0e3, use_cached: bool = True) -> MaskLines:
    """
    Makes the rvbias-corrected line mask of a PHOENIX model, saves it and returns it.

    The PHOENIX spectrum is simulated in fiber 1 of BSPEC and RSPEC, noiseless, without the
    throughput and at zero stellar and barycentric velocity, and blaze corrected into L2 spectra.
    With ``level='L1'``, the spectra come straight from
    :func:`~hispecdrp.simulations.simulate_level1.simulate_L1`. With ``level='L0'``, they are rate
    maps from :func:`~hispecdrp.simulations.simulate_level0.simulate_L0` extracted by
    :class:`~hispecdrp.pipelines.stage1.stage1_pipeline.Stage1Pipeline`. Both use the LFC-derived
    wavelength solution. The RV of each line of the intrinsic mask from
    :func:`make_line_mask_from_template` is measured alone in each order with the spline CCF
    (``mask_interp='spline'``), and the mask is corrected with
    :func:`correct_line_mask_rvbias`. The corrected mask is then measured and corrected a second
    time, because dropping lines in the first correction changes the RVs of their neighbors. The
    mask is saved at ``get_line_mask_path(params, rvbias_level=level)``.

    The simulations and the pipeline take their calibrations from the calibration DB.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    level : str
        The level the spectra are simulated at, 'L1' or 'L0'.
    min_separation : float
        The separation in m/s below which neighboring lines are one blend, for the intrinsic mask.
    use_cached : bool
        Whether to load the saved mask when there is one made with the same ``min_separation``,
        instead of making it again.

    Returns
    -------
    MaskLines
        The rvbias-corrected line mask.
    """
    path = get_line_mask_path(params, rvbias_level=level)
    if use_cached and path.exists():
        line_mask = MaskLines.load(str(path))
        if line_mask.metadata.get("min_separation_m_s") == min_separation:
            return line_mask

    l2_bspec = _simulate_L2(params, "BSPEC", level)
    l2_rspec = _simulate_L2(params, "RSPEC", level)

    # First pass, measured with the intrinsic mask.
    intrinsic_mask = make_line_mask_from_template(params, min_separation=min_separation, use_cached=use_cached)
    intrinsic_path = get_line_mask_path(params)
    rvccf = vstack([_measure_line_rvs(l2_bspec, intrinsic_path), _measure_line_rvs(l2_rspec, intrinsic_path)])
    line_mask = correct_line_mask_rvbias(intrinsic_mask, rvccf)

    # Second pass, measured with the first-pass mask, which is kept in a temporary file so that a
    # failed second pass leaves no rvbias-corrected mask behind.
    with tempfile.TemporaryDirectory() as tmp:
        first_pass_path = Path(tmp) / path.name
        line_mask.save(output_path=str(first_pass_path))
        rvccf = vstack([_measure_line_rvs(l2_bspec, first_pass_path), _measure_line_rvs(l2_rspec, first_pass_path)])
    line_mask = correct_line_mask_rvbias(line_mask, rvccf)

    line_mask.save(output_path=str(path))
    return line_mask


def _simulate_L2(params: dict, spectrograph: str, level: str):
    """Simulates a noiseless, blaze-corrected L2 spectrum of a PHOENIX model at zero velocity in fiber 1, without the throughput, starting at ``level`` ('L1' or 'L0'), and returns it."""
    # The spectrum is noiseless, so the magnitude only scales it.
    if level == "L1":
        model_L1, _ = simulate_L1(spectrograph, template=params, mag_vega=8.0, filter_band="J", wavesol="lfc", throughput=False)
    elif level == "L0":
        model_L0 = simulate_L0(spectrograph, template=params, mag_vega=8.0, filter_band="J", throughput=False)
        # A noiseless L0 has zero errors, which the RV code treats as bad pixels, so give it the same
        # tiny floor that simulate_L1 gives a noiseless L1.
        model_L0.rate_err = np.maximum(1.0e-6 * np.abs(model_L0.rate), 1.0e-6).astype(np.float32)
        model_L1 = Stage1Pipeline.call(
            model_L0,
            save_result=False,
            primitives={
                "set_wavesol": {
                    "wavesol": {
                        "selector": WavelengthSolutionSelector,
                        "selector_kwargs": {"cal_type": "lfc_wavesol", "fallback_cal_types": []},
                    },
                },
            },
        )
    else:
        raise ValueError(f"level must be 'L1' or 'L0', got {level!r}.")
    return BlazeCorrectionPrimitive.call(model_L1)


def _measure_line_rvs(model_L2, mask_path: Path):
    """Measures the RV of each line of a mask alone in each order of an L2 spectrum with the spline CCF and returns the wavelengths, RVs and RV errors of the line-by-line RVCCF table."""
    result = StellarRVCCFPrimitive.call(
        model_L2,
        algorithm="ccf_line_mask",
        mask_interp="spline",
        mask_path=str(mask_path),
        ccf_input_velocity=0.0,
        do_fibers=["1"],
        window_line_by_line=True,
        ccf_zb=0.0,
        save_result=False,
        save_preview=False,
        show_preview=False,
    )
    return result.rvccf_fib1["WAVELENGTH", "RV", "RV_ERR"]
