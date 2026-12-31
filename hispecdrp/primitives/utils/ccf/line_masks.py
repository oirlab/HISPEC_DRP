"""
Holds stellar line masks for the line-mask CCF and builds them from PHOENIX spectra.

A line mask is a :class:`LineMask`: the vacuum center of each line in microns and its weight, the
line's depth relative to its local continuum. The line-mask CCF of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` sets the width of
every line in the CCF with its ``mask_line_width`` parameter.

A PHOENIX mask's centers come from the PHOENIX spectrum at its native resolution. Its weight,
prominence, FWHM, asymmetry and tilt (:func:`calc_line_tilt`) are measured in the PHOENIX spectrum
convolved with a Gaussian of the median Zemax resolution of the line's order, as the CCF sees the
line (see :func:`find_stellar_lines`).
Whether a line is blended also depends on the star's vsini, which only the CCF knows. So a mask
keeps every line, blended or not, and the CCF picks the lines it uses in each order with
:func:`filter_lines` before it uses the mask. :func:`filter_lines` rejects the small ripples and
the blended, shallow, asymmetric and wide lines with :func:`filter_blended_lines`, the lines that
run off their order or onto a bad pixel with :func:`drop_lines_off_usable_pixels`, and the tilted
lines. :func:`plot_line_mask` plots a mask over its template and, given a filtered copy of it,
shows which lines are kept.

The mask of a PHOENIX model is its **intrinsic** mask: every absorption line that
:func:`find_stellar_lines` finds directly in the PHOENIX spectrum at its native, very high
resolution, each a minimum of the spectrum within ``max_match_distance`` of a minimum at least
``min_prominence`` prominent of the spectrum at the median Zemax resolution of its HISPEC order.
:func:`make_line_mask_from_template` makes it and saves it as a ``.mask.fits`` file in
``line_masks/stars/`` under the HISPEC DRP cache.
"""

from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import astropy.units as u
import numpy as np
import plotly.graph_objects as go
import scipy.constants
from scipy.interpolate import CubicSpline, PPoly
import scipy.signal

from ....resources.spectral_resolutions import SPECTRAL_RESOLUTIONS
from ....utils.cache import get_cache_dir
from ..phoenix import _DEFAULT_PARAMS as _DEFAULT_PHOENIX_PARAMS
from ..phoenix import download_phoenix, get_phoenix_template
from ..stats import get_noiseless_errors


__all__ = [
    "MAX_BERV_M_S",
    "ORDER_EDGE_PIXELS",
    "LineMask",
    "calc_line_tilt",
    "drop_lines_off_usable_pixels",
    "drop_order_edge_lines",
    "filter_blended_lines",
    "filter_lines",
    "find_stellar_lines",
    "get_line_mask_path",
    "make_line_mask_from_template",
    "plot_line_mask",
    "plot_line_quantities",
]

# The largest barycentric velocity correction at Maunakea, 31 km/s, in m/s. filter_lines keeps a line
# only if it stays on usable pixels over the star's systemic velocity plus or minus this (and the CCF
# half window), so a star uses the same lines at every epoch.
MAX_BERV_M_S = 31.0e3

# Number of pixels at each end of an echelle order that the line-mask CCF treats as off the
# detector: a line that reaches into them is dropped (see drop_lines_off_usable_pixels and
# drop_order_edge_lines), and so is a line-by-line chunk whose band reaches into them. The
# blaze calibration rolls off over the first 5 and last 3 pixels of each order, which leaves the
# blaze-corrected flux there too high.
ORDER_EDGE_PIXELS = 8

# Vacuum wavelength range searched for lines, in microns. It covers BSPEC and RSPEC.
_WAVE_MIN = 0.95
_WAVE_MAX = 2.5

# How find_stellar_lines takes a line's local continuum, saved in the mask's meta so that a cached
# mask with another definition is made again.
_CONTINUUM_DEFINITION = (
    "lower convolved F at the nearest kept maximum of the convolved F or max_continuum_distance"
)

# The fiber whose median Zemax resolution in each order (SPECTRAL_RESOLUTIONS) sets the Gaussian
# that _measure_convolved_lines convolves the PHOENIX spectrum with.
_RESOLUTION_FIBER = 1

# The half width of the Gaussian kernel of _measure_convolved_lines, in Gaussian sigmas, as in
# GaussianLSFModel's kernels (kernel_size_sigma of datamodels/gausslsf.py).
_KERNEL_HALF_WIDTH_SIGMAS = 5.0

# The default farthest distance in m/s between a minimum of the PHOENIX spectrum at its native
# resolution and a kept minimum of the convolved spectrum for the minimum to be a line (see
# find_stellar_lines). Set by the user on 2026-12-24 from 250 m/s. For the 4000 K,
# log g 4.5 PHOENIX model, 2% of the BSPEC lines that passed the prominence 0.04, depth 0.05,
# asymmetry 0.075, width 4 km/s and tilt 0.5 cuts were more than 100 m/s from a convolved minimum.
_MAX_MATCH_DISTANCE = 100.0

# How find_stellar_lines defines a line's asymmetry, saved in the mask's meta so that a cached mask
# with another definition is made again.
_ASYMMETRY_DEFINITION = "antisymmetric over symmetric part of the convolved F / F_c, out to F_c"

# The default farthest distance in m/s from a line's center at which find_stellar_lines looks for
# its local continuum on each side. Set by the user on 2026-12-24 from 6 km/s, as a compromise with
# 10 km/s, which made the lines wider and more asymmetric and left 7-13% fewer lines of the 3000 K
# and 4000 K, log g 4.5 PHOENIX masks after the primitive's default cuts.
_MAX_CONTINUUM_DISTANCE = 8.0e3

# The step in m/s at which find_stellar_lines evaluates the spline on each side of a line to look for
# its half depth and where its flux first rises to its continuum. The PHOENIX samples are 300 to
# 600 m/s apart from 0.95 to 2.5 microns.
_CONTINUUM_STEP = 100.0

# How find_stellar_lines defines a line's width, saved in the mask's meta so that a cached mask
# with another definition is made again.
_LINE_WIDTH_DEFINITION = "FWHM in km/s at half the depth of the convolved F, with its own F_c"

# How far in m/s from a line filter_blended_lines looks for the neighbors that may blend it. It is no
# cut: a neighbor's modeled absorption falls off with its observed width, and twice this distance
# keeps the same lines of the 3000 K, log g 4.5 PHOENIX mask with the BSPEC Zemax LSF.
_BLEND_SEARCH_DISTANCE = 30.0e3

# The half width of the window calc_line_tilt measures a line's tilt over, in units of the line's
# observed FWHM. 1.5 separates the BSPEC lines of the 3000 K, log g 4.5 PHOENIX mask whose lbl CCF
# fits hit the velocity bound, with a 4 km/s CCF half window, best of 0.75 to 3.
_TILT_WINDOW_WIDTHS = 1.5

# How calc_line_tilt fits the straight line to a line's window, saved in the mask's meta so that a
# cached mask with another definition is made again.
_TILT_DEFINITION = (
    "least-squares straight line to the spline of the convolved F over the whole window"
)

# The PHOENIX parameters a mask made by make_line_mask_from_template keeps in its meta, each under
# "phoenix_<name>".
_PHOENIX_PARAMS = ("teff", "logg", "metallicity", "alpha")

# Primary header keywords that FITS writes itself, and so aren't part of a line mask's meta.
_STRUCTURAL_KEYWORDS = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND")


class LineMask(Table):
    """
    Holds a stellar line mask as an astropy ``Table`` with one row per line.

    It is made like any astropy ``Table``, for example
    ``LineMask({"CENTER": centers, "WEIGHT": weights}, meta=meta)``. The columns are:

    - ``CENTER``: the vacuum center of the line in microns.
    - ``WEIGHT``: the line's depth relative to its local continuum. It only matters relative to the
      other lines, so identical lines may all have weight 1.
    - ``ASYMMETRY`` (optional): how much the line's two sides differ, 0 for a symmetric line.
    - ``PROMINENCE`` (optional): the line's depth below the flux on either side of it rather than
      below the continuum. The blend test uses it as the line's depth when the line is a neighbor.
    - ``LINE_WIDTH`` (optional): the line's FWHM in km/s, NaN when it can't be measured.
    - ``TILT`` (optional): how much the flux slopes under the line (:func:`calc_line_tilt`), NaN
      when it can't be measured.
    - ``CONTINUUM`` (optional): the line's local continuum, the flux its depth is measured from, in
      the unit of the template's flux.

    :func:`find_stellar_lines` describes how the values are measured. :func:`filter_lines` skips each
    cut when the mask doesn't have the column it needs.

    The column names are stored in uppercase, and are case-insensitive when the mask is made or
    indexed: ``mask["CENTER"]``, ``mask["center"]`` and ``mask.center`` all return the ``CENTER``
    column. Indexing with an integer returns a dict of that line's values, whose keys are the
    uppercase names. Indexing with a slice, a boolean array or an array of integers returns a new mask
    with those lines and the same ``meta``.

    ``meta`` is a dict of values that describe how the mask was made. They are saved in a FITS
    header, so they must be numbers, strings, booleans or None.

    The masks are saved as FITS files ending in ``.mask.fits``. The primary HDU has no data, and its
    header holds ``meta``. The ``LINES`` table holds the columns under the same names.
    """

    def __init__(self, *args, **kwargs):
        """Makes the mask like an astropy ``Table`` and changes its column names to uppercase."""
        super().__init__(*args, **kwargs)
        for name in self.colnames:
            self.rename_column(name, name.upper())

    def __getitem__(self, index):
        """Returns the column with that name in any case for a string, a dict of one line's values for an integer, and what an astropy ``Table`` returns for any other index."""
        # astropy looks up the original names while __init__ makes the table, so those come first
        if isinstance(index, str) and index not in self.colnames:
            index = index.upper()
        if isinstance(index, (int, np.integer)):
            return {name: self[name][index] for name in self.colnames}
        return super().__getitem__(index)

    def __setitem__(self, index, value):
        """Sets the column with that name in any case for a string, and what an astropy ``Table`` sets for any other index."""
        if isinstance(index, str):
            index = index.upper()
        super().__setitem__(index, value)

    def __getattr__(self, name):
        """Returns the column with that name in any case. Python calls this only for a name that isn't an attribute of the table."""
        # self.columns doesn't exist yet while the table is being made
        if name.upper() in self.__dict__.get("columns", {}):
            return self[name]
        raise AttributeError(f"LineMask has no attribute or column {name!r}")

    @classmethod
    def load(cls, path) -> LineMask:
        """
        Loads a line mask from a ``.mask.fits`` file.

        Parameters
        ----------
        path : str or Path
            The path of the file.

        Returns
        -------
        LineMask
            The line mask, with the primary header's values as its ``meta``.
        """
        with fits.open(path) as hdul:
            header = hdul[0].header
            lines = hdul["LINES"].data
            meta = {key: value for key, value in header.items() if key not in _STRUCTURAL_KEYWORDS}
            # FITS data is big-endian, which Numba can't read.
            columns = {name: lines[name].astype(float) for name in lines.names}
            return cls(columns, meta=meta)

    def save(self, path) -> None:
        """
        Saves the line mask to a ``.mask.fits`` file, making its directory if needed.

        Parameters
        ----------
        path : str or Path
            The path of the file.
        """
        header = fits.Header()
        for key, value in self.meta.items():
            header[f"HIERARCH {key}"] = value
        units = {"CENTER": "um", "LINE_WIDTH": "km/s"}
        columns = [
            fits.Column(name=name, format="D", unit=units.get(name), array=self[name].data)
            for name in self.colnames
        ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        hdul = fits.HDUList(
            [fits.PrimaryHDU(header=header), fits.BinTableHDU.from_columns(columns, name="LINES")],
        )
        hdul.writeto(path, overwrite=True)


def _calc_local_continuum(
    spline: CubicSpline,
    extrema: np.ndarray,
    centers: np.ndarray,
    max_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the local continuum of each line, the lower of the fluxes at the ends of its left and right wings, and the wavelengths of those two ends.

    On each side, the wing runs from the line's center out to the nearest root of the spline's
    slope in ``extrema``, ``max_distance`` from the center or the end of the spectrum, whichever is
    nearest.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the flux.
    extrema : np.ndarray
        The roots of the spline's slope, with the two ends of the spectrum, in increasing order.
    centers : np.ndarray
        The line centers.
    max_distance : float
        The farthest distance in m/s from a line's center that each wing runs to.

    Returns
    -------
    continuum : np.ndarray
        The local continuum of each line, in the unit of the spline's flux.
    left_wave : np.ndarray
        The wavelength on each line's left wing where its continuum is taken.
    right_wave : np.ndarray
        The wavelength on each line's right wing where its continuum is taken.
    """
    left_ends = extrema[np.searchsorted(extrema, centers, side="left") - 1]
    right_ends = extrema[np.searchsorted(extrema, centers, side="right")]
    left_ends = np.maximum(left_ends, centers * (1 - max_distance / scipy.constants.c))
    right_ends = np.minimum(right_ends, centers * (1 + max_distance / scipy.constants.c))
    continuum = np.minimum(spline(left_ends), spline(right_ends))
    return continuum, left_ends, right_ends


def _convolve_order(
    spline: CubicSpline,
    wave: np.ndarray,
    order_values: dict,
    pad: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns a spectrum convolved with a Gaussian whose FWHM is an order's median Zemax resolution, from ``pad`` below the order's ``wave_min`` to ``pad`` above its ``wave_max``.

    The Gaussian's FWHM is the wavelength over the order's median resolution, a velocity. The
    spline is evaluated on a grid uniform in log wavelength, reaching ``_KERNEL_HALF_WIDTH_SIGMAS``
    Gaussian sigmas past each end of the returned range, with the smallest step in log wavelength
    of the spectrum's samples there. It is convolved with the Gaussian sampled out to
    ``_KERNEL_HALF_WIDTH_SIGMAS`` sigmas, which leaves the returned range.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the spectrum at its native resolution, with wavelengths in microns.
    wave : np.ndarray
        The wavelengths in microns of the spectrum's samples, in increasing order. They must cover
        the order with its padding.
    order_values : dict
        The order's entry of ``SPECTRAL_RESOLUTIONS``.
    pad : float
        How far in m/s past each end of the order the convolved spectrum reaches.

    Returns
    -------
    grid : np.ndarray
        The wavelengths of the convolved spectrum in microns, uniform in log wavelength.
    convolved : np.ndarray
        The convolved spectrum, in the unit of the spline's flux.
    """
    sigma = scipy.constants.c / order_values["median"] / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    half_width = _KERNEL_HALF_WIDTH_SIGMAS * sigma / scipy.constants.c
    log_min = np.log(order_values["wave_min"]) - pad / scipy.constants.c - half_width
    log_max = np.log(order_values["wave_max"]) + pad / scipy.constants.c + half_width
    log_wave = np.log(wave[(wave >= np.exp(log_min)) & (wave <= np.exp(log_max))])
    step = np.min(np.diff(log_wave))
    grid = np.exp(np.arange(log_min, log_max, step))
    Nhalf = int(np.ceil(half_width / step))
    kernel_velocity = np.arange(-Nhalf, Nhalf + 1) * step * scipy.constants.c
    kernel = np.exp(-0.5 * (kernel_velocity / sigma) ** 2)
    convolved = np.convolve(spline(grid), kernel / kernel.sum(), mode="valid")
    return grid[Nhalf:-Nhalf], convolved


def _calc_asymmetry(
    spline: CubicSpline,
    centers: np.ndarray,
    continuum: np.ndarray,
    left_wave: np.ndarray,
    right_wave: np.ndarray,
) -> np.ndarray:
    """
    Returns the asymmetry of each line about its center, 0 for a symmetric line and NaN for a line whose center isn't below its continuum.

    The asymmetry is the integral of the antisymmetric part of the continuum-normalized profile
    over the integral of the symmetric part's absorption, from the center out to
    :func:`_calc_symmetry_half_width`, with the trapezoid rule at 200 distances.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the flux.
    centers : np.ndarray
        The line centers.
    continuum : np.ndarray
        The local continuum of each line.
    left_wave : np.ndarray
        The wavelength on each line's left wing where its continuum is taken.
    right_wave : np.ndarray
        The wavelength on each line's right wing where its continuum is taken.

    Returns
    -------
    np.ndarray
        The asymmetry of each line.
    """
    # The wavelength offsets from each line's center in microns
    symmetry_half_width = _calc_symmetry_half_width(
        spline,
        centers,
        continuum,
        left_wave,
        right_wave,
    )
    offset = np.linspace(0.0, 1.0, 200) * symmetry_half_width[:, None]
    f_red = spline(centers[:, None] + offset) / continuum[:, None]
    f_blue = spline(centers[:, None] - offset) / continuum[:, None]
    f_sym = 0.5 * (f_red + f_blue)
    f_asym = 0.5 * (f_red - f_blue)
    return np.trapezoid(np.abs(f_asym), offset, axis=1) / np.trapezoid(
        np.abs(1.0 - f_sym),
        offset,
        axis=1,
    )


def _measure_convolved_lines(
    spline: CubicSpline,
    wave: np.ndarray,
    minima: np.ndarray,
    min_prominence: float,
    max_continuum_distance: float,
    max_match_distance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Returns the native minima that are lines in the spectrum :math:`\tilde F` convolved with the Gaussian of the median Zemax resolution of their order, with the depth, asymmetry, prominence, FWHM, tilt and local continuum of each in :math:`\tilde F`.

    Each minimum is looked at in one order of ``_RESOLUTION_FIBER``: of the orders whose range,
    widened by ``max_match_distance``, holds it, the one whose middle is nearest it. A minimum in
    no order is dropped. The order's spectrum is convolved (:func:`_convolve_order`) far enough
    past its ends to hold every continuum search and tilt window of its lines.

    The minima of :math:`\tilde F` whose prominence, divided by their local continuum
    (:func:`_calc_local_continuum`, at the nearest minimum or maximum of :math:`\tilde F` that is
    kept), is below ``min_prominence`` are small ripples. Each is dropped with a maximum next to it
    (:func:`_drop_minima`), and the prominences are measured again and the minima below
    ``min_prominence`` dropped again, until there are none. A native minimum is a line when a kept
    minimum of :math:`\tilde F` is within ``max_match_distance`` of it.

    Every quantity is measured about the line's center, with the local continuum
    :math:`\tilde F_c`: the lower of the fluxes of :math:`\tilde F` at the nearest kept maximum on
    each side, or ``max_continuum_distance`` from the center. The depth is
    :math:`1 - \tilde F(\lambda_0)/\tilde F_c`, the asymmetry is :func:`_calc_asymmetry` and the
    FWHM :func:`_calc_fwhm`. The prominence is the topographic prominence of the kept minimum of
    :math:`\tilde F` nearest the center among the kept minima and maxima, divided by
    :math:`\tilde F_c`. The tilt is :func:`calc_line_tilt` with the line's FWHM in
    :math:`\tilde F` as its observed FWHM.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the spectrum at its native resolution, with wavelengths in microns.
    wave : np.ndarray
        The wavelengths in microns of the spectrum's samples, in increasing order.
    minima : np.ndarray
        The minima of the spline in microns, in increasing order.
    min_prominence : float
        The smallest prominence of a minimum of the convolved spectrum, relative to its local
        continuum, that isn't a small ripple. 0 keeps every minimum.
    max_continuum_distance : float
        The farthest distance in m/s from a line's center at which its local continuum is looked
        for on each side.
    max_match_distance : float
        The farthest distance in m/s between a native minimum and a kept minimum of the convolved
        spectrum for the native minimum to be a line, and how far past an order's ends it can be
        and still be looked at in that order.

    Returns
    -------
    centers : np.ndarray
        The line centers in microns, in increasing order.
    depth : np.ndarray
        The depth of each line below its continuum in the convolved spectrum.
    asymmetry : np.ndarray
        The asymmetry of each line in the convolved spectrum, NaN for a line whose center isn't
        below its continuum.
    prominence : np.ndarray
        The prominence of each line relative to its continuum in the convolved spectrum.
    line_width : np.ndarray
        The FWHM of each line in km/s in the convolved spectrum, NaN where it can't be measured.
    tilt : np.ndarray
        The tilt of each line in the convolved spectrum, NaN for a line whose FWHM is NaN.
    continuum : np.ndarray
        The local continuum :math:`\tilde F_c` of each line in the convolved spectrum, in the unit
        of the spline's flux.
    """
    orders = list(SPECTRAL_RESOLUTIONS[_RESOLUTION_FIBER].values())
    wave_min = np.array([order_values["wave_min"] for order_values in orders])
    wave_max = np.array([order_values["wave_max"] for order_values in orders])
    reach = 1.0 + max_match_distance / scipy.constants.c
    holds = (minima[:, None] >= wave_min / reach) & (minima[:, None] <= wave_max * reach)
    distance = np.where(holds, np.abs(minima[:, None] - 0.5 * (wave_min + wave_max)), np.inf)
    line_order = np.argmin(distance, axis=1)
    in_any_order = np.any(holds, axis=1)

    results = []
    for j, order_values in enumerate(orders):
        order_minima = minima[in_any_order & (line_order == j)]
        if len(order_minima) == 0:
            continue
        # A FWHM is measured within max_continuum_distance on each side, so a tilt window reaches
        # at most 2 _TILT_WINDOW_WIDTHS max_continuum_distance from its line.
        pad = 2 * _TILT_WINDOW_WIDTHS * max_continuum_distance + max_match_distance
        grid, convolved = _convolve_order(spline, wave, order_values, pad)
        convolved_spline = CubicSpline(grid, convolved)
        roots = np.unique(convolved_spline.derivative().roots(extrapolate=False))
        roots = roots[np.isfinite(roots)]
        is_bottom = convolved_spline(roots, 2) > 0
        bottoms = roots[is_bottom]
        tops = roots[~is_bottom]

        # Drop the convolved minima less prominent than min_prominence, with their maxima, until every
        # minimum left is at least that prominent. The prominence is that of a peak of the negated
        # flux at the extrema and the two ends, which scipy finds by walking out to the first lower
        # minimum.
        while True:
            extrema = np.concatenate(
                [[grid[0]], np.sort(np.concatenate([bottoms, tops])), [grid[-1]]],
            )
            bottom_continuum = _calc_local_continuum(
                convolved_spline,
                extrema,
                bottoms,
                max_continuum_distance,
            )[0]
            terrain = -convolved_spline(extrema)
            bottom_index = np.searchsorted(extrema, bottoms)
            bottom_prominence = scipy.signal.peak_prominences(terrain, bottom_index)[0]
            small = bottom_prominence / bottom_continuum < min_prominence
            if not np.any(small):
                break
            bottoms, tops = _drop_minima(convolved_spline, bottoms, tops, small)

        # A native minimum is a line when a kept convolved minimum is within max_match_distance of it
        nearest = np.clip(np.searchsorted(bottoms, order_minima), 1, len(bottoms) - 1)
        is_left_nearer = np.abs(bottoms[nearest - 1] - order_minima) < np.abs(
            bottoms[nearest] - order_minima,
        )
        nearest = np.where(is_left_nearer, nearest - 1, nearest)
        found = (
            np.abs(bottoms[nearest] - order_minima) / order_minima * scipy.constants.c
            <= max_match_distance
        )
        order_centers = order_minima[found]

        # The continuum of each line is taken at the kept maxima, or the ends of the range
        top_extrema = np.concatenate([[grid[0]], tops, [grid[-1]]])
        continuum, left_wave, right_wave = _calc_local_continuum(
            convolved_spline,
            top_extrema,
            order_centers,
            max_continuum_distance,
        )
        order_depth = 1 - convolved_spline(order_centers) / continuum
        order_asymmetry = _calc_asymmetry(
            convolved_spline,
            order_centers,
            continuum,
            left_wave,
            right_wave,
        )
        order_prominence = bottom_prominence[nearest[found]] / continuum
        order_width = _calc_fwhm(convolved_spline, order_centers, continuum, left_wave, right_wave)
        has_width = np.isfinite(order_width)
        order_tilt = np.full(len(order_centers), np.nan)
        order_tilt[has_width] = calc_line_tilt(
            grid,
            convolved,
            order_centers[has_width],
            1e3 * order_width[has_width],
        )
        results.append(
            (
                order_centers,
                order_depth,
                order_asymmetry,
                order_prominence,
                order_width,
                order_tilt,
                continuum,
            ),
        )

    centers, depth, asymmetry, prominence, line_width, tilt, continuum = (
        np.concatenate(values) for values in zip(*results)
    )
    order = np.argsort(centers)
    return (
        centers[order],
        depth[order],
        asymmetry[order],
        prominence[order],
        line_width[order],
        tilt[order],
        continuum[order],
    )


def _drop_minima(
    spline: CubicSpline,
    bottoms: np.ndarray,
    tops: np.ndarray,
    drop: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the minima and maxima of a spectrum left after dropping some minima, each with a maximum next to it.

    Between two neighboring minima left, or a minimum and an end of the spectrum, only the highest
    maximum is kept.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the flux.
    bottoms : np.ndarray
        The minima, in increasing order.
    tops : np.ndarray
        The maxima, in increasing order.
    drop : np.ndarray
        Whether each minimum is dropped.

    Returns
    -------
    bottoms : np.ndarray
        The minima left.
    tops : np.ndarray
        The maxima left.
    """
    bottoms = bottoms[~drop]
    gap = np.searchsorted(bottoms, tops)
    order = np.lexsort((-spline(tops), gap))
    first_of_gap = np.unique(gap[order], return_index=True)[1]
    tops = np.sort(tops[order[first_of_gap]])
    return bottoms, tops


def _calc_fwhm(
    spline: CubicSpline,
    centers: np.ndarray,
    continuum: np.ndarray,
    left_wave: np.ndarray,
    right_wave: np.ndarray,
) -> np.ndarray:
    """
    Returns the full width of each line at half its depth, or NaN for a line that doesn't reach half its depth on both sides.

    The half depth is the flux halfway between the line's center and its local continuum. On each
    side, the spline is evaluated from the center out to the point where the continuum is taken, in
    steps of ``_CONTINUUM_STEP``. The velocity of the half depth is interpolated linearly between
    the first step whose flux reaches it and the step before, so a dropped small minimum farther
    out on the wing doesn't change it. It is NaN when no step reaches it, or when the center does.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the flux.
    centers : np.ndarray
        The line centers.
    continuum : np.ndarray
        The local continuum of each line.
    left_wave : np.ndarray
        The wavelength on each line's left wing where its continuum is taken.
    right_wave : np.ndarray
        The wavelength on each line's right wing where its continuum is taken.

    Returns
    -------
    np.ndarray
        The FWHM of each line in km/s.
    """
    half_flux = 0.5 * (spline(centers) + continuum)
    fwhm = np.zeros(len(centers))
    for i, center in enumerate(centers):
        for end in (left_wave[i], right_wave[i]):
            end_velocity = (end / center - 1) * scipy.constants.c
            steps = np.arange(0.0, abs(end_velocity), _CONTINUUM_STEP)
            velocity = np.append(steps, abs(end_velocity))
            wing = center * (1 + np.sign(end_velocity) * velocity / scipy.constants.c)
            wing_flux = spline(wing)
            # The wing can hold the dropped small minima, so the flux needn't rise all the way; the
            # half depth is the first step that reaches it, interpolated from the step before
            above = np.flatnonzero(wing_flux >= half_flux[i])
            # No step reaches the half depth, or the center already does when the line isn't below its continuum
            if len(above) == 0 or above[0] == 0:
                fwhm[i] = np.nan
                continue
            j = above[0]
            fwhm[i] += np.interp(half_flux[i], wing_flux[j - 1 : j + 1], velocity[j - 1 : j + 1])
    return fwhm / 1e3


def _calc_symmetry_half_width(
    spline: CubicSpline,
    centers: np.ndarray,
    continuum: np.ndarray,
    left_wave: np.ndarray,
    right_wave: np.ndarray,
) -> np.ndarray:
    """
    Returns the distance in microns from each line's center out to which its asymmetry is measured, the nearer of the two points where the flux on either side first rises to the local continuum, or NaN for a line whose center isn't below it.

    On each side, the spline is solved for the continuum between the center and the point where the
    continuum is taken, and the solution nearest the center is where the flux first reaches it. The
    local continuum is the lower of the fluxes at the two points, so the side whose point holds it
    reaches it there at the latest, and the other side reaches it sooner or at its own point. The
    flux on both sides stays at or below the continuum out to the returned distance.

    Parameters
    ----------
    spline : CubicSpline
        The cubic spline of the flux.
    centers : np.ndarray
        The line centers.
    continuum : np.ndarray
        The local continuum of each line.
    left_wave : np.ndarray
        The wavelength on each line's left wing where its continuum is taken.
    right_wave : np.ndarray
        The wavelength on each line's right wing where its continuum is taken.

    Returns
    -------
    np.ndarray
        The distance in microns of each line's asymmetry range.
    """
    half_width = np.full(len(centers), np.nan)
    # The center isn't below the continuum, so the line has no range
    is_below = spline(centers) < continuum
    for i in np.flatnonzero(is_below):
        center = centers[i]
        side_width = []
        for end in (left_wave[i], right_wave[i]):
            # The cubic pieces of the spline between the center and the continuum point
            lo, hi = min(center, end), max(center, end)
            first = np.searchsorted(spline.x, lo, side="right") - 1
            last = np.searchsorted(spline.x, hi, side="left")
            piece = PPoly(spline.c[:, first:last], spline.x[first : last + 1])
            crossings = piece.solve(continuum[i], extrapolate=False)
            crossings = crossings[(crossings > lo) & (crossings < hi)]
            # The continuum point itself when the flux reaches the continuum nowhere sooner
            nearest = (
                end if len(crossings) == 0 else crossings[np.argmin(np.abs(crossings - center))]
            )
            side_width.append(abs(nearest - center))
        half_width[i] = min(side_width)
    return half_width


def find_stellar_lines(
    wave: np.ndarray,
    flux: np.ndarray,
    min_prominence: float = 0.01,
    max_continuum_distance: float = _MAX_CONTINUUM_DISTANCE,
    max_match_distance: float = _MAX_MATCH_DISTANCE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Finds the absorption lines of a very high resolution spectrum that are lines at the HISPEC resolution, and returns their centers and their depths, asymmetries, prominences, widths, tilts and local continua at the HISPEC resolution.

    The SED stays in the spectrum, as it does in the observed spectrum.

    The spectrum is interpolated with a cubic spline on its own samples. A line's center is a
    minimum of the spline, a root of its first derivative where its second derivative is positive.
    A weaker line on a stronger line's wing that makes no minimum of its own isn't found. Only the
    centers come from the spectrum at its native resolution. Everything else is measured in the
    spectrum convolved, in each order, with a Gaussian of the order's median Zemax resolution in
    fiber 1 (:func:`_measure_convolved_lines`), as the CCF sees the lines.

    In the convolved spectrum, every minimum has its own local continuum
    (:func:`_calc_local_continuum`): the lower of the fluxes at the ends of its left and right wings.
    Each wing runs from the minimum to the nearest minimum or maximum that is kept,
    ``max_continuum_distance`` or the end of the convolved range, whichever is nearest. A minimum's
    prominence is its topographic prominence divided by its local continuum: on each side, the
    highest flux of the maxima between the minimum and the first lower minimum (or the end of the
    range), and of those two the lower, minus the flux at the minimum. The minima whose prominence
    is below ``min_prominence`` are small ripples, not lines. Each is dropped with a maximum next to
    it: between two minima that are left, or a minimum and an end of the range, only the highest
    maximum is kept (:func:`_drop_minima`). Dropping a minimum can change the continuum and
    prominence of the minima next to it, so the prominences are measured again and the minima below
    ``min_prominence`` dropped again, until there are none.

    A native minimum is a line only if a kept minimum of the convolved spectrum is within
    ``max_match_distance`` of it. This drops the minima of lines that blend into a neighbor at the
    HISPEC resolution, the small ripples, and every minimum outside the HISPEC orders. The CCF picks
    the lines it uses among the rest with :func:`filter_lines`.

    Each line's values are measured about its center with its local continuum in the convolved
    spectrum, taken at the kept maxima, so the wing of a line runs past the small ripples on it. The
    depth is 1 minus the convolved flux at the center divided by the local continuum. The prominence
    is that of the kept convolved minimum nearest the center. A single line is symmetric about its center, so at the same distance on either side
    its flux is the same. A line whose sides don't match is several lines blended into one minimum,
    or sits on the wing of a neighbor. With :math:`f` the convolved flux divided by the line's local
    continuum in the convolved spectrum and :math:`\lambda_0` the center, the profile at a distance
    :math:`x` splits into a symmetric part
    :math:`f_\mathrm{sym}(x) = [f(\lambda_0 + x) + f(\lambda_0 - x)] / 2` and an antisymmetric part
    :math:`f_\mathrm{asym}(x) = [f(\lambda_0 + x) - f(\lambda_0 - x)] / 2`. The asymmetry is the
    integral of :math:`|f_\mathrm{asym}|` over the integral of :math:`|1 - f_\mathrm{sym}|`, both
    from 0 out to where the flux on either side first rises to the local continuum
    (:func:`_calc_symmetry_half_width`), so the wing of the side above the continuum is left out. It
    is 0 for a symmetric line and at most 1, and NaN for a line whose center isn't below its
    continuum. The tilt is :func:`calc_line_tilt`, with the line's width in the convolved spectrum as
    its observed FWHM.

    A line's width is its FWHM (:func:`_calc_fwhm`), the distance in km/s between the points on
    either side where the flux is halfway between the center and the local continuum. For a
    Gaussian line it is 2.355 times the Gaussian sigma. On each side it is the first point going
    out from the center. It is NaN when the flux doesn't get to halfway on both sides, as for a
    small line on the wing of a deep one.

    ``max_continuum_distance`` and ``max_match_distance`` are velocities, so the lines don't depend
    on the sampling as long as it resolves them.

    Parameters
    ----------
    wave : np.ndarray
        The wavelengths of the spectrum in microns, in strictly increasing order. They must cover
        every HISPEC order of ``SPECTRAL_RESOLUTIONS`` with its padding (see
        :func:`_measure_convolved_lines`).
    flux : np.ndarray
        The flux of the spectrum, in any unit.
    min_prominence : float
        The smallest prominence of a minimum of the convolved spectrum, relative to its local
        continuum, that isn't a small ripple. 0 keeps every minimum.
    max_continuum_distance : float
        The farthest distance in m/s from a line's center at which its local continuum is looked
        for on each side.
    max_match_distance : float
        The farthest distance in m/s between a minimum and a kept minimum of the convolved spectrum
        for the minimum to be a line.

    Returns
    -------
    centers : np.ndarray
        The line centers in microns, in increasing order.
    depths : np.ndarray
        The depths of the lines below their local continuum in the convolved spectrum.
    asymmetry : np.ndarray
        The asymmetry of each line about its center in the convolved spectrum, 0 for a symmetric
        line.
    prominence : np.ndarray
        The prominence of each line relative to its local continuum in the convolved spectrum.
    line_width : np.ndarray
        The FWHM of each line in km/s in the convolved spectrum, NaN where it can't be measured.
    tilt : np.ndarray
        The tilt of each line in the convolved spectrum, NaN where its FWHM can't be measured.
    continuum : np.ndarray
        The local continuum of each line in the convolved spectrum, in the unit of ``flux``.
    """
    # The minima are where the spline's slope is zero and its curvature is positive. Where the slope
    # is zero over a whole interval, roots() returns the interval's start followed by a NaN, so the
    # NaNs are dropped.
    spline = CubicSpline(wave, flux)
    roots = np.unique(spline.derivative().roots(extrapolate=False))
    roots = roots[np.isfinite(roots)]
    minima = roots[spline(roots, 2) > 0]
    return _measure_convolved_lines(
        spline,
        wave,
        minima,
        min_prominence,
        max_continuum_distance,
        max_match_distance,
    )


def filter_blended_lines(
    line_mask: LineMask,
    vsini: float,
    max_blend_ratio: float | None,
    min_depth: float | None,
    max_asymmetry: float | None,
    max_line_width: float | None = np.inf,
    min_prominence: float | None = 0.0,
    min_line_sep: float = 0.0,
) -> LineMask:
    r"""
    Returns the lines of a mask that are neither small ripples, close to another line, blended, shallow, asymmetric nor wide.

    The lines whose prominence is below ``min_prominence`` are dropped first, so that a small ripple
    on another line's wing doesn't count as a neighbor in the separation cut or the blend test.

    Of every two neighboring lines closer than ``min_line_sep``, both are rejected, whatever their
    depths. Like the blend test, the separation cut is applied among all the remaining lines of the
    mask, so a neighbor that a later cut rejects still rejects a line.

    The blend test models each line as a Gaussian as it is observed. A line's observed FWHM is
    :math:`W = \sqrt{w^2 + (v \sin i)^2}`, with :math:`w` its ``LINE_WIDTH``. For a PHOENIX mask,
    ``LINE_WIDTH`` is already measured at the HISPEC resolution, so vsini is the only broadening
    left. Convolving a Gaussian line keeps its area, so its
    observed depth is its depth times :math:`w / W`. A neighbor
    :math:`j` at a distance :math:`\Delta v` blends line :math:`i` when its modeled absorption at
    the near half maximum of line :math:`i`,

    .. math::

        P_j \frac{w_j}{W_j} \exp\left(-4 \ln 2 \, \frac{\max(|\Delta v| - W_i / 2, 0)^2}{W_j^2}\right),

    is more than ``max_blend_ratio`` times the observed depth of line :math:`i`,
    :math:`d_i w_i / W_i`. :math:`P_j` is the neighbor's prominence, its depth without the wing of
    a deeper line it may sit on (see :func:`find_stellar_lines`), so a small ripple on the wing of a
    deep line doesn't blend it, and :math:`d_i` is the line's weight. The neighbors are looked for
    within ``_BLEND_SEARCH_DISTANCE``. The blends are found among all the remaining lines of the mask,
    before the lines shallower than ``min_depth``, more asymmetric than ``max_asymmetry`` or wider
    than ``max_line_width`` are dropped, so that a neighbor that can't be used itself still rejects
    a line. An asymmetric line (see :func:`find_stellar_lines`) is several lines blended into one
    minimum.

    A line or neighbor whose width is NaN rejects the line. Each cut is skipped when the mask
    doesn't have the column it needs: the prominence cut without ``PROMINENCE``, the asymmetry cut
    without ``ASYMMETRY``, and the blend test and width cut without ``LINE_WIDTH``. Without
    ``PROMINENCE``, the blend test takes a neighbor's weight as its prominence.

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths, with its lines in increasing order of
        ``CENTER``.
    vsini : float
        The projected rotation velocity of the star in m/s, which broadens every line in the
        observed spectrum beyond its ``LINE_WIDTH``.
    max_blend_ratio : float or None
        The largest modeled absorption of a neighbor at a line's near half maximum, as a fraction of
        the line's observed depth, for which the line still counts as unblended. ``None`` or
        ``np.inf`` turns the test off.
    min_depth : float or None
        The smallest weight of a line that is kept. ``None`` or 0 turns the cut off.
    max_asymmetry : float or None
        The largest asymmetry of a line that is kept, 0 for a symmetric line. ``None`` or
        ``np.inf`` turns the cut off.
    max_line_width : float or None
        The largest FWHM in km/s of a line that is kept (see :func:`find_stellar_lines`).
        ``None`` or ``np.inf`` turns the cut off.
    min_prominence : float or None
        The smallest prominence of a line that is kept. ``None`` or 0 turns the cut off.
    min_line_sep : float
        The smallest distance in m/s from a line to its nearest neighbor for which the line is
        kept. 0 turns the cut off.

    Returns
    -------
    LineMask
        The rows of ``line_mask`` whose lines are kept.
    """
    if min_prominence is not None and "PROMINENCE" in line_mask.colnames:
        line_mask = line_mask[line_mask["PROMINENCE"] >= min_prominence]

    centers = line_mask["CENTER"].data
    depths = line_mask["WEIGHT"].data
    keep = np.ones(len(line_mask), dtype=bool)
    if min_depth is not None:
        keep &= depths >= min_depth

    # Both lines of every neighboring pair closer than min_line_sep
    separation = np.diff(centers) / centers[:-1] * scipy.constants.c
    is_close = separation < min_line_sep
    keep &= ~(np.r_[is_close, False] | np.r_[False, is_close])

    if "LINE_WIDTH" in line_mask.colnames:
        if "PROMINENCE" in line_mask.colnames:
            prominences = line_mask["PROMINENCE"].data
        else:
            prominences = depths
        width = 1e3 * line_mask["LINE_WIDTH"].data
        observed_width = np.sqrt(width**2 + vsini**2)
        observed_prominence = prominences * width / observed_width
        observed_depth = depths * width / observed_width

        # The largest modeled absorption of a neighbor at each line's near half maximum
        if max_blend_ratio is not None:
            lo = np.searchsorted(
                centers,
                centers * (1 - _BLEND_SEARCH_DISTANCE / scipy.constants.c),
            )
            hi = np.searchsorted(
                centers,
                centers * (1 + _BLEND_SEARCH_DISTANCE / scipy.constants.c),
            )
            neighbor_absorption = np.zeros(len(centers))
            for i in range(len(centers)):
                neighbors = np.r_[lo[i] : i, i + 1 : hi[i]]
                if len(neighbors) == 0:
                    continue
                distance = np.abs(centers[neighbors] / centers[i] - 1) * scipy.constants.c
                reach = np.maximum(distance - 0.5 * observed_width[i], 0.0)
                neighbor_absorption[i] = np.max(
                    observed_prominence[neighbors]
                    * np.exp(-4 * np.log(2) * reach**2 / observed_width[neighbors] ** 2),
                )
            keep &= neighbor_absorption <= max_blend_ratio * observed_depth

        if max_line_width is None:
            max_line_width = np.inf
        if np.isfinite(max_line_width):
            keep &= line_mask["LINE_WIDTH"] <= max_line_width

    if max_asymmetry is not None and "ASYMMETRY" in line_mask.colnames:
        keep &= line_mask["ASYMMETRY"] <= max_asymmetry
    return line_mask[keep]


def calc_line_tilt(
    wave: np.ndarray,
    flux: np.ndarray,
    centers: np.ndarray,
    observed_width: np.ndarray,
) -> np.ndarray:
    r"""
    Returns the tilt of each line in a spectrum broadened as it is observed.

    The spectrum is interpolated with a cubic spline. Each line's window runs ``_TILT_WINDOW_WIDTHS``
    times its observed FWHM :math:`W` on either side of its center :math:`\lambda_0`, from
    :math:`\lambda_0 - h` to :math:`\lambda_0 + h`. A straight line is fit to the spline over the
    whole window by least squares, so its change in flux across the window is
    :math:`s = (3 / h^2) \int (\lambda - \lambda_0) F \, d\lambda`, taken exactly from the spline's
    antiderivatives. With :math:`F_-`, :math:`F_+` and :math:`F_0` the flux at the window's two edges
    and at the center, the tilt is

    .. math::

        \frac{|s|}{(F_- + F_+) / 2 - F_0},

    the slope across the window relative to the line's depth below the edges' average. A symmetric
    dip doesn't change the fit's slope, so the tilt measures only what slopes under the line, such
    as the wing of a neighbor, which a Gaussian fit to its CCF can't follow. The tilt is ``np.inf``
    when the center isn't below the edges' average.

    Parameters
    ----------
    wave : np.ndarray
        The wavelengths of the broadened spectrum in microns, in strictly increasing order.
    flux : np.ndarray
        The broadened spectrum, in any unit.
    centers : np.ndarray
        The centers of the lines in microns, at the same velocity as ``wave``, with their windows
        within its range.
    observed_width : np.ndarray
        The observed FWHM of each line in m/s.

    Returns
    -------
    np.ndarray
        The tilt of each line.
    """
    spline = CubicSpline(wave, flux)
    first_integral = spline.antiderivative()
    second_integral = first_integral.antiderivative()
    # The half width h of each line's window in microns, and its two edges
    half_width = _TILT_WINDOW_WIDTHS * observed_width / scipy.constants.c * centers
    lo = centers - half_width
    hi = centers + half_width
    # The integral of (wave - center) * flux over the window, by parts
    moment = half_width * (first_integral(hi) + first_integral(lo)) - (
        second_integral(hi) - second_integral(lo)
    )
    # The least-squares fit's change in flux across the window
    flux_change = 3.0 * moment / half_width**2
    depth = 0.5 * (spline(lo) + spline(hi)) - spline(centers)
    # A center that isn't below the window's edges is no dip, so its tilt is infinite
    tilt = np.full(len(centers), np.inf)
    is_dip = depth > 0
    tilt[is_dip] = np.abs(flux_change[is_dip]) / depth[is_dip]
    return tilt


def drop_lines_off_usable_pixels(
    line_mask: LineMask,
    wave: np.ndarray,
    good: np.ndarray,
    vel_min: float,
    vel_max: float,
    line_width: float,
) -> LineMask:
    """
    Returns the lines of one echelle order that stay on usable pixels at every velocity in a range.

    A line's reach is the wavelengths that its edges, its center plus or minus half of
    ``line_width``, cover as the line moves from ``vel_min`` to ``vel_max``. The usable pixels are
    the good pixels of the order, without the ``ORDER_EDGE_PIXELS`` at each end. A line is kept only
    if every pixel from the one at or just below its reach to the one at or just above it is usable,
    so the CCF never reads the spectrum past the order's edges or across a bad pixel, and one
    pixel off is enough to drop the line.

    Parameters
    ----------
    line_mask : LineMask
        The lines of the order, with rest-frame centers in microns.
    wave : np.ndarray
        The wavelengths of the order's pixels in microns, of shape ``(Ncols,)``.
    good : np.ndarray
        Whether each pixel of the order is good, of shape ``(Ncols,)``.
    vel_min, vel_max : float
        The lowest and highest observed velocities of the lines in m/s, the barycentric velocity
        included.
    line_width : float
        The full width of each line in m/s (0 for delta lines).

    Returns
    -------
    LineMask
        The lines that stay on usable pixels.
    """
    wave = np.asarray(wave, dtype=float)
    usable = np.array(good, dtype=bool) & np.isfinite(wave)
    usable[:ORDER_EDGE_PIXELS] = False
    usable[-ORDER_EDGE_PIXELS:] = False
    if not np.any(usable):
        return line_mask[np.zeros(len(line_mask), dtype=bool)]
    # Only the pixels with a wavelength, in increasing wavelength.
    finite = np.isfinite(wave)
    wave, usable = wave[finite], usable[finite]
    if wave[0] > wave[-1]:
        wave, usable = wave[::-1], usable[::-1]

    half_width = 0.5 * line_width / scipy.constants.c
    centers = line_mask["CENTER"].data
    lowest = centers * (1.0 - half_width) * (1.0 + vel_min / scipy.constants.c)
    highest = centers * (1.0 + half_width) * (1.0 + vel_max / scipy.constants.c)
    # The pixel at or just below each line's lowest wavelength, and the one at or just above its highest.
    first = np.searchsorted(wave, lowest, side="right") - 1
    last = np.searchsorted(wave, highest, side="left")
    on_order = (first >= 0) & (last < len(wave))
    # The number of unusable pixels before each pixel, so the pixels first to last are all usable
    # when the count is the same after last as before first.
    n_unusable = np.concatenate([[0], np.cumsum(~usable)])
    first = first.clip(0, len(wave) - 1)
    last = last.clip(0, len(wave) - 1)
    all_usable = n_unusable[last + 1] == n_unusable[first]
    return line_mask[on_order & all_usable]


def drop_order_edge_lines(
    mask_lines: LineMask,
    w_good_min: float,
    w_good_max: float,
    v_min_m_s: float,
    v_max_m_s: float,
    vel_bc: float,
    line_width_m_s: float,
) -> LineMask:
    """
    Returns the lines of an order's mask that stay inside the order's usable wavelength range at
    every velocity of the CCF grid.

    A line is kept only if its full width, shifted to the lowest and to the highest velocity of the
    grid, lies within ``[w_good_min, w_good_max]``. A line that runs off the order somewhere on the
    grid would add to the CCF at some velocities and not at others, which puts a step in the CCF.
    This holds for every ``chunk_mode``.

    Parameters
    ----------
    mask_lines : LineMask
        The order's mask lines, with rest-frame centers in microns.
    w_good_min, w_good_max : float
        The usable wavelength range of the order in microns.
    v_min_m_s, v_max_m_s : float
        The lowest and highest velocities of the CCF grid in m/s.
    vel_bc : float
        The barycentric velocity in m/s; a line at velocity ``v`` is observed at
        ``center * (1 + v / c) / (1 + vel_bc / c)``.
    line_width_m_s : float
        The full width of each line in m/s (0 for delta lines).

    Returns
    -------
    LineMask
        The lines that stay inside the order.
    """
    half_width = 0.5 * line_width_m_s / scipy.constants.c
    centers = mask_lines["CENTER"].data
    lowest = (
        centers
        * (1.0 - half_width)
        * (1.0 + v_min_m_s / scipy.constants.c)
        / (1.0 + vel_bc / scipy.constants.c)
    )
    highest = (
        centers
        * (1.0 + half_width)
        * (1.0 + v_max_m_s / scipy.constants.c)
        / (1.0 + vel_bc / scipy.constants.c)
    )
    return mask_lines[(lowest >= w_good_min) & (highest <= w_good_max)]


def filter_lines(
    line_mask: LineMask,
    model,
    fiber,
    orders: list[int],
    vel_half_window: float,
    vsini: float,
    rvsys: float,
    line_width: float = 0.0,
    max_blend_ratio: float | None = 0.1,
    min_depth: float | None = 0.0,
    max_asymmetry: float | None = np.inf,
    max_tilt: float | None = np.inf,
    max_line_width: float | None = np.inf,
    min_prominence: float | None = 0.0,
    min_line_sep: float = 0.0,
) -> dict[int, LineMask]:
    """
    Returns the lines of a mask that the line-mask CCF uses in each echelle order of one fiber of a spectrum.

    The lines are filtered in each order in three steps. A line's observed wavelength is its center
    at ``rvsys``, without the barycentric velocity.

    1. :func:`filter_blended_lines` drops the lines whose prominence is below ``min_prominence``,
       and then rejects the lines closer than ``min_line_sep`` to a neighbor and the blended,
       shallow, asymmetric and wide lines, with each line broadened by ``vsini``. The widths of a PHOENIX mask are measured at the HISPEC resolution (see
       :func:`find_stellar_lines`), so they already hold the instrument's broadening. A line is shallow when its weight, its depth
       for a PHOENIX mask, is below ``min_depth``, asymmetric when its asymmetry (see
       :func:`find_stellar_lines`) is above ``max_asymmetry``, and wide when its FWHM is above
       ``max_line_width``. The prominence and asymmetry cuts are skipped when the mask has no
       ``PROMINENCE`` or ``ASYMMETRY``, and the blend test and width cut when it has no
       ``LINE_WIDTH``.
    2. The lines whose ``TILT``, measured when the mask was made (see :func:`find_stellar_lines`),
       is above ``max_tilt`` or NaN are dropped. The cut is skipped when the mask has no ``TILT``.
    3. :func:`drop_lines_off_usable_pixels` drops the lines that run off the order or onto a bad
       pixel at any observed velocity within ``rvsys`` plus or minus ``MAX_BERV_M_S +
       vel_half_window``. A good pixel has a finite wavelength, flux and error, a positive error,
       and no DQ flag, as in the CCF.

    The velocity range of step 3 depends on neither the exposure's barycentric velocity nor the
    center of the CCF grid, so a star uses the same lines at every epoch as long as its wavelength
    solution and bad pixels don't change. A CCF grid centered more than ``MAX_BERV_M_S`` from
    ``rvsys`` can still run lines off their order. The line centers and widths stay those of the
    mask.

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths.
    model : DataModel
        The L2 spectrum, with ``WAVE_FIB*`` and ``SPEC_FIB*`` and optionally ``SPEC_ERR_FIB*`` and
        ``SPEC_DQ_FIB*``.
    fiber : int or str
        The fiber, 1, 2 or 3.
    orders : list of int
        The echelle orders to filter the lines for.
    vel_half_window : float
        The half width of the CCF velocity grid in m/s.
    vsini : float
        The projected rotation velocity of the star in m/s.
    rvsys : float
        The systemic RV of the star in m/s.
    line_width : float
        The full width of each line in m/s (0 for delta lines).
    max_blend_ratio : float or None
        The largest modeled absorption of a neighbor at a line's near half maximum, as a fraction of
        the line's observed depth, for which the line still counts as unblended (see
        :func:`filter_blended_lines`). ``None`` or ``np.inf`` turns the test off.
    min_depth : float or None
        The smallest weight of a line that is kept. ``None`` or 0 turns the cut off.
    max_asymmetry : float or None
        The largest asymmetry of a line that is kept, 0 for a symmetric line. ``None`` or
        ``np.inf`` turns the cut off.
    max_tilt : float or None
        The largest tilt of a line that is kept (see :func:`calc_line_tilt`). ``None`` or ``np.inf``
        turns the cut off.
    max_line_width : float or None
        The largest FWHM in km/s of a line that is kept. ``None`` or ``np.inf`` turns the cut off.
    min_prominence : float or None
        The smallest prominence of a line that is kept. ``None`` or 0 turns the cut off.
    min_line_sep : float
        The smallest distance in m/s from a line to its nearest neighbor for which the line is
        kept (see :func:`filter_blended_lines`). 0 turns the cut off.

    Returns
    -------
    dict of int to LineMask
        The lines each order uses, for every order in ``orders``. An order's mask may be empty.
    """
    wave = np.asarray(getattr(model, f"WAVE_FIB{fiber}"), dtype=float)
    spec = np.asarray(getattr(model, f"SPEC_FIB{fiber}"), dtype=float)
    err = getattr(model, f"SPEC_ERR_FIB{fiber}", None)
    dq = getattr(model, f"SPEC_DQ_FIB{fiber}", None)
    err = np.ones_like(spec) if err is None else np.asarray(err, dtype=float)
    dq = np.zeros(spec.shape, dtype=np.uint32) if dq is None else np.asarray(dq, dtype=np.uint32)
    # A pixel with any DQ flag is bad, as in the CCF (rv_per_chunks_line_mask)
    valid = np.isfinite(wave) & np.isfinite(spec) & (dq == 0)
    # A noiseless spectrum has zero errors, which would otherwise mark every pixel bad.
    err, _ = get_noiseless_errors(
        err,
        1.0,
        valid=valid,
        noiseless=getattr(model.meta, "noiseless", None),
    )
    good = valid & np.isfinite(err) & (err > 0)

    if max_tilt is None:
        max_tilt = np.inf
    cut_tilt = np.isfinite(max_tilt) and "TILT" in line_mask.colnames

    # A line's observed wavelength at rvsys, without the barycentric velocity
    rv_factor = 1.0 + rvsys / scipy.constants.c
    centers = line_mask["CENTER"].data * rv_factor
    # How far past an order's ends a line can be and still be a neighbor of one it keeps
    reach = 1.0 + (MAX_BERV_M_S + vel_half_window + _BLEND_SEARCH_DISTANCE) / scipy.constants.c
    order_vec = list(model.make_order_vec())
    vel_min = rvsys - MAX_BERV_M_S - vel_half_window
    vel_max = rvsys + MAX_BERV_M_S + vel_half_window
    lines_by_order = {}
    for order in orders:
        row = order_vec.index(order)
        order_wave = wave[row][np.isfinite(wave[row])]
        near = (centers >= order_wave.min() / reach) & (centers <= order_wave.max() * reach)
        order_lines = line_mask[near]

        # 1. The separation, blend, depth, asymmetry and width cuts, with each line broadened by vsini
        unblended = filter_blended_lines(
            order_lines,
            vsini,
            max_blend_ratio,
            min_depth,
            max_asymmetry,
            max_line_width,
            min_prominence,
            min_line_sep,
        )

        # 2. The tilt cut, with the tilt the mask holds
        kept = unblended
        if cut_tilt:
            kept = kept[kept["TILT"] <= max_tilt]

        # 3. The lines that stay on usable pixels
        lines_by_order[order] = drop_lines_off_usable_pixels(
            kept,
            wave[row],
            good[row],
            vel_min,
            vel_max,
            line_width,
        )
    return lines_by_order


def plot_line_mask(
    line_mask: LineMask | str | Path,
    wave: np.ndarray | u.Quantity,
    flux: np.ndarray | u.Quantity,
    filtered_mask: LineMask | str | Path | None = None,
    title: str = "Line mask",
    convolved: bool = True,
) -> go.Figure:
    """
    Plots the lines of a mask over a stellar template and returns the interactive Plotly figure.

    The template is plotted in its own flux unit, with no continuum divided out. With ``convolved``,
    it is plotted convolved in each order with the Gaussian of the order's median Zemax resolution
    (:func:`_convolve_order`), as :func:`find_stellar_lines` measures the lines, and otherwise at
    its native resolution. Where two orders overlap, both are plotted. Each mask line is a vertical
    stick from its ``CONTINUUM`` down to ``CONTINUUM`` times 1 minus its weight. The weights and
    continua of a PHOENIX mask are measured in the convolved template, so a stick ends at its line's
    center in the convolved template, and is shorter than its line in the template at its native
    resolution. Hovering over the bottom of a stick shows the line's center and weight.

    Without ``filtered_mask``, every line of ``line_mask`` is red. With it, the lines of
    ``line_mask`` whose centers are in ``filtered_mask`` are red, and the others are gray. Lines of
    ``filtered_mask`` that aren't in ``line_mask`` aren't plotted. The plot does no filtering of its
    own. Make ``filtered_mask`` with :func:`filter_blended_lines`, or stack the per-order masks of
    :func:`filter_lines` with ``astropy.table.vstack``.

    Only the part of the template within the wavelength range of the mask is plotted. Write the
    figure with ``fig.write_html(path)`` or show it with ``fig.show()``. For a PHOENIX mask::

        wave, flux = get_phoenix_template(params)
        line_mask = make_line_mask_from_template(params)
        filtered_mask = filter_blended_lines(line_mask, 0.0, 0.1, 0.02, 0.075, 5.0, 0.01)
        fig = plot_line_mask(line_mask, wave, flux, filtered_mask)

    Parameters
    ----------
    line_mask : LineMask, str or Path
        The line mask or the path of its ``.mask.fits`` file, filtered or not, whose weights are the
        line depths, with a ``CONTINUUM`` column in the unit of ``flux``.
    wave : np.ndarray or astropy.units.Quantity
        The vacuum wavelengths of the template, in strictly increasing order, in microns or as a
        Quantity of any length unit. With ``convolved``, they must cover every HISPEC order of
        ``SPECTRAL_RESOLUTIONS`` and the Gaussian kernel past its ends.
    flux : np.ndarray or astropy.units.Quantity
        The flux of the template, in the unit of the mask's ``CONTINUUM``. A Quantity, such as the
        flux of :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template` for a PHOENIX mask,
        is used in its own unit.
    filtered_mask : LineMask, str, Path or None
        The lines of ``line_mask`` that are kept, as a mask or the path of its ``.mask.fits`` file.
        ``None`` plots every line of ``line_mask`` the same way.
    title : str
        The title of the figure.
    convolved : bool
        Whether to plot the template convolved to the median Zemax resolution of each order instead
        of at its native resolution.

    Returns
    -------
    go.Figure
        The figure.
    """
    if isinstance(line_mask, (str, Path)):
        line_mask = LineMask.load(line_mask)
    if isinstance(wave, u.Quantity):
        wave = wave.to_value(u.micron)
    if isinstance(flux, u.Quantity):
        flux = flux.value
    centers = line_mask["CENTER"].data
    weights = line_mask["WEIGHT"].data
    continuum = line_mask["CONTINUUM"].data
    if filtered_mask is None:
        groups = [(f"Lines ({len(centers)})", "crimson", np.ones(len(centers), dtype=bool))]
    else:
        if isinstance(filtered_mask, (str, Path)):
            filtered_mask = LineMask.load(filtered_mask)
        kept = np.isin(centers, filtered_mask["CENTER"].data)
        groups = [
            (f"Kept ({np.count_nonzero(kept)})", "crimson", kept),
            (f"Rejected ({np.count_nonzero(~kept)})", "darkgray", ~kept),
        ]

    if convolved:
        # Each order's convolved template, with a NaN between orders to break the line
        spline = CubicSpline(wave, flux)
        plot_wave = []
        plot_flux = []
        for order_values in SPECTRAL_RESOLUTIONS[_RESOLUTION_FIBER].values():
            grid, order_flux = _convolve_order(spline, wave, order_values, 0.0)
            plot_wave.extend([grid, [np.nan]])
            plot_flux.extend([order_flux, [np.nan]])
        wave = np.concatenate(plot_wave)
        flux = np.concatenate(plot_flux)
        name = "Template convolved to the HISPEC resolution"
    else:
        name = "Template"
    in_range = np.isnan(wave) | ((wave >= centers[0]) & (wave <= centers[-1]))
    wave = wave[in_range]
    flux = flux[in_range]

    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=wave.astype(np.float32),
            y=flux.astype(np.float32),
            mode="lines",
            line={"color": "black", "width": 1},
            name=name,
            hoverinfo="skip",
        ),
    )

    # One stick per line from its continuum down to continuum * (1 - weight), drawn as a single trace
    # with NaN breaks, and a hoverable dot at the bottom of each stick.
    for name, color, select in groups:
        x = centers[select]
        top = continuum[select]
        y = top * (1 - weights[select])
        fig.add_trace(
            go.Scattergl(
                x=np.repeat(x, 3),
                y=np.ravel(np.column_stack([top, y, np.full(len(x), np.nan)])),
                mode="lines",
                line={"color": color, "width": 1},
                name=name,
                legendgroup=name,
                hoverinfo="skip",
            ),
        )
        fig.add_trace(
            go.Scattergl(
                x=x,
                y=y,
                mode="markers",
                marker={"color": color, "size": 5},
                legendgroup=name,
                showlegend=False,
                customdata=weights[select],
                hovertemplate="center = %{x:.6f} um<br>weight = %{customdata:.4f}<extra></extra>",
            ),
        )

    fig.update_layout(
        title=title,
        xaxis_title="Vacuum wavelength (um)",
        yaxis_title="Flux",
        hovermode="closest",
        template="plotly_white",
    )
    return fig


def get_line_mask_path(params: dict) -> Path:
    """
    Returns the path of the line mask of a PHOENIX model in ``line_masks/stars/`` under the HISPEC DRP cache.

    The mask is ``<PHOENIX file stem>.mask.fits`` (see `~hispecdrp.utils.cache.get_cache_dir`). The
    PHOENIX spectrum is downloaded if it isn't cached.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`.

    Returns
    -------
    Path
        The path of the mask file. The file exists only once the mask has been made.
    """
    spectrum_path = download_phoenix(params)
    return Path(get_cache_dir()) / "line_masks" / "stars" / (spectrum_path.stem + ".mask.fits")


def make_line_mask_from_template(
    params: dict,
    min_prominence: float = 0.01,
    max_match_distance: float = _MAX_MATCH_DISTANCE,
    use_cached: bool = True,
) -> LineMask:
    """
    Makes the intrinsic line mask of a PHOENIX model, saves it and returns it.

    The lines are every minimum of the PHOENIX spectrum between ``_WAVE_MIN`` and ``_WAVE_MAX``, at
    its native resolution, that is within ``max_match_distance`` of a minimum at least
    ``min_prominence`` prominent of the spectrum at the median Zemax resolution of its HISPEC order
    (:func:`find_stellar_lines`). Each line's weight is its depth below its local continuum, and the
    mask also holds each line's asymmetry, prominence, width, tilt and local continuum, all measured
    in the spectrum convolved to that resolution. The continuum is in the unit of the PHOENIX flux. The SED stays in, as it does in the observed spectrum. The mask's meta holds the PHOENIX file and
    each PHOENIX parameter as ``phoenix_<name>``, with the defaults of
    :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template` for those ``params`` leaves
    out. The mask is saved at :func:`get_line_mask_path`.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_template`.
    min_prominence : float
        The smallest prominence of a minimum of the convolved spectrum, relative to its local
        continuum, that isn't a small ripple, passed to :func:`find_stellar_lines`. 0 keeps every
        minimum.
    max_match_distance : float
        The farthest distance in m/s between a minimum and a kept minimum of the convolved spectrum
        for the minimum to be a line, passed to :func:`find_stellar_lines`.
    use_cached : bool
        Whether to load the saved mask when there is one made by :func:`find_stellar_lines` with a
        ``CONTINUUM`` column, the same ``min_prominence`` and ``max_match_distance``, the current
        ``_RESOLUTION_FIBER``, ``_KERNEL_HALF_WIDTH_SIGMAS``, ``_MAX_CONTINUUM_DISTANCE``,
        ``_CONTINUUM_STEP`` and ``_TILT_WINDOW_WIDTHS``, the current definitions of the continuum,
        the asymmetry, the line width and the tilt, and the PHOENIX parameters
        in its meta, instead of making it again.

    Returns
    -------
    LineMask
        The intrinsic line mask.
    """
    path = get_line_mask_path(params)
    params = {**_DEFAULT_PHOENIX_PARAMS, **params}
    phoenix_meta = {f"phoenix_{name}": params[name] for name in _PHOENIX_PARAMS}
    if use_cached and path.exists():
        line_mask = LineMask.load(path)
        if (
            all(line_mask.meta.get(key) == value for key, value in phoenix_meta.items())
            and line_mask.meta.get("line_finder") == "find_stellar_lines"
            and line_mask.meta.get("min_prominence") == min_prominence
            and line_mask.meta.get("max_match_distance_m_s") == max_match_distance
            and line_mask.meta.get("resolution_fiber") == _RESOLUTION_FIBER
            and line_mask.meta.get("kernel_half_width_sigmas") == _KERNEL_HALF_WIDTH_SIGMAS
            and line_mask.meta.get("continuum") == _CONTINUUM_DEFINITION
            and line_mask.meta.get("asymmetry") == _ASYMMETRY_DEFINITION
            and line_mask.meta.get("max_continuum_distance_m_s") == _MAX_CONTINUUM_DISTANCE
            and line_mask.meta.get("continuum_step_m_s") == _CONTINUUM_STEP
            and line_mask.meta.get("line_width") == _LINE_WIDTH_DEFINITION
            and line_mask.meta.get("tilt_window_widths") == _TILT_WINDOW_WIDTHS
            and line_mask.meta.get("tilt") == _TILT_DEFINITION
            and "CONTINUUM" in line_mask.colnames
        ):
            return line_mask

    wave, flux = get_phoenix_template(params)
    wave = wave.to_value(u.micron)
    flux = flux.value
    keep = (wave >= _WAVE_MIN) & (wave <= _WAVE_MAX)
    centers, depths, asymmetry, prominence, line_width, tilt, continuum = find_stellar_lines(
        wave[keep],
        flux[keep],
        min_prominence,
        max_match_distance=max_match_distance,
    )

    line_mask = LineMask(
        {
            "CENTER": centers,
            "WEIGHT": depths,
            "ASYMMETRY": asymmetry,
            "PROMINENCE": prominence,
            "LINE_WIDTH": line_width,
            "TILT": tilt,
            "CONTINUUM": continuum,
        },
        meta={
            "generator": "hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template",
            "phoenix_file": path.name.removesuffix(".mask.fits"),
            **phoenix_meta,
            "wave_min_um": _WAVE_MIN,
            "wave_max_um": _WAVE_MAX,
            "line_finder": "find_stellar_lines",
            "min_prominence": min_prominence,
            "max_match_distance_m_s": max_match_distance,
            "resolution_fiber": _RESOLUTION_FIBER,
            "kernel_half_width_sigmas": _KERNEL_HALF_WIDTH_SIGMAS,
            "continuum": _CONTINUUM_DEFINITION,
            "asymmetry": _ASYMMETRY_DEFINITION,
            "max_continuum_distance_m_s": _MAX_CONTINUUM_DISTANCE,
            "continuum_step_m_s": _CONTINUUM_STEP,
            "weight": "depth 1 - F / F_c of the convolved F, F_c its local continuum",
            "line_width": _LINE_WIDTH_DEFINITION,
            "tilt_window_widths": _TILT_WINDOW_WIDTHS,
            "tilt": _TILT_DEFINITION,
        },
    )
    line_mask.save(path)
    return line_mask


def plot_line_quantities(
    mask_path,
    min_prominence,
    min_depth,
    max_asymmetry,
    max_line_width,
    max_tilt,
    path,
    title: str | None = None,
    min_line_sep: float = 0.0,
):
    """
    Plot the prominence, depth, asymmetry, width and tilt of a mask and save a PNG.

    Lines that pass ``filter_blended_lines`` and the tilt cut are drawn in color. The
    others are gray. Vertical or horizontal lines mark the cuts used by the RV recovery
    test.
    """
    import matplotlib.pyplot as plt

    line_mask = LineMask.load(mask_path)
    kept = filter_blended_lines(
        line_mask,
        vsini=0.0,
        max_blend_ratio=0.1,
        min_depth=min_depth,
        max_asymmetry=max_asymmetry,
        max_line_width=max_line_width,
        min_prominence=min_prominence,
        min_line_sep=0.0 if min_line_sep is None else float(min_line_sep),
    )
    if max_tilt is not None and np.isfinite(max_tilt) and "TILT" in kept.colnames:
        kept = kept[np.isfinite(kept["TILT"]) & (kept["TILT"] <= max_tilt)]
    kept_centers = set(np.round(np.asarray(kept["CENTER"], dtype=float), 8))
    is_kept = np.array(
        [round(float(center), 8) in kept_centers for center in line_mask["CENTER"]],
    )

    panels = [
        ("PROMINENCE", "Prominence", min_prominence, "min"),
        ("WEIGHT", "Depth", min_depth, "min"),
        ("ASYMMETRY", "Asymmetry", max_asymmetry, "max"),
        ("LINE_WIDTH", "Line width (km/s)", max_line_width, "max"),
        ("TILT", "Tilt", max_tilt, "max"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8))
    axes = axes.ravel()
    wave = np.asarray(line_mask["CENTER"], dtype=float)
    for ax, (column, label, cut, sense) in zip(axes, panels):
        if column not in line_mask.colnames:
            ax.set_visible(False)
            continue
        values = np.asarray(line_mask[column], dtype=float)
        finite = np.isfinite(values) & np.isfinite(wave)
        ax.scatter(wave[finite & ~is_kept], values[finite & ~is_kept], s=6, c="0.7", label="rejected")
        ax.scatter(wave[finite & is_kept], values[finite & is_kept], s=8, c="C0", label="kept")
        if cut is not None and np.isfinite(cut):
            ax.axhline(cut, color="C3", lw=1.0, ls="--", label=f"{sense} {cut:g}")
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[-1].set_visible(False)
    fig.suptitle(title or Path(mask_path).name)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

