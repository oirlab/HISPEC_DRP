"""
Holds stellar line masks for the line-mask CCF and builds them from PHOENIX spectra.

A line mask is a :class:`LineMask`: the vacuum center of each line in microns and its weight, the
line's depth relative to a continuum of 1. The line-mask CCF of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` sets the width of
every line with its ``mask_line_width`` parameter, so a mask stores no widths.

Whether a line is blended depends on how broad the lines are in the observed spectrum, which only
the CCF knows. So a mask keeps every line, blended or not, and the CCF picks the lines it uses in
each order with :func:`filter_lines` before it uses the mask. :func:`filter_lines` rejects the
blended, shallow and asymmetric lines with :func:`filter_blended_lines`, and the lines that run off
their order or onto a bad pixel with :func:`drop_lines_off_usable_pixels`. :func:`plot_line_mask`
plots a mask over its template and shows which lines :func:`filter_blended_lines` keeps.

Each PHOENIX model has two kinds of mask:

- The **intrinsic** mask holds every absorption line that :func:`find_stellar_lines` finds directly
  in the PHOENIX spectrum at its native, very high resolution: the line bottoms, and the lines on
  another line's wing that have no bottom of their own. :func:`make_line_mask_from_template` makes it.
- The **ccfopt** mask is an optimized mask. It records, for each line of the intrinsic mask
  and each echelle order and fiber the line was measured in, the RV that the DRP measures for that line
  alone on a spectrum simulated at zero velocity. The CCF then moves the line by that bias in that
  order, so that each line measures zero. This is circular on purpose: it removes systematics of
  single lines that the DRP does not model, such as non-Gaussian line shapes. Lines whose CCF is
  much broader than the others are left out. :func:`make_ccfopt_line_mask` makes it, from spectra
  simulated as L1 or as L0 rate maps, and the two are separate masks.

The masks are saved as ``.mask.fits`` files next to the PHOENIX download.
"""

import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np
import plotly.graph_objects as go
import scipy.constants
import scipy.signal
from astropy.io import fits
from astropy.table import vstack
from scipy.interpolate import CubicSpline
from scipy.optimize import curve_fit

from ....datamodels.dqflags import DQ_FLAGS
from ..phoenix import download_phoenix, get_phoenix_spectrum
from ..stats import get_noiseless_errors

__all__ = [
    "MAX_BERV_M_S",
    "ORDER_EDGE_PIXELS",
    "LineMask",
    "correct_line_mask_rvbias",
    "drop_lines_off_usable_pixels",
    "drop_order_edge_lines",
    "filter_blended_lines",
    "filter_lines",
    "find_stellar_lines",
    "get_line_mask_path",
    "make_ccfopt_line_mask",
    "make_line_mask_from_template",
    "plot_line_mask",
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

# Full width in m/s of the window whose largest flux sample is the continuum at a line.
_CONTINUUM_WIDTH = 225.0e3

# Line bottoms whose prominence (see find_stellar_lines) is smaller than this fraction of the
# continuum are left out of the intrinsic mask, because no CCF would use a line that shallow and a
# small ripple on another line's wing would otherwise count as a neighbor in the blend test. A line
# on another line's wing is left out when its curvature times _WING_LINE_SIGMA squared, the depth of
# a Gaussian line of that width and curvature, is smaller than this.
_MIN_DEPTH = 0.01

# Gaussian sigma in m/s of a typical line in a PHOENIX spectrum at its native resolution (the median
# is 1.06 km/s for the lines deeper than 0.1 of the 4000 K, log g 4.5 model in BSPEC).
_WING_LINE_SIGMA = 1.0e3

# The asymmetry of a line bottom compares the continuum-normalized flux on its red and blue sides
# out to this distance in m/s from the bottom (see find_stellar_lines).
_SYMMETRY_HALF_WIDTH = 2.0e3

# The default blend test, depth cut and asymmetry cut that the CCF applies to the intrinsic mask
# when it measures the line RVs for the ccfopt mask (see filter_blended_lines and
# make_ccfopt_line_mask): the distance in km/s, the largest neighbor depth as a fraction of
# the line's depth, the smallest line depth, and the largest asymmetry.
_CCFOPT_BLEND_SEPARATION = 10.0
_CCFOPT_MAX_BLEND_RATIO = 0.1
_CCFOPT_MIN_DEPTH = 0.1
_CCFOPT_MAX_ASYMMETRY = 0.01

# The default largest FWHM of a line's CCF in the ccfopt mask, in MAD standard deviations
# (1.4826 MAD) above the median FWHM of the spectrograph's lines. For the 4000 K, log g 4.5 PHOENIX
# model on noiseless L1 spectra, the BSPEC lines have a median FWHM of 3.2 km/s and a MAD standard
# deviation of 0.15 km/s, and none falls 3 of them below the median while 30 of 199 are more than 3
# above it. 3 MAD standard deviations drops those 30 BSPEC lines and 4 of 166 RSPEC lines.
_CCFOPT_MAX_FWHM = 3.0

# The MAD of normally distributed values times this is their standard deviation.
_MAD_TO_STD = 1.4826

# A line-by-line RVCCF row belongs to a mask line when its wavelength is within this many m/s of
# the line center.
_MATCH_TOLERANCE = 10.0

# Primary header keywords that FITS writes itself, and so aren't line mask metadata.
_STRUCTURAL_KEYWORDS = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "OPTIMIZED")


class LineMask:
    """
    Holds a stellar line mask: the vacuum center of each line in microns and its weight.

    The weight of a line is its depth relative to a continuum of 1. It only matters relative to the
    other lines, so identical lines may all have weight 1. Each line also has an asymmetry, 0 for
    a symmetric line, and a prominence, its depth below the flux on either side of it rather than
    below the continuum (see :func:`find_stellar_lines`). The CCF can reject the asymmetric
    lines, but every line counts as a neighbor in the blend test, with its prominence as its depth.

    An **optimized** mask has one row per line for each echelle order and fiber the line was measured
    in, so it can have more rows than the mask it was made from. Each row also has the RV bias the
    DRP measured for the line in that order and fiber, in m/s, and the same bias as a wavelength
    shift in microns. ``CENTER`` stays the original line center; the CCF puts the line at the center
    plus the wavelength bias.

    Indexing with an integer returns a dict of that line's values. Indexing with a slice, a boolean
    array or an array of indices returns a new mask with those lines and the same metadata.

    The masks are saved as FITS files ending in ``.mask.fits``. The primary HDU has no data, and its
    header holds ``OPTIMIZED`` and the metadata. The ``LINES`` table holds the columns ``CENTER``
    (microns), ``WEIGHT``, ``ASYMMETRY`` and ``PROMINENCE``, and for an optimized mask also ``RVBIAS``
    (m/s), ``WAVEBIAS`` (microns), ``ORDER`` and ``FIBER``. A file without ``ASYMMETRY`` loads with an
    asymmetry of 0 for every line, and a file without ``PROMINENCE`` loads with each line's weight as
    its prominence.

    Parameters
    ----------
    centers : np.ndarray
        The vacuum line centers in microns.
    weights : np.ndarray
        The line weights.
    rv_bias : np.ndarray or None
        The RV bias of each row in m/s, for an optimized mask.
    wave_bias : np.ndarray or None
        The RV bias of each row as a wavelength shift in microns, for an optimized mask.
    orders : np.ndarray or None
        The echelle order each row was measured in, for an optimized mask.
    fibers : np.ndarray or None
        The fiber (1, 2 or 3) each row was measured in, for an optimized mask.
    metadata : dict or None
        Values that describe how the mask was made. They are saved in the primary header, so they
        must be numbers, strings, booleans or None.
    asymmetry : np.ndarray or None
        The asymmetry of each line about its center, 0 for a symmetric line. If None, every line has 0.
    prominence : np.ndarray or None
        The prominence of each line relative to a continuum of 1, which the blend test uses as the
        line's depth when the line is a neighbor. If None, each line's prominence is its weight.
    """

    def __init__(self, centers, weights, rv_bias=None, wave_bias=None, orders=None, fibers=None, metadata=None, asymmetry=None, prominence=None):
        self.centers = np.asarray(centers, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.asymmetry = np.zeros(len(self.centers)) if asymmetry is None else np.asarray(asymmetry, dtype=float)
        self.prominence = self.weights.copy() if prominence is None else np.asarray(prominence, dtype=float)
        self.rv_bias = None if rv_bias is None else np.asarray(rv_bias, dtype=float)
        self.wave_bias = None if wave_bias is None else np.asarray(wave_bias, dtype=float)
        self.orders = None if orders is None else np.asarray(orders, dtype=int)
        self.fibers = None if fibers is None else np.asarray(fibers, dtype=int)
        self.metadata = dict(metadata or {})

    @property
    def optimized(self) -> bool:
        """Returns whether the mask is optimized, with a row per line, order and fiber."""
        return self.orders is not None

    def __len__(self) -> int:
        """Returns the number of rows in the mask."""
        return len(self.centers)

    def __getitem__(self, index):
        """Returns a dict of one line's values for an integer index, or a new mask with the selected lines otherwise."""
        if isinstance(index, (int, np.integer)):
            line = {
                "center": float(self.centers[index]),
                "weight": float(self.weights[index]),
                "asymmetry": float(self.asymmetry[index]),
                "prominence": float(self.prominence[index]),
            }
            if self.optimized:
                line["rv_bias"] = float(self.rv_bias[index])
                line["wave_bias"] = float(self.wave_bias[index])
                line["order"] = int(self.orders[index])
                line["fiber"] = int(self.fibers[index])
            return line
        if not self.optimized:
            return LineMask(self.centers[index], self.weights[index], metadata=self.metadata, asymmetry=self.asymmetry[index], prominence=self.prominence[index])
        return LineMask(
            self.centers[index],
            self.weights[index],
            rv_bias=self.rv_bias[index],
            wave_bias=self.wave_bias[index],
            orders=self.orders[index],
            fibers=self.fibers[index],
            metadata=self.metadata,
            asymmetry=self.asymmetry[index],
            prominence=self.prominence[index],
        )

    def get_order_lines(self, order: int, fiber) -> "LineMask":
        """
        Returns the lines the CCF uses in one echelle order of one fiber, as a mask that isn't optimized.

        A mask that isn't optimized uses all its lines in every order, so it is returned as it is. An
        optimized mask uses only its rows of that order and fiber, each with its center moved by its
        wavelength bias.

        Parameters
        ----------
        order : int
            The echelle order.
        fiber : int or str
            The fiber, 1, 2 or 3.

        Returns
        -------
        LineMask
            The lines of that order and fiber.
        """
        if not self.optimized:
            return self
        rows = (self.orders == int(order)) & (self.fibers == int(fiber))
        return LineMask(
            self.centers[rows] + self.wave_bias[rows],
            self.weights[rows],
            metadata=self.metadata,
            asymmetry=self.asymmetry[rows],
            prominence=self.prominence[rows],
        )

    @classmethod
    def load(cls, path) -> "LineMask":
        """
        Loads a line mask from a ``.mask.fits`` file.

        Parameters
        ----------
        path : str or Path
            The path of the file.

        Returns
        -------
        LineMask
            The line mask, with the primary header's metadata.
        """
        with fits.open(path) as hdul:
            header = hdul[0].header
            lines = hdul["LINES"].data
            metadata = {key: value for key, value in header.items() if key not in _STRUCTURAL_KEYWORDS}
            asymmetry = lines["ASYMMETRY"] if "ASYMMETRY" in lines.names else None
            prominence = lines["PROMINENCE"] if "PROMINENCE" in lines.names else None
            if not header["OPTIMIZED"]:
                return cls(lines["CENTER"], lines["WEIGHT"], metadata=metadata, asymmetry=asymmetry, prominence=prominence)
            return cls(
                lines["CENTER"],
                lines["WEIGHT"],
                rv_bias=lines["RVBIAS"],
                wave_bias=lines["WAVEBIAS"],
                orders=lines["ORDER"],
                fibers=lines["FIBER"],
                metadata=metadata,
                asymmetry=asymmetry,
                prominence=prominence,
            )

    def save(self, path) -> None:
        """
        Saves the line mask to a ``.mask.fits`` file, making its directory if needed.

        Parameters
        ----------
        path : str or Path
            The path of the file.
        """
        header = fits.Header()
        header["HIERARCH OPTIMIZED"] = self.optimized
        for key, value in self.metadata.items():
            header[f"HIERARCH {key}"] = value
        columns = [
            fits.Column(name="CENTER", format="D", unit="um", array=self.centers),
            fits.Column(name="WEIGHT", format="D", array=self.weights),
            fits.Column(name="ASYMMETRY", format="D", array=self.asymmetry),
            fits.Column(name="PROMINENCE", format="D", array=self.prominence),
        ]
        if self.optimized:
            columns += [
                fits.Column(name="RVBIAS", format="D", unit="m/s", array=self.rv_bias),
                fits.Column(name="WAVEBIAS", format="D", unit="um", array=self.wave_bias),
                fits.Column(name="ORDER", format="J", array=self.orders),
                fits.Column(name="FIBER", format="J", array=self.fibers),
            ]
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        hdul = fits.HDUList([fits.PrimaryHDU(header=header), fits.BinTableHDU.from_columns(columns, name="LINES")])
        hdul.writeto(path, overwrite=True)


def find_stellar_lines(wave: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r"""
    Finds every absorption line in a very high resolution spectrum, including the lines on another line's wing, and returns their centers, depths, asymmetries and prominences.

    The spectrum is interpolated with a cubic spline on its own samples. An absorption line bends
    the spectrum upward (positive second derivative) around its center, and an isolated line bends
    it downward on both of its flanks out to the continuum. So the lines are found in the stretches
    between the inflection points (the roots of the second derivative) where the curvature is
    positive:

    - A stretch that holds a root of the first derivative holds a line bottom, and the line's center
      is that root. A single line is symmetric about its bottom, so at the same distance on either
      side its flux is the same. A bottom whose sides don't match is several lines blended into one
      minimum. With :math:`f` the flux divided by the continuum and :math:`\lambda_0` the bottom,
      the profile at a distance :math:`x` splits into a symmetric part
      :math:`f_\mathrm{sym}(x) = [f(\lambda_0 + x) + f(\lambda_0 - x)] / 2` and an antisymmetric
      part :math:`f_\mathrm{asym}(x) = [f(\lambda_0 + x) - f(\lambda_0 - x)] / 2`. The bottom's
      asymmetry is the integral of :math:`|f_\mathrm{asym}|` over the integral of
      :math:`|1 - f_\mathrm{sym}|`, both from 0 to ``_SYMMETRY_HALF_WIDTH``. It is 0 for a
      symmetric line and at most 1 while the flux on both sides stays below the continuum.
    - A stretch with no bottom is a line on another line's wing, which bends the wing upward without
      making a minimum of its own. Its center is the sample with the largest curvature in the
      stretch. It is kept only if its curvature times ``_WING_LINE_SIGMA`` squared, divided by the
      continuum, is at least ``_MIN_DEPTH``, so that numerical noise isn't taken for a line. It sits on
      a slope, so its asymmetry is set to 1.

    The continuum at a line is the largest flux sample within ``_CONTINUUM_WIDTH`` centered on the
    line, and the line's depth is 1 minus the spline at the center divided by the continuum. The
    depth of a line on a wing therefore includes the wing it sits on. A line's prominence is its own
    depth, without the wing. For a bottom it is the topographic prominence of the minimum, divided
    by the continuum: on each side, the highest flux of the spline's extrema between the bottom and
    the first lower bottom (or the end of the spectrum), and of those two the lower, minus the flux
    at the bottom. A small ripple on a deep line's wing has a small prominence even though its depth
    is large. For a line on a wing it is its curvature depth. The bottoms whose prominence is below
    ``_MIN_DEPTH`` are dropped. Blended and asymmetric lines are all kept, because the CCF rejects
    them with :func:`filter_blended_lines`, and every line, a line on a wing included, counts as a
    neighbor there with its prominence as its depth.

    The continuum width, the wing line width and the symmetry half width are velocities, so the
    lines don't depend on the sampling as long as it resolves them.

    Parameters
    ----------
    wave : np.ndarray
        The wavelengths of the spectrum in strictly increasing order, in any unit.
    flux : np.ndarray
        The flux of the spectrum, in any unit.

    Returns
    -------
    centers : np.ndarray
        The line centers in increasing order, in the unit of ``wave``.
    depths : np.ndarray
        The depths of the lines below the continuum, 1 - F / F_c.
    asymmetry : np.ndarray
        The asymmetry of each line about its center, 0 for a symmetric line.
    prominence : np.ndarray
        The prominence of each line relative to the continuum.
    """
    # The line bottoms are where the spline's slope is zero and its curvature is positive.
    spline = CubicSpline(wave, flux)
    roots = np.unique(spline.derivative().roots(extrapolate=False))
    is_bottom = spline(roots, 2) > 0
    bottoms = roots[is_bottom]
    bottom_continuum = _get_continuum(wave, flux, bottoms)
    bottom_depths = 1 - spline(bottoms) / bottom_continuum

    # The prominence of each bottom is that of a peak of the negated flux at the spline's extrema
    # and the two ends of the spectrum, which scipy finds by walking out to the first lower bottom.
    terrain = -spline(np.concatenate([[wave[0]], roots, [wave[-1]]]))
    bottom_index = 1 + np.flatnonzero(is_bottom)
    bottom_prominence = scipy.signal.peak_prominences(terrain, bottom_index)[0] / bottom_continuum

    keep = bottom_prominence >= _MIN_DEPTH
    bottoms, bottom_depths, bottom_continuum, bottom_prominence = bottoms[keep], bottom_depths[keep], bottom_continuum[keep], bottom_prominence[keep]

    # A bottom is symmetric when the continuum-normalized flux is the same at the same distance on
    # either side. The asymmetry is the integral of the antisymmetric part of the profile over the
    # integral of the symmetric part's absorption, out to _SYMMETRY_HALF_WIDTH. The distances are a
    # fraction of the wavelength, which cancels in the ratio.
    shift = np.linspace(0.0, _SYMMETRY_HALF_WIDTH, 200) / scipy.constants.c
    f_red = spline(bottoms[:, None] * (1 + shift)) / bottom_continuum[:, None]
    f_blue = spline(bottoms[:, None] * (1 - shift)) / bottom_continuum[:, None]
    f_sym = 0.5 * (f_red + f_blue)
    f_asym = 0.5 * (f_red - f_blue)
    bottom_asymmetry = np.trapezoid(np.abs(f_asym), shift, axis=1) / np.trapezoid(np.abs(1.0 - f_sym), shift, axis=1)

    # The stretches of positive curvature between inflection points that hold no bottom.
    inflections = np.unique(spline.derivative(2).roots(extrapolate=False))
    lo, hi = inflections[:-1], inflections[1:]
    positive = spline(0.5 * (lo + hi), 2) > 0
    no_bottom = np.searchsorted(roots, hi) == np.searchsorted(roots, lo)
    lo, hi = lo[positive & no_bottom], hi[positive & no_bottom]

    # A cubic spline's curvature is linear between samples, so its largest value in a stretch is at a
    # sample, and every stretch of positive curvature holds at least one sample.
    wing_lines = np.array([wave[a:b][np.argmax(spline(wave[a:b], 2))] for a, b in zip(np.searchsorted(wave, lo), np.searchsorted(wave, hi))])
    continuum = _get_continuum(wave, flux, wing_lines)
    curvature_depths = spline(wing_lines, 2) * (wing_lines * _WING_LINE_SIGMA / scipy.constants.c) ** 2 / continuum
    keep = curvature_depths >= _MIN_DEPTH
    wing_lines, continuum, wing_prominence = wing_lines[keep], continuum[keep], curvature_depths[keep]
    wing_depths = 1 - spline(wing_lines) / continuum

    centers = np.concatenate([bottoms, wing_lines])
    depths = np.concatenate([bottom_depths, wing_depths])
    asymmetry = np.concatenate([bottom_asymmetry, np.ones(len(wing_lines))])
    prominence = np.concatenate([bottom_prominence, wing_prominence])
    order = np.argsort(centers)
    return centers[order], depths[order], asymmetry[order], prominence[order]


def _get_continuum(wave: np.ndarray, flux: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Returns the continuum of a spectrum at the given wavelengths: the largest flux sample within ``_CONTINUUM_WIDTH`` centered on each one."""
    # Reducing over the pairs (start, end) gives the maximum of flux[start:end] at the even
    # positions, and the -inf padding lets a window end at the last sample.
    half_width = 0.5 * _CONTINUUM_WIDTH / scipy.constants.c
    start = np.searchsorted(wave, points * (1 - half_width))
    end = np.searchsorted(wave, points * (1 + half_width))
    return np.maximum.reduceat(np.append(flux, -np.inf), np.ravel([start, end], order="F"))[::2]


def filter_blended_lines(line_mask: LineMask, min_separation: float, max_blend_ratio: float, min_depth: float, max_asymmetry: float) -> LineMask:
    """
    Returns the lines of a mask that are neither blended, shallow nor asymmetric.

    A line is blended when another line of the mask within ``min_separation`` of it has a prominence
    larger than ``max_blend_ratio`` times the line's own depth, the depth being the line's weight.
    The neighbor's prominence is its own depth without the wing it may sit on (see
    :func:`find_stellar_lines`), so a small ripple on the wing of a deep line doesn't blend it. The blends are found
    among all the lines of the mask, before the lines shallower than ``min_depth`` or more asymmetric
    than ``max_asymmetry`` are dropped, so that a neighbor that can't be used itself still rejects a
    line. Both lines of a blended pair of similar depth are rejected. An asymmetric line (see
    :func:`find_stellar_lines`) is several lines blended into one minimum, or a line on another
    line's wing.

    In an optimized mask a line has one row per order and fiber, and the rows of the same center are
    one line, so a line isn't its own neighbor. Its rows are kept or rejected together.

    With ``min_separation`` and ``min_depth`` both 0 and ``max_asymmetry`` infinite, every line
    whose weight isn't negative is kept.

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths.
    min_separation : float
        The distance in m/s within which another line can blend a line.
    max_blend_ratio : float
        The largest prominence of a neighbor within ``min_separation``, as a fraction of the line's
        own depth, for which the line still counts as unblended.
    min_depth : float
        The smallest weight of a line that is kept.
    max_asymmetry : float
        The largest asymmetry of a line that is kept, 0 for a symmetric line.

    Returns
    -------
    LineMask
        The rows of ``line_mask`` whose lines are kept.
    """
    centers, rows_of_line = np.unique(line_mask.centers, return_inverse=True)
    depths = np.zeros(len(centers))
    depths[rows_of_line] = line_mask.weights
    prominences = np.zeros(len(centers))
    prominences[rows_of_line] = line_mask.prominence

    # The most prominent other line within min_separation of each line, on either side.
    lo = np.searchsorted(centers, centers * (1 - min_separation / scipy.constants.c))
    hi = np.searchsorted(centers, centers * (1 + min_separation / scipy.constants.c))
    neighbor_depths = np.array([
        max(prominences[lo[i]:i].max(initial=0.0), prominences[i + 1:hi[i]].max(initial=0.0)) for i in range(len(centers))
    ])

    keep = (neighbor_depths <= max_blend_ratio * depths) & (depths >= min_depth)
    return line_mask[keep[rows_of_line] & (line_mask.asymmetry <= max_asymmetry)]


def drop_lines_off_usable_pixels(line_mask: LineMask, wave: np.ndarray, good: np.ndarray, vel_min: float, vel_max: float, line_width: float) -> LineMask:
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
    lowest = line_mask.centers * (1.0 - half_width) * (1.0 + vel_min / scipy.constants.c)
    highest = line_mask.centers * (1.0 + half_width) * (1.0 + vel_max / scipy.constants.c)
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
    This holds for every ``chunk_width_vel``.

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
    lowest = mask_lines.centers * (1.0 - half_width) * (1.0 + v_min_m_s / scipy.constants.c) / (1.0 + vel_bc / scipy.constants.c)
    highest = mask_lines.centers * (1.0 + half_width) * (1.0 + v_max_m_s / scipy.constants.c) / (1.0 + vel_bc / scipy.constants.c)
    return mask_lines[(lowest >= w_good_min) & (highest <= w_good_max)]


def restrict_mask_to_chunk(line_mask: LineMask, w_min_um: float, w_max_um: float, v_min_m_s: float, v_max_m_s: float, vel_bc: float = 0.0) -> LineMask:
    """
    Returns the lines of a mask whose centers can land in one chunk of a spectrum at some velocity in a range.

    A line at rest-frame center ``lambda`` lands at ``lambda * (1 + v / c) / (1 + vel_bc / c)`` at velocity
    ``v``. It is kept when that wavelength falls in ``[w_min_um, w_max_um]`` for some ``v`` between
    ``v_min_m_s`` and ``v_max_m_s``. The CCF of a chunk uses only these lines.

    Parameters
    ----------
    line_mask : LineMask
        The lines, with rest-frame centers in microns.
    w_min_um, w_max_um : float
        The lowest and highest wavelengths of the chunk in microns.
    v_min_m_s, v_max_m_s : float
        The lowest and highest velocities of the lines in m/s.
    vel_bc : float
        The barycentric velocity in m/s.

    Returns
    -------
    LineMask
        The lines that can land in the chunk.
    """
    shift_a = (1.0 + v_min_m_s / scipy.constants.c) / (1.0 + vel_bc / scipy.constants.c)
    shift_b = (1.0 + v_max_m_s / scipy.constants.c) / (1.0 + vel_bc / scipy.constants.c)
    lowest = line_mask.centers * min(shift_a, shift_b)
    highest = line_mask.centers * max(shift_a, shift_b)
    return line_mask[(highest >= w_min_um) & (lowest <= w_max_um)]


def filter_lines(
    line_mask: LineMask,
    model,
    fiber,
    orders: list[int],
    vel_half_window: float,
    line_width: float = 0.0,
    blend_separation: float = 0.0,
    max_blend_ratio: float = 0.1,
    min_depth: float = 0.0,
    max_asymmetry: float = np.inf,
    vsini: float | None = 0.0,
    rvsys: float | None = None,
) -> dict[int, LineMask]:
    """
    Returns the lines of a mask that the line-mask CCF uses in each echelle order of one fiber of a spectrum.

    The lines are filtered in two steps:

    1. :func:`filter_blended_lines` rejects the blended, shallow and asymmetric lines of the whole
       mask. A line is blended when a line within ``blend_separation + 2 vsini`` of it has a
       prominence larger than ``max_blend_ratio`` times its depth; ``2 vsini`` is the full width of
       the rotation profile. A line is shallow when its weight, its depth for a PHOENIX mask, is below
       ``min_depth``, and asymmetric when its asymmetry (see :func:`find_stellar_lines`) is above
       ``max_asymmetry``.
    2. In each order, :func:`drop_lines_off_usable_pixels` drops the lines that run off the order or
       onto a bad pixel at any observed velocity within ``rvsys`` plus or minus
       ``MAX_BERV_M_S + vel_half_window``. A good pixel has a finite wavelength, flux and error, a
       positive error, and no ``DO_NOT_USE`` flag. For an optimized mask, the lines of an order are
       its rows of that order and fiber (:meth:`LineMask.get_order_lines`).

    The velocity range of step 2 depends on neither the exposure's barycentric velocity nor the
    center of the CCF grid, so a star uses the same lines at every epoch as long as its wavelength
    solution and bad pixels don't change. A CCF grid centered more than ``MAX_BERV_M_S`` from
    ``rvsys`` can still run lines off their order.

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths.
    model : DataModel
        The L2 spectrum, with ``WAVE_FIB*`` and ``SPEC_FIB*`` and optionally ``SPEC_ERR_FIB*`` and
        ``SPEC_DQ_FIB*``, and the target's Gaia ``vbroad`` and RV in its metadata.
    fiber : int or str
        The fiber, 1, 2 or 3.
    orders : list of int
        The echelle orders to filter the lines for.
    vel_half_window : float
        The half width of the CCF velocity grid in m/s.
    line_width : float
        The full width of each line in m/s (0 for delta lines).
    blend_separation : float
        The distance in m/s within which another line can blend a line, before ``2 vsini`` is added.
    max_blend_ratio : float
        The largest depth of a neighbor within the blend distance, as a fraction of the line's own
        depth, for which the line still counts as unblended.
    min_depth : float
        The smallest weight of a line that is kept.
    max_asymmetry : float
        The largest asymmetry of a line that is kept, 0 for a symmetric line.
    vsini : float or None
        The projected rotation velocity of the star in m/s. If None, it is the Gaia ``vbroad`` of
        the target, ``model.meta.target_gaia_vbroad`` (km/s), or 0 when that isn't set.
    rvsys : float or None
        The systemic RV of the star in m/s. If None, it is the Gaia RV of the target,
        ``model.meta.target_gaia_rvsys`` (km/s), or 0 when that isn't set.

    Returns
    -------
    dict of int to LineMask
        The lines each order uses, for every order in ``orders``. An order's mask may be empty.
    """
    if vsini is None:
        vsini = _get_meta_velocity(model, "target_gaia_vbroad")
    if rvsys is None:
        rvsys = _get_meta_velocity(model, "target_gaia_rvsys")

    wave = np.asarray(getattr(model, f"WAVE_FIB{fiber}"), dtype=float)
    spec = np.asarray(getattr(model, f"SPEC_FIB{fiber}"), dtype=float)
    err = getattr(model, f"SPEC_ERR_FIB{fiber}", None)
    dq = getattr(model, f"SPEC_DQ_FIB{fiber}", None)
    err = np.ones_like(spec) if err is None else np.asarray(err, dtype=float)
    dq = np.zeros(spec.shape, dtype=np.uint32) if dq is None else np.asarray(dq, dtype=np.uint32)
    valid = np.isfinite(wave) & np.isfinite(spec) & ((dq & DQ_FLAGS["DO_NOT_USE"]) == 0)
    # A noiseless spectrum has zero errors, which would otherwise mark every pixel bad.
    err, _ = get_noiseless_errors(err, 1.0, valid=valid, noiseless=getattr(model.meta, "noiseless", None))
    good = valid & np.isfinite(err) & (err > 0)

    unblended = filter_blended_lines(line_mask, blend_separation + 2.0 * vsini, max_blend_ratio, min_depth, max_asymmetry)
    order_vec = list(model.make_order_vec())
    vel_min = rvsys - MAX_BERV_M_S - vel_half_window
    vel_max = rvsys + MAX_BERV_M_S + vel_half_window
    lines_by_order = {}
    for order in orders:
        row = order_vec.index(order)
        lines_by_order[order] = drop_lines_off_usable_pixels(unblended.get_order_lines(order, fiber), wave[row], good[row], vel_min, vel_max, line_width)
    return lines_by_order


def _get_meta_velocity(model, name: str) -> float:
    """Returns a velocity from the metadata of ``model``, stored in km/s, in m/s, or 0 when it isn't set or isn't finite."""
    value = getattr(model.meta, name, None)
    if value is None or not np.isfinite(float(value)):
        return 0.0
    return 1000.0 * float(value)


def plot_line_mask(
    line_mask: LineMask,
    wave: np.ndarray,
    flux: np.ndarray,
    mask_blend_separation: float = _CCFOPT_BLEND_SEPARATION,
    mask_max_blend_ratio: float = _CCFOPT_MAX_BLEND_RATIO,
    mask_min_depth: float = _CCFOPT_MIN_DEPTH,
    mask_max_asymmetry: float = _CCFOPT_MAX_ASYMMETRY,
    title: str = "Line mask",
) -> go.Figure:
    """
    Plots the lines of a mask over a stellar template and returns the interactive Plotly figure.

    The template is divided by its continuum, found the same way :func:`find_stellar_lines` finds it, so
    the continuum is at 1. Each mask line is a vertical stick from 1 down to 1 minus its weight, so
    for a mask whose weights are depths the stick ends at the bottom of the line in the template.
    The lines that :func:`filter_blended_lines` keeps with the given settings are red, and the lines
    it rejects are gray. Hovering over the bottom of a stick shows the line's center and weight. An
    optimized mask is drawn with one stick per line, not one per order and fiber.

    The four filter settings are those of
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`, in the
    same units, so the plot shows the lines the CCF uses with the same values. Their defaults are
    the settings the ccfopt masks are measured with.

    Only the part of the template within the wavelength range of the mask is plotted. Write the
    figure with ``fig.write_html(path)`` or show it with ``fig.show()``. For a PHOENIX mask::

        wave, flux = get_phoenix_spectrum(params)
        fig = plot_line_mask(make_line_mask_from_template(params), wave.to_value(u.micron), flux.value)

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths.
    wave : np.ndarray
        The vacuum wavelengths of the template in microns, in strictly increasing order.
    flux : np.ndarray
        The flux of the template, in any unit.
    mask_blend_separation : float
        The distance in km/s within which another line can blend a line.
    mask_max_blend_ratio : float
        The largest depth of a neighbor within ``mask_blend_separation``, as a fraction of the
        line's own depth, for which the line still counts as unblended.
    mask_min_depth : float
        The smallest weight of a line that is kept.
    mask_max_asymmetry : float
        The largest asymmetry of a line that is kept, 0 for a symmetric line.
    title : str
        The title of the figure.

    Returns
    -------
    go.Figure
        The figure.
    """
    centers, rows_of_line = np.unique(line_mask.centers, return_inverse=True)
    weights = np.zeros(len(centers))
    weights[rows_of_line] = line_mask.weights
    kept_mask = filter_blended_lines(line_mask, 1000.0 * mask_blend_separation, mask_max_blend_ratio, mask_min_depth, mask_max_asymmetry)
    kept = np.isin(centers, kept_mask.centers)

    margin = _CONTINUUM_WIDTH / scipy.constants.c
    in_range = (wave >= centers[0] * (1 - margin)) & (wave <= centers[-1] * (1 + margin))
    wave = wave[in_range]
    flux = flux[in_range]
    norm_flux = flux / _get_continuum(wave, flux, wave)

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=wave.astype(np.float32), y=norm_flux.astype(np.float32), mode="lines",
        line={"color": "black", "width": 1}, name="Template / continuum", hoverinfo="skip",
    ))

    # One stick per line from 1 down to 1 - weight, drawn as a single trace with NaN breaks, and a
    # hoverable dot at the bottom of each stick.
    for name, color, select in (
        (f"Kept ({np.count_nonzero(kept)})", "crimson", kept),
        (f"Rejected ({np.count_nonzero(~kept)})", "darkgray", ~kept),
    ):
        x = centers[select]
        y = 1 - weights[select]
        fig.add_trace(go.Scattergl(
            x=np.repeat(x, 3), y=np.ravel(np.column_stack([np.ones(len(x)), y, np.full(len(x), np.nan)])),
            mode="lines", line={"color": color, "width": 1}, name=name, legendgroup=name, hoverinfo="skip",
        ))
        fig.add_trace(go.Scattergl(
            x=x, y=y, mode="markers", marker={"color": color, "size": 5}, legendgroup=name, showlegend=False,
            customdata=weights[select],
            hovertemplate="center = %{x:.6f} um<br>weight = %{customdata:.4f}<extra></extra>",
        ))

    fig.update_layout(
        title=(
            f"{title}: blend separation {mask_blend_separation:g} km/s, "
            f"blend ratio {mask_max_blend_ratio:g}, min depth {mask_min_depth:g}, max asymmetry {mask_max_asymmetry:g}"
        ),
        xaxis_title="Vacuum wavelength (um)",
        yaxis_title="Flux / continuum",
        hovermode="closest",
        template="plotly_white",
    )
    return fig


def get_line_mask_path(params: dict, ccfopt_level: str | None = None) -> Path:
    """
    Returns the path of the line mask of a PHOENIX model, next to its PHOENIX download.

    The intrinsic mask is ``<PHOENIX file stem>.mask.fits``, and the ccfopt masks are
    ``<PHOENIX file stem>.L1.ccfopt.mask.fits`` and ``<PHOENIX file stem>.L0.ccfopt.mask.fits``, for
    the line RVs measured from L1 and from L0 spectra. The PHOENIX spectrum is downloaded if it
    isn't cached.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    ccfopt_level : str or None
        The level the ccfopt mask's line RVs were measured from, 'L1' or 'L0', or None for the
        intrinsic mask.

    Returns
    -------
    Path
        The path of the mask file. The file exists only once the mask has been made.
    """
    spectrum_path = download_phoenix(params)
    suffix = ".mask.fits" if ccfopt_level is None else f".{ccfopt_level}.ccfopt.mask.fits"
    return spectrum_path.with_name(spectrum_path.stem + suffix)


def make_line_mask_from_template(params: dict, use_cached: bool = True) -> LineMask:
    """
    Makes the intrinsic line mask of a PHOENIX model, saves it and returns it.

    The lines are every line that :func:`find_stellar_lines` finds in the PHOENIX spectrum between
    ``_WAVE_MIN`` and ``_WAVE_MAX``, at its native resolution, blended or not, including the lines
    on another line's wing. Each line's weight is its depth, and the mask also holds each line's
    asymmetry. The mask is saved at :func:`get_line_mask_path`.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    use_cached : bool
        Whether to load the saved mask when there is one made by :func:`find_stellar_lines` with the
        current ``_MIN_DEPTH``, ``_WING_LINE_SIGMA`` and ``_SYMMETRY_HALF_WIDTH``, instead of making
        it again.

    Returns
    -------
    LineMask
        The intrinsic line mask.
    """
    path = get_line_mask_path(params)
    if use_cached and path.exists():
        line_mask = LineMask.load(path)
        if (
            line_mask.metadata.get("line_finder") == "find_stellar_lines"
            and line_mask.metadata.get("min_depth") == _MIN_DEPTH
            and line_mask.metadata.get("wing_line_sigma_m_s") == _WING_LINE_SIGMA
            and line_mask.metadata.get("symmetry_half_width_m_s") == _SYMMETRY_HALF_WIDTH
        ):
            return line_mask

    wave, flux = get_phoenix_spectrum(params)
    wave = wave.to_value(u.micron)
    flux = flux.value
    keep = (wave >= _WAVE_MIN) & (wave <= _WAVE_MAX)
    centers, depths, asymmetry, prominence = find_stellar_lines(wave[keep], flux[keep])

    line_mask = LineMask(
        centers,
        depths,
        asymmetry=asymmetry,
        prominence=prominence,
        metadata={
            "generator": "hispecdrp.primitives.utils.ccf.line_masks.make_line_mask_from_template",
            "phoenix_file": path.name.removesuffix(".mask.fits"),
            "wave_min_um": _WAVE_MIN,
            "wave_max_um": _WAVE_MAX,
            "line_finder": "find_stellar_lines",
            "continuum_width_m_s": _CONTINUUM_WIDTH,
            "min_depth": _MIN_DEPTH,
            "wing_line_sigma_m_s": _WING_LINE_SIGMA,
            "symmetry_half_width_m_s": _SYMMETRY_HALF_WIDTH,
            "weight": "depth 1 - F / F_c",
        },
    )
    line_mask.save(path)
    return line_mask


def correct_line_mask_rvbias(line_mask: LineMask, rvccf, fiber: int, max_rv_bias: float = 500.0) -> LineMask:
    """
    Adds the measured RV bias of each line in each order to a mask and returns the optimized mask.

    ``rvccf`` is the line-by-line RVCCF table of
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`, run with
    ``line_mask`` and ``chunk_width_vel="LBL"`` on ``fiber`` of a spectrum simulated with
    ``vel_star=0`` and ``vel_bc=0``, so each row's RV is the bias of one line in one order. Each row
    is matched to the mask line the CCF put at its wavelength, among the lines of its order: the line
    center for a mask that isn't optimized, or the center plus the wavelength bias of the row of that
    order and fiber for an optimized mask.

    The result has one row for each matched line and order. Its RV bias is the measured RV, plus the
    line's earlier bias when ``line_mask`` is already optimized, and its wavelength bias is
    center × RV bias / c. The center and the weight are the line's own. Rows whose bias is larger
    than ``max_rv_bias`` are dropped, and so are the lines and orders with no measured RV.

    Dropping lines changes the line-by-line windows of their neighbors, and with them the neighbors'
    RVs. Measuring the corrected mask again and correcting it a second time removes most of what is left.

    Parameters
    ----------
    line_mask : LineMask
        The line mask the RVs were measured with.
    rvccf : astropy.table.Table
        The line-by-line RVCCF table, with the columns ``WAVELENGTH`` (microns), ``ORDER``, ``RV`` and
        ``RV_ERR`` (m/s). Tables from several spectrographs can be stacked into one.
    fiber : int
        The fiber the RVs were measured in, 1, 2 or 3.
    max_rv_bias : float
        The largest absolute bias in m/s of a row that is kept. Larger biases are failed fits.

    Returns
    -------
    LineMask
        The optimized line mask.
    """
    table_orders = np.asarray(rvccf["ORDER"], dtype=int)
    wave = np.asarray(rvccf["WAVELENGTH"], dtype=float)
    rv = np.asarray(rvccf["RV"], dtype=float)
    rv_err = np.asarray(rvccf["RV_ERR"], dtype=float)

    # For each RVCCF row, find the mask row whose line the CCF put nearest to the row's wavelength.
    matched_rows = []
    matched_rv = []
    matched_orders = []
    for order in np.unique(table_orders):
        if line_mask.optimized:
            candidates = np.flatnonzero((line_mask.orders == order) & (line_mask.fibers == fiber))
            positions = line_mask.centers[candidates] + line_mask.wave_bias[candidates]
        else:
            candidates = np.arange(len(line_mask))
            positions = line_mask.centers
        if len(candidates) == 0:
            continue
        in_order = table_orders == order
        nearest = np.abs(wave[in_order, None] - positions[None, :]).argmin(axis=1)
        good = np.isfinite(rv[in_order]) & np.isfinite(rv_err[in_order]) & (rv_err[in_order] > 0)
        good &= np.abs(scipy.constants.c * (wave[in_order] - positions[nearest]) / positions[nearest]) < _MATCH_TOLERANCE
        matched_rows.append(candidates[nearest[good]])
        matched_rv.append(rv[in_order][good])
        matched_orders.append(np.full(good.sum(), order))
    rows = np.concatenate(matched_rows)
    orders = np.concatenate(matched_orders)
    rv_bias = np.concatenate(matched_rv)
    if line_mask.optimized:
        rv_bias = rv_bias + line_mask.rv_bias[rows]

    keep = np.abs(rv_bias) <= max_rv_bias
    rows = rows[keep]
    orders = orders[keep]
    rv_bias = rv_bias[keep]
    centers = line_mask.centers[rows]
    corrected = LineMask(
        centers,
        line_mask.weights[rows],
        rv_bias=rv_bias,
        wave_bias=centers * rv_bias / scipy.constants.c,
        orders=orders,
        fibers=np.full(len(rows), fiber),
        asymmetry=line_mask.asymmetry[rows],
        prominence=line_mask.prominence[rows],
        metadata={
            **line_mask.metadata,
            "generator": "hispecdrp.primitives.utils.ccf.line_masks.correct_line_mask_rvbias",
            "max_rv_bias_m_s": max_rv_bias,
        },
    )
    # Sort the rows by order, then by center.
    return corrected[np.lexsort((corrected.centers, corrected.orders))]


def make_ccfopt_line_mask(
    params: dict,
    level: str,
    mask_blend_separation: float = _CCFOPT_BLEND_SEPARATION,
    mask_max_blend_ratio: float = _CCFOPT_MAX_BLEND_RATIO,
    mask_min_depth: float = _CCFOPT_MIN_DEPTH,
    mask_max_asymmetry: float = _CCFOPT_MAX_ASYMMETRY,
    max_fwhm: float = _CCFOPT_MAX_FWHM,
    use_cached: bool = True,
) -> LineMask:
    """
    Makes the ccfopt line mask of a PHOENIX model, saves it and returns it.

    The PHOENIX spectrum is simulated in fiber 1 of BSPEC and RSPEC, noiseless, without the
    throughput and at zero stellar and barycentric velocity, into L2 spectra. With ``level='L1'``,
    the spectra come straight from :func:`~hispecdrp.simulations.simulate_level1.simulate_L1`,
    without a blaze, and aren't divided by anything, since the cal-DB fiberflat carries the features
    of extracting a rate map. With ``level='L0'``, they are rate maps from
    :func:`~hispecdrp.simulations.simulate_level0.simulate_L0` extracted by
    :class:`~hispecdrp.pipelines.stage1.stage1_pipeline.Stage1Pipeline` and blaze corrected with
    the cal-DB fiberflat. Both use the LFC-derived
    wavelength solution. The RV of each line of the intrinsic mask from
    :func:`make_line_mask_from_template` is measured alone in each order of fiber 1 with the spline
    CCF (``mask_interp='spline'``), and :func:`correct_line_mask_rvbias` makes the optimized mask
    from those RVs. The CCF first rejects the blended, shallow and asymmetric lines with
    :func:`filter_blended_lines`, using ``mask_blend_separation``, ``mask_max_blend_ratio``,
    ``mask_min_depth`` and ``mask_max_asymmetry``, so the optimized mask has only the lines that passed. They are the
    parameters of the same names of
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`, and a
    CCF that uses the mask should pass it the same values, so that it rejects the same lines.

    In the first pass, the lines whose CCF is much broader than the others are also dropped: the
    FWHM of each line's CCF, from a Gaussian plus a constant fitted to it, is compared with the
    median FWHM of all the lines of the same spectrograph, and a line is dropped from an order when
    its FWHM there is more than ``max_fwhm`` MAD standard deviations (1.4826 times the MAD) above
    that median. Only broad lines are dropped,
    since the narrow side of the distribution has no long tail. The optimized mask is then measured
    and corrected a second time, because dropping lines in the first correction changes the RVs of
    their neighbors. The mask is saved at ``get_line_mask_path(params, ccfopt_level=level)``.

    The simulations and the pipeline take their calibrations from the calibration DB.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    level : str
        The level the spectra are simulated at, 'L1' or 'L0'.
    mask_blend_separation : float
        The distance in km/s within which a deeper neighbor blends a line.
    mask_max_blend_ratio : float
        The largest depth of a neighbor, as a fraction of the line's depth, that doesn't blend it.
    mask_min_depth : float
        The smallest depth of a line that is kept.
    mask_max_asymmetry : float
        The largest asymmetry of a line that is kept, 0 for a symmetric line.
    max_fwhm : float
        The largest FWHM of a line's CCF that is kept, in MAD standard deviations (1.4826 times
        the median absolute deviation) above the median FWHM of the spectrograph's lines.
    use_cached : bool
        Whether to load the saved mask when there is one made from an intrinsic mask of
        :func:`find_stellar_lines` with the current ``_MIN_DEPTH``, ``_WING_LINE_SIGMA`` and
        ``_SYMMETRY_HALF_WIDTH`` and with the same five filter settings, instead of making it again.

    Returns
    -------
    LineMask
        The ccfopt line mask, which is optimized.
    """
    path = get_line_mask_path(params, ccfopt_level=level)
    if use_cached and path.exists():
        line_mask = LineMask.load(path)
        if (
            line_mask.metadata.get("line_finder") == "find_stellar_lines"
            and line_mask.metadata.get("min_depth") == _MIN_DEPTH
            and line_mask.metadata.get("wing_line_sigma_m_s") == _WING_LINE_SIGMA
            and line_mask.metadata.get("symmetry_half_width_m_s") == _SYMMETRY_HALF_WIDTH
            and line_mask.metadata.get("blend_separation_km_s") == mask_blend_separation
            and line_mask.metadata.get("max_blend_ratio") == mask_max_blend_ratio
            and line_mask.metadata.get("blend_min_depth") == mask_min_depth
            and line_mask.metadata.get("max_asymmetry") == mask_max_asymmetry
            and line_mask.metadata.get("max_fwhm_mad_std") == max_fwhm
        ):
            return line_mask

    l2_bspec = _simulate_L2(params, "BSPEC", level)
    l2_rspec = _simulate_L2(params, "RSPEC", level)

    # First pass, measured with the intrinsic mask, without the broad lines of each spectrograph.
    intrinsic_mask = make_line_mask_from_template(params, use_cached=use_cached)
    intrinsic_path = get_line_mask_path(params)
    rvccf = vstack([
        _drop_broad_lines(_measure_line_rvs(l2_bspec, intrinsic_path, mask_blend_separation, mask_max_blend_ratio, mask_min_depth, mask_max_asymmetry), max_fwhm),
        _drop_broad_lines(_measure_line_rvs(l2_rspec, intrinsic_path, mask_blend_separation, mask_max_blend_ratio, mask_min_depth, mask_max_asymmetry), max_fwhm),
    ])
    line_mask = correct_line_mask_rvbias(intrinsic_mask, rvccf, fiber=1)

    # Second pass, measured with the first-pass mask, which is kept in a temporary file so that a
    # failed second pass leaves no ccfopt mask behind.
    with tempfile.TemporaryDirectory() as tmp:
        first_pass_path = Path(tmp) / path.name
        line_mask.save(first_pass_path)
        rvccf = vstack([
            _measure_line_rvs(l2_bspec, first_pass_path, mask_blend_separation, mask_max_blend_ratio, mask_min_depth, mask_max_asymmetry),
            _measure_line_rvs(l2_rspec, first_pass_path, mask_blend_separation, mask_max_blend_ratio, mask_min_depth, mask_max_asymmetry),
        ])
    line_mask = correct_line_mask_rvbias(line_mask, rvccf, fiber=1)

    line_mask.metadata["blend_separation_km_s"] = mask_blend_separation
    line_mask.metadata["max_blend_ratio"] = mask_max_blend_ratio
    line_mask.metadata["blend_min_depth"] = mask_min_depth
    line_mask.metadata["max_asymmetry"] = mask_max_asymmetry
    line_mask.metadata["max_fwhm_mad_std"] = max_fwhm
    line_mask.save(path)
    return line_mask


def _drop_broad_lines(rvccf, max_fwhm: float):
    """Returns the rows of a line-by-line RVCCF table whose CCF FWHM is at most ``max_fwhm`` MAD standard deviations above the median FWHM of all its rows, leaving out the rows whose FWHM can't be measured."""
    fwhm = _get_ccf_fwhm(rvccf)
    median = np.nanmedian(fwhm)
    mad_std = _MAD_TO_STD * np.nanmedian(np.abs(fwhm - median))
    return rvccf[fwhm <= median + max_fwhm * mad_std]


def _get_ccf_fwhm(rvccf) -> np.ndarray:
    """Returns the FWHM in m/s of the CCF in each row of a line-by-line RVCCF table, from a Gaussian plus a constant fitted to its finite samples, or NaN where the fit fails."""
    fwhm = np.full(len(rvccf), np.nan)
    for i, row in enumerate(rvccf):
        ccf = np.asarray(row["CCF"], dtype=float)
        vel = row["V_MIN"] + row["V_STEP"] * np.arange(len(ccf))
        good = np.isfinite(ccf)
        vel, ccf = vel[good], ccf[good]
        if len(ccf) < 4:
            continue
        # The stored line-mask CCF peaks at the line's RV.
        guess = [ccf.max() - np.median(ccf), vel[np.argmax(ccf)], 2000.0, np.median(ccf)]
        try:
            fit, _ = curve_fit(_get_gaussian, vel, ccf, p0=guess)
        except RuntimeError:
            continue
        fwhm[i] = 2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(fit[2])
    return fwhm


def _get_gaussian(vel: np.ndarray, amplitude: float, center: float, sigma: float, baseline: float) -> np.ndarray:
    """Returns a Gaussian plus a constant at the velocities ``vel``."""
    return amplitude * np.exp(-0.5 * ((vel - center) / sigma) ** 2) + baseline


def _simulate_L2(params: dict, spectrograph: str, level: str):
    """Simulates a noiseless L2 spectrum of a PHOENIX model at zero velocity in fiber 1, without the throughput, starting at ``level`` ('L1' without a blaze and not divided by anything, or 'L0' blaze corrected with the cal-DB fiberflat), and returns it."""
    # Imported here because the CCF code imports LineMask from this module, and these modules
    # import the CCF code.
    from .... import datamodels
    from ....calibrations import WavelengthSolutionSelector
    from ....pipelines.stage1.stage1_pipeline import Stage1Pipeline
    from ....simulations.simulate_level0 import simulate_L0
    from ....simulations.simulate_level1 import simulate_L1
    from ...blaze_correction.blaze_correction_primitive import BlazeCorrectionPrimitive

    # The spectrum is noiseless, so the magnitude only scales it.
    if level == "L1":
        # No blaze is applied to an L1, and it isn't divided by any fiberflat: the cal-DB fiberflat
        # carries the features of extracting a rate map, which a directly simulated L1 doesn't have.
        # The L2 holds the L1 spectrum as it is.
        model_L1, _ = simulate_L1(spectrograph, template=params, mag_vega=8.0, filter_band="J", wavesol="lfc", blaze=False, throughput=False)
        return datamodels.L2Model.from_datamodels(model_L1, ancestor_rule="append", include_data=True)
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


def _measure_line_rvs(
    model_L2,
    mask_path: Path,
    mask_blend_separation: float,
    mask_max_blend_ratio: float,
    mask_min_depth: float,
    mask_max_asymmetry: float,
):
    """Measures the RV of each line of a mask that passes the blend test, depth cut and asymmetry cut alone in each order of fiber 1 of an L2 spectrum with the spline CCF and returns the wavelengths, orders, RVs, RV errors and CCFs (with their velocity grids) of the line-by-line RVCCF table."""
    # Imported here because the stellar RV primitive imports the CCF code, which imports LineMask
    # from this module.
    from ...stellar_rv.stellar_rv_primitive import StellarRVCCFPrimitive

    result = StellarRVCCFPrimitive.call(
        model_L2,
        algorithm="line_mask",
        mask_interp="spline",
        mask=str(mask_path),
        mask_blend_separation=mask_blend_separation,
        mask_max_blend_ratio=mask_max_blend_ratio,
        mask_min_depth=mask_min_depth,
        mask_max_asymmetry=mask_max_asymmetry,
        ccf_input_velocity=0.0,
        do_fibers=["1"],
        chunk_width_vel="LBL",
        vel_bc=0.0,
        save_result=False,
        save_preview=False,
        show_preview=False,
    )
    return result.rvccf_fib1["WAVELENGTH", "ORDER", "RV", "RV_ERR", "CCF", "V_MIN", "V_STEP"]
