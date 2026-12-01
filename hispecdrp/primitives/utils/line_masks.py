"""
Holds stellar line masks for the line-mask CCF and builds them from PHOENIX spectra.

A line mask is a :class:`LineMask`: the vacuum center of each line in microns and its weight, the
line's depth relative to a continuum of 1. The line-mask CCF of
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive` sets the width of
every line with its ``mask_line_width`` parameter, so a mask stores no widths.

Whether a line is blended depends on how broad the lines are in the observed spectrum, which only
the CCF knows. So a mask keeps every line, blended or not, and the CCF rejects the blended and
shallow lines with :func:`filter_blended_lines` before it uses the mask. :func:`plot_line_mask`
plots a mask over its template and shows which lines the CCF keeps.

Each PHOENIX model has two kinds of mask:

- The **intrinsic** mask holds every absorption line bottom found directly in the PHOENIX spectrum
  at its native, very high resolution. :func:`make_line_mask_from_template` makes it.
- The **rvbias-corrected** mask is an optimized mask. It records, for each line of the intrinsic mask
  and each echelle order and fiber the line was measured in, the RV that the DRP measures for that line
  alone on a spectrum simulated at zero velocity. The CCF then moves the line by that bias in that
  order, so that each line measures zero. This is circular on purpose: it removes systematics of
  single lines that the DRP does not model, such as non-Gaussian line shapes.
  :func:`make_rvbias_corrected_line_mask` makes it, from spectra simulated as L1 or as L0 rate maps,
  and the two are separate masks.

The masks are saved as ``.mask.fits`` files next to the PHOENIX download.
"""

import tempfile
from pathlib import Path

import astropy.units as u
import numpy as np
import plotly.graph_objects as go
import scipy.constants
from astropy.io import fits
from astropy.table import vstack
from scipy.interpolate import CubicSpline

from .phoenix import download_phoenix, get_phoenix_spectrum

__all__ = [
    "LineMask",
    "correct_line_mask_rvbias",
    "filter_blended_lines",
    "find_lines",
    "get_line_mask_path",
    "make_line_mask_from_template",
    "make_rvbias_corrected_line_mask",
    "plot_line_mask",
]

# Vacuum wavelength range searched for lines, in microns. It covers BSPEC and RSPEC.
_WAVE_MIN = 0.95
_WAVE_MAX = 2.5

# Full width in m/s of the window whose largest flux sample is the continuum at a line.
_CONTINUUM_WIDTH = 225.0e3

# Line bottoms shallower than this depth below the continuum (1 - F / F_c) are numerical noise and
# are left out of the intrinsic mask.
_MIN_DEPTH = 0.001

# The blend test and depth cut that the CCF applies to the intrinsic mask when it measures the line
# RVs for the rvbias correction (see filter_blended_lines): the distance in km/s, the largest
# neighbor depth as a fraction of the line's depth, and the smallest line depth.
_RVBIAS_BLEND_SEPARATION = 10.0
_RVBIAS_MAX_BLEND_RATIO = 0.1
_RVBIAS_MIN_DEPTH = 0.1

# A line-by-line RVCCF row belongs to a mask line when its wavelength is within this many m/s of
# the line center.
_MATCH_TOLERANCE = 10.0

# Primary header keywords that FITS writes itself, and so aren't line mask metadata.
_STRUCTURAL_KEYWORDS = ("SIMPLE", "BITPIX", "NAXIS", "EXTEND", "OPTIMIZED")


class LineMask:
    """
    Holds a stellar line mask: the vacuum center of each line in microns and its weight.

    The weight of a line is its depth relative to a continuum of 1. It only matters relative to the
    other lines, so identical lines may all have weight 1.

    An **optimized** mask has one row per line for each echelle order and fiber the line was measured
    in, so it can have more rows than the mask it was made from. Each row also has the RV bias the
    DRP measured for the line in that order and fiber, in m/s, and the same bias as a wavelength
    shift in microns. ``CENTER`` stays the original line center; the CCF puts the line at the center
    plus the wavelength bias.

    Indexing with an integer returns a dict of that line's values. Indexing with a slice, a boolean
    array or an array of indices returns a new mask with those lines and the same metadata.

    The masks are saved as FITS files ending in ``.mask.fits``. The primary HDU has no data, and its
    header holds ``OPTIMIZED`` and the metadata. The ``LINES`` table holds the columns ``CENTER``
    (microns) and ``WEIGHT``, and for an optimized mask also ``RVBIAS`` (m/s), ``WAVEBIAS``
    (microns), ``ORDER`` and ``FIBER``.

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
    """

    def __init__(self, centers, weights, rv_bias=None, wave_bias=None, orders=None, fibers=None, metadata=None):
        self.centers = np.asarray(centers, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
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
            line = {"center": float(self.centers[index]), "weight": float(self.weights[index])}
            if self.optimized:
                line["rv_bias"] = float(self.rv_bias[index])
                line["wave_bias"] = float(self.wave_bias[index])
                line["order"] = int(self.orders[index])
                line["fiber"] = int(self.fibers[index])
            return line
        if not self.optimized:
            return LineMask(self.centers[index], self.weights[index], metadata=self.metadata)
        return LineMask(
            self.centers[index],
            self.weights[index],
            rv_bias=self.rv_bias[index],
            wave_bias=self.wave_bias[index],
            orders=self.orders[index],
            fibers=self.fibers[index],
            metadata=self.metadata,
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
        return LineMask(self.centers[rows] + self.wave_bias[rows], self.weights[rows], metadata=self.metadata)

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
            if not header["OPTIMIZED"]:
                return cls(lines["CENTER"], lines["WEIGHT"], metadata=metadata)
            return cls(
                lines["CENTER"],
                lines["WEIGHT"],
                rv_bias=lines["RVBIAS"],
                wave_bias=lines["WAVEBIAS"],
                orders=lines["ORDER"],
                fibers=lines["FIBER"],
                metadata=metadata,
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


def find_lines(wave: np.ndarray, flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Finds every absorption line bottom in a very high resolution spectrum and returns their centers and depths.

    The spectrum is interpolated with a cubic spline on its own samples. The line centers are the
    roots of the spline's first derivative where its second derivative is positive, which are the
    bottoms of the lines. The continuum at a line is the largest flux sample within
    ``_CONTINUUM_WIDTH`` centered on the line, and the line's depth is 1 minus the spline at the
    center divided by the continuum. Only the bottoms shallower than ``_MIN_DEPTH``, which are
    numerical noise, are dropped. Blended lines are all kept, because the CCF rejects them with
    :func:`filter_blended_lines`.

    The continuum width is a velocity, so the lines don't depend on the sampling as long as it
    resolves them.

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
    """
    # The line bottoms are where the spline's slope is zero and its curvature is positive.
    spline = CubicSpline(wave, flux)
    roots = np.unique(spline.derivative().roots(extrapolate=False))
    centers = roots[spline(roots, 2) > 0]

    depths = 1 - spline(centers) / _get_continuum(wave, flux, centers)

    keep = depths >= _MIN_DEPTH
    return centers[keep], depths[keep]


def _get_continuum(wave: np.ndarray, flux: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Returns the continuum of a spectrum at the given wavelengths: the largest flux sample within ``_CONTINUUM_WIDTH`` centered on each one."""
    # Reducing over the pairs (start, end) gives the maximum of flux[start:end] at the even
    # positions, and the -inf padding lets a window end at the last sample.
    half_width = 0.5 * _CONTINUUM_WIDTH / scipy.constants.c
    start = np.searchsorted(wave, points * (1 - half_width))
    end = np.searchsorted(wave, points * (1 + half_width))
    return np.maximum.reduceat(np.append(flux, -np.inf), np.ravel([start, end], order="F"))[::2]


def filter_blended_lines(line_mask: LineMask, min_separation: float, max_blend_ratio: float, min_depth: float) -> LineMask:
    """
    Returns the lines of a mask that are neither blended nor shallow.

    A line is blended when another line of the mask within ``min_separation`` of it is deeper than
    ``max_blend_ratio`` times its own depth, the depth being the line's weight. The blends are found
    among all the lines of the mask, before the lines shallower than ``min_depth`` are dropped, so
    that a neighbor too shallow to be used still rejects a line. Both lines of a blended pair of
    similar depth are rejected.

    In an optimized mask a line has one row per order and fiber, and the rows of the same center are
    one line, so a line isn't its own neighbor. Its rows are kept or rejected together.

    With ``min_separation`` and ``min_depth`` both 0, every line whose weight isn't negative is kept.

    Parameters
    ----------
    line_mask : LineMask
        The line mask, whose weights are the line depths.
    min_separation : float
        The distance in m/s within which another line can blend a line.
    max_blend_ratio : float
        The largest depth of a neighbor within ``min_separation``, as a fraction of the line's own
        depth, for which the line still counts as unblended.
    min_depth : float
        The smallest weight of a line that is kept.

    Returns
    -------
    LineMask
        The rows of ``line_mask`` whose lines are kept.
    """
    centers, rows_of_line = np.unique(line_mask.centers, return_inverse=True)
    depths = np.zeros(len(centers))
    depths[rows_of_line] = line_mask.weights

    # The deepest other line within min_separation of each line, on either side.
    lo = np.searchsorted(centers, centers * (1 - min_separation / scipy.constants.c))
    hi = np.searchsorted(centers, centers * (1 + min_separation / scipy.constants.c))
    neighbor_depths = np.array([
        max(depths[lo[i]:i].max(initial=0.0), depths[i + 1:hi[i]].max(initial=0.0)) for i in range(len(centers))
    ])

    keep = (neighbor_depths <= max_blend_ratio * depths) & (depths >= min_depth)
    return line_mask[keep[rows_of_line]]


def plot_line_mask(
    line_mask: LineMask,
    wave: np.ndarray,
    flux: np.ndarray,
    mask_blend_separation: float = _RVBIAS_BLEND_SEPARATION,
    mask_max_blend_ratio: float = _RVBIAS_MAX_BLEND_RATIO,
    mask_min_depth: float = _RVBIAS_MIN_DEPTH,
    title: str = "Line mask",
) -> go.Figure:
    """
    Plots the lines of a mask over a stellar template and returns the interactive Plotly figure.

    The template is divided by its continuum, found the same way :func:`find_lines` finds it, so
    the continuum is at 1. Each mask line is a vertical stick from 1 down to 1 minus its weight, so
    for a mask whose weights are depths the stick ends at the bottom of the line in the template.
    The lines that :func:`filter_blended_lines` keeps with the given settings are red, and the lines
    it rejects are gray. Hovering over the bottom of a stick shows the line's center and weight. An
    optimized mask is drawn with one stick per line, not one per order and fiber.

    The three filter settings are those of
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`, in the
    same units, so the plot shows the lines the CCF uses with the same values. Their defaults are
    the settings the rvbias-corrected masks are measured with.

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
    kept_mask = filter_blended_lines(line_mask, 1000.0 * mask_blend_separation, mask_max_blend_ratio, mask_min_depth)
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
            f"blend ratio {mask_max_blend_ratio:g}, min depth {mask_min_depth:g}"
        ),
        xaxis_title="Vacuum wavelength (um)",
        yaxis_title="Flux / continuum",
        hovermode="closest",
        template="plotly_white",
    )
    return fig


def get_line_mask_path(params: dict, rvbias_level: str | None = None) -> Path:
    """
    Returns the path of the line mask of a PHOENIX model, next to its PHOENIX download.

    The intrinsic mask is ``<PHOENIX file stem>.mask.fits``, and the rvbias-corrected masks are
    ``<PHOENIX file stem>.rvbias_L1.mask.fits`` and ``<PHOENIX file stem>.rvbias_L0.mask.fits``, for
    the corrections measured from L1 and from L0 spectra. The PHOENIX spectrum is downloaded if it
    isn't cached.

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
    suffix = ".mask.fits" if rvbias_level is None else f".rvbias_{rvbias_level}.mask.fits"
    return spectrum_path.with_name(spectrum_path.stem + suffix)


def make_line_mask_from_template(params: dict, use_cached: bool = True) -> LineMask:
    """
    Makes the intrinsic line mask of a PHOENIX model, saves it and returns it.

    The lines are every line bottom that :func:`find_lines` finds in the PHOENIX spectrum between
    ``_WAVE_MIN`` and ``_WAVE_MAX``, at its native resolution, blended or not. Each line's weight is
    its depth. The mask is saved at :func:`get_line_mask_path`.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    use_cached : bool
        Whether to load the saved mask when there is one made with the current ``_MIN_DEPTH``,
        instead of making it again.

    Returns
    -------
    LineMask
        The intrinsic line mask.
    """
    path = get_line_mask_path(params)
    if use_cached and path.exists():
        line_mask = LineMask.load(path)
        if line_mask.metadata.get("min_depth") == _MIN_DEPTH:
            return line_mask

    wave, flux = get_phoenix_spectrum(params)
    wave = wave.to_value(u.micron)
    flux = flux.value
    keep = (wave >= _WAVE_MIN) & (wave <= _WAVE_MAX)
    centers, depths = find_lines(wave[keep], flux[keep])

    line_mask = LineMask(
        centers,
        depths,
        metadata={
            "generator": "hispecdrp.primitives.utils.line_masks.make_line_mask_from_template",
            "phoenix_file": path.name.removesuffix(".mask.fits"),
            "wave_min_um": _WAVE_MIN,
            "wave_max_um": _WAVE_MAX,
            "continuum_width_m_s": _CONTINUUM_WIDTH,
            "min_depth": _MIN_DEPTH,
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
        metadata={
            **line_mask.metadata,
            "generator": "hispecdrp.primitives.utils.line_masks.correct_line_mask_rvbias",
            "max_rv_bias_m_s": max_rv_bias,
        },
    )
    # Sort the rows by order, then by center.
    return corrected[np.lexsort((corrected.centers, corrected.orders))]


def make_rvbias_corrected_line_mask(params: dict, level: str, use_cached: bool = True) -> LineMask:
    """
    Makes the rvbias-corrected line mask of a PHOENIX model, saves it and returns it.

    The PHOENIX spectrum is simulated in fiber 1 of BSPEC and RSPEC, noiseless, without the
    throughput and at zero stellar and barycentric velocity, and blaze corrected into L2 spectra.
    With ``level='L1'``, the spectra come straight from
    :func:`~hispecdrp.simulations.simulate_level1.simulate_L1`. With ``level='L0'``, they are rate
    maps from :func:`~hispecdrp.simulations.simulate_level0.simulate_L0` extracted by
    :class:`~hispecdrp.pipelines.stage1.stage1_pipeline.Stage1Pipeline`. Both use the LFC-derived
    wavelength solution. The RV of each line of the intrinsic mask from
    :func:`make_line_mask_from_template` is measured alone in each order of fiber 1 with the spline
    CCF (``mask_interp='spline'``), and :func:`correct_line_mask_rvbias` makes the optimized mask
    from those RVs. The CCF first rejects the blended and shallow lines with
    :func:`filter_blended_lines`, using ``_RVBIAS_BLEND_SEPARATION``, ``_RVBIAS_MAX_BLEND_RATIO``
    and ``_RVBIAS_MIN_DEPTH``, so the optimized mask has only the lines that passed. The optimized
    mask is then measured and corrected a second time, because dropping lines in the first
    correction changes the RVs of their neighbors. The mask is saved at
    ``get_line_mask_path(params, rvbias_level=level)``.

    The simulations and the pipeline take their calibrations from the calibration DB.

    Parameters
    ----------
    params : dict
        The PHOENIX parameters (``teff``, ``logg``, ``metallicity``, ``alpha``) for
        :func:`~hispecdrp.primitives.utils.phoenix.get_phoenix_spectrum`.
    level : str
        The level the spectra are simulated at, 'L1' or 'L0'.
    use_cached : bool
        Whether to load the saved mask when there is one made with the current ``_MIN_DEPTH`` and
        blend settings, instead of making it again.

    Returns
    -------
    LineMask
        The rvbias-corrected line mask, which is optimized.
    """
    path = get_line_mask_path(params, rvbias_level=level)
    if use_cached and path.exists():
        line_mask = LineMask.load(path)
        if (
            line_mask.metadata.get("min_depth") == _MIN_DEPTH
            and line_mask.metadata.get("blend_separation_km_s") == _RVBIAS_BLEND_SEPARATION
            and line_mask.metadata.get("max_blend_ratio") == _RVBIAS_MAX_BLEND_RATIO
            and line_mask.metadata.get("blend_min_depth") == _RVBIAS_MIN_DEPTH
        ):
            return line_mask

    l2_bspec = _simulate_L2(params, "BSPEC", level)
    l2_rspec = _simulate_L2(params, "RSPEC", level)

    # First pass, measured with the intrinsic mask.
    intrinsic_mask = make_line_mask_from_template(params, use_cached=use_cached)
    intrinsic_path = get_line_mask_path(params)
    rvccf = vstack([_measure_line_rvs(l2_bspec, intrinsic_path), _measure_line_rvs(l2_rspec, intrinsic_path)])
    line_mask = correct_line_mask_rvbias(intrinsic_mask, rvccf, fiber=1)

    # Second pass, measured with the first-pass mask, which is kept in a temporary file so that a
    # failed second pass leaves no rvbias-corrected mask behind.
    with tempfile.TemporaryDirectory() as tmp:
        first_pass_path = Path(tmp) / path.name
        line_mask.save(first_pass_path)
        rvccf = vstack([_measure_line_rvs(l2_bspec, first_pass_path), _measure_line_rvs(l2_rspec, first_pass_path)])
    line_mask = correct_line_mask_rvbias(line_mask, rvccf, fiber=1)

    line_mask.metadata["blend_separation_km_s"] = _RVBIAS_BLEND_SEPARATION
    line_mask.metadata["max_blend_ratio"] = _RVBIAS_MAX_BLEND_RATIO
    line_mask.metadata["blend_min_depth"] = _RVBIAS_MIN_DEPTH
    line_mask.save(path)
    return line_mask


def _simulate_L2(params: dict, spectrograph: str, level: str):
    """Simulates a noiseless, blaze-corrected L2 spectrum of a PHOENIX model at zero velocity in fiber 1, without the throughput, starting at ``level`` ('L1' or 'L0'), and returns it."""
    # Imported here because the CCF code imports LineMask from this module, and these modules
    # import the CCF code.
    from ...calibrations import WavelengthSolutionSelector
    from ...pipelines.stage1.stage1_pipeline import Stage1Pipeline
    from ...simulations.simulate_level0 import simulate_L0
    from ...simulations.simulate_level1 import simulate_L1
    from ..blaze_correction.blaze_correction_primitive import BlazeCorrectionPrimitive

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
    """Measures the RV of each unblended line of a mask alone in each order of fiber 1 of an L2 spectrum with the spline CCF and returns the wavelengths, orders, RVs and RV errors of the line-by-line RVCCF table."""
    # Imported here because the stellar RV primitive imports the CCF code, which imports LineMask
    # from this module.
    from ..stellar_rv.stellar_rv_primitive import StellarRVCCFPrimitive

    result = StellarRVCCFPrimitive.call(
        model_L2,
        algorithm="line_mask",
        mask_interp="spline",
        mask=str(mask_path),
        mask_blend_separation=_RVBIAS_BLEND_SEPARATION,
        mask_max_blend_ratio=_RVBIAS_MAX_BLEND_RATIO,
        mask_min_depth=_RVBIAS_MIN_DEPTH,
        ccf_input_velocity=0.0,
        do_fibers=["1"],
        chunk_width_vel="LBL",
        vel_bc=0.0,
        save_result=False,
        save_preview=False,
        show_preview=False,
    )
    return result.rvccf_fib1["WAVELENGTH", "ORDER", "RV", "RV_ERR"]
