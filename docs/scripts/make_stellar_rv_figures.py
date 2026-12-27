"""
Makes the schematic figures of the stellar line mask and stellar RV CCF pages of the documentation.

Most figures show made-up lines, spectra and CCFs and don't use the DRP. The figures of steps 4
to 7 of the line finder show a 3800 K PHOENIX model in one BSPEC order, with the quantities the
DRP's own functions find. Run it from the repository root with::

    python docs/scripts/make_stellar_rv_figures.py

The SVG files are written to ``docs/source/_static/images/algorithms/``.
"""

from pathlib import Path

import astropy.units as u
import matplotlib


matplotlib.use("Agg")
from matplotlib.patches import ConnectionPatch
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants
from scipy.interpolate import CubicSpline
import scipy.signal

from hispecdrp.primitives.utils.ccf import line_masks
from hispecdrp.primitives.utils.phoenix import get_phoenix_template


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "source" / "_static" / "images" / "algorithms"

# The primitive's default blend, depth, asymmetry and tilt cuts
MAX_BLEND_RATIO = 0.1
MIN_DEPTH = 0.02
MAX_ASYMMETRY = 0.075
MAX_TILT = 0.5

# The LSF FWHM in km/s the made-up lines are broadened by: the median FWHM of the 4409 LFC lines of
# the Zemax BSPEC fiber-1 LSF calibration (LFC_FITPARAMS_FIB1 of the simulated lsf.fits).
LSF_FWHM = 2.28

# The FWHM of a Gaussian of sigma 1
FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))

# The blend search distance in km/s, and the half width of the tilt window in observed FWHMs, as in
# line_masks.py
BLEND_SEARCH_DISTANCE = 30.0
TILT_WINDOW_WIDTHS = 1.5

# The farthest distance in km/s at which a line's local continuum is looked for, as in line_masks.py
MAX_CONTINUUM_DISTANCE = 1e-3 * line_masks._MAX_CONTINUUM_DISTANCE

# The PHOENIX model of the figures of the line finder's steps 4 to 7, and how far in microns past
# a BSPEC order's ends the template is kept for them
STEP_TEMPLATE = {"teff": 3800, "logg": 4.5, "metallicity": 0.0, "alpha": 0.0}
STEP_PAD = 0.003

# The examples of those figures, in microns, found in BSPEC orders 120 and 125 (fiber 1): two
# minima of the template 3 km/s apart that step 7 drops, and minima of the convolved template whose
# continuum is taken at 6 km/s on one side and at a maximum on the other, whose prominence is set by
# the highest maxima out to the first lower minimum, and with a small ripple on its red wing
BLENDED_PAIR_ORDER = 120
BLENDED_PAIR = (1.220066, 1.220078)
CONTINUUM_LINE_ORDER = 125
CONTINUUM_LINE = 1.169317
PROMINENCE_LINE_ORDER = 120
PROMINENCE_LINE = 1.216173
RIPPLE_LINE_ORDER = 120
RIPPLE_LINE = 1.218357

KEPT_COLOR = "crimson"
REJECTED_COLOR = "darkgray"
BLUE = "#1f77b4"
RED = "#d62728"

plt.rcParams.update(
    {
        "svg.hashsalt": "hispecdrp",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    },
)


def save_figure(fig, name):
    """Saves a figure as an SVG file in the output folder and closes it."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def make_gaussian_lines(x, centers, depths, sigma):
    """Returns a continuum of 1 with Gaussian absorption lines at the given centers and depths."""
    flux = np.ones_like(x)
    for center, depth in zip(centers, depths):
        flux -= depth * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return flux


def find_bottom(spline, lo, hi):
    """Returns the velocity of the lowest point of a spline between lo and hi (km/s), on a 0.0001 km/s grid."""
    vel = np.arange(lo, hi, 1e-4)
    return vel[np.argmin(spline(vel))]


def broaden_gaussian_lines(x, centers, depths, sigmas):
    """Returns Gaussian absorption lines on a continuum of 1 convolved with a Gaussian LSF of FWHM ``LSF_FWHM``, which keeps each line's area."""
    lsf_sigma = LSF_FWHM / FWHM_PER_SIGMA
    flux = np.ones_like(x)
    for center, depth, sigma in zip(centers, depths, sigmas):
        observed_sigma = np.hypot(sigma, lsf_sigma)
        flux -= depth * sigma / observed_sigma * np.exp(-0.5 * ((x - center) / observed_sigma) ** 2)
    return flux


def calc_line_values(spline, vel, bottom):
    """
    Returns the local continuum, depth and prominence of a line, and the left and right velocities where its continuum is taken, as steps 3 and 4 of the line mask page find them.

    The prominence is the lower of the highest maxima on each side out to the first lower minimum
    (or the end of the spectrum), minus the flux at the minimum, over the continuum.
    """
    left, right = calc_line_local_continuum_points(spline, bottom)
    continuum = min(spline(left), spline(right))
    roots = spline.derivative().roots(extrapolate=False)
    roots = roots[np.isfinite(roots)]
    extrema = np.concatenate([[vel[0]], roots, [vel[-1]]])
    bottom_index = 1 + np.argmin(np.abs(roots - bottom))
    prominence = scipy.signal.peak_prominences(-spline(extrema), [bottom_index])[0][0] / continuum
    depth = 1.0 - spline(bottom) / continuum
    return continuum, depth, prominence, left, right


def calc_line_asymmetry(spline, bottom, continuum, left, right):
    """
    Returns the asymmetry of a line about its bottom, as defined on the line mask page, and the offset Delta lambda_A (as a velocity, km/s) out to which it is measured.

    On each side, Delta lambda_A is where the flux first rises to the continuum, or the continuum point when it
    doesn't sooner, and the nearer of the two sides is used.
    """
    side_widths = []
    for end in (left, right):
        distance = np.arange(0.0, abs(end - bottom), 1e-3)
        reached = np.flatnonzero(spline(bottom + np.sign(end - bottom) * distance) >= continuum)
        side_widths.append(distance[reached[0]] if len(reached) > 0 else abs(end - bottom))
    v_a = min(side_widths)
    shift = np.linspace(0.0, v_a, 200)
    f_red = spline(bottom + shift) / continuum
    f_blue = spline(bottom - shift) / continuum
    f_sym = 0.5 * (f_red + f_blue)
    f_asym = 0.5 * (f_red - f_blue)
    asymmetry = np.trapezoid(np.abs(f_asym), shift) / np.trapezoid(np.abs(1.0 - f_sym), shift)
    return asymmetry, v_a


def calc_line_neighbor_absorption(centers, prominences, widths):
    """
    Returns the largest modeled absorption of a neighbor at each line's near half maximum, as the blend test of the line mask page models it.

    The centers and the intrinsic FWHMs ``widths`` are in km/s, and each line is broadened by
    ``LSF_FWHM``.
    """
    observed_widths = np.hypot(widths, LSF_FWHM)
    observed_prominences = prominences * widths / observed_widths
    absorption = np.zeros(len(centers))
    for i in range(len(centers)):
        distance = np.abs(centers - centers[i])
        is_neighbor = (distance > 0) & (distance < BLEND_SEARCH_DISTANCE)
        reach = np.maximum(distance[is_neighbor] - 0.5 * observed_widths[i], 0.0)
        if np.any(is_neighbor):
            absorption[i] = np.max(
                observed_prominences[is_neighbor]
                * np.exp(-4 * np.log(2) * reach**2 / observed_widths[is_neighbor] ** 2),
            )
    return absorption


def calc_line_tilt(spline, center, observed_width):
    """
    Returns the tilt of a line in a broadened spectrum, as line_masks.calc_line_tilt measures it, the velocities of the window's two edges, and the fitted straight line at them.

    A straight line is fit by least squares to the spectrum over the whole window,
    ``TILT_WINDOW_WIDTHS`` times the line's observed FWHM on either side of its center, and the
    tilt is the fit's change across the window over how far the center is below the window edges'
    average.
    """
    half_width = TILT_WINDOW_WIDTHS * observed_width
    edges = np.array([center - half_width, center + half_width])
    first_integral = spline.antiderivative()
    second_integral = first_integral.antiderivative()
    # The fit's mean over the window, and its change across it from the integral of (v - center) * flux
    mean = (first_integral(edges[1]) - first_integral(edges[0])) / (2.0 * half_width)
    moment = half_width * (first_integral(edges[1]) + first_integral(edges[0])) - (
        second_integral(edges[1]) - second_integral(edges[0])
    )
    flux_change = 3.0 * moment / half_width**2
    depth = 0.5 * (spline(edges[0]) + spline(edges[1])) - spline(center)
    tilt = np.abs(flux_change) / depth if depth > 0 else np.inf
    return tilt, edges, mean + 0.5 * flux_change * np.array([-1.0, 1.0])


def calc_line_local_continuum_points(spline, bottom):
    """
    Returns the velocities (km/s) on the left and right of a line where its local continuum is taken, as step 3 of the line mask page finds them.

    On each side, the continuum is taken at the nearest root of the spline's slope or
    ``MAX_CONTINUUM_DISTANCE``, whichever comes first.
    """
    # The bottom is a root of the slope, so the wings end at the roots before and after it. Where
    # the slope is zero over a whole interval, roots() returns a NaN, which is dropped as the DRP does.
    roots = spline.derivative().roots(extrapolate=False)
    roots = roots[np.isfinite(roots)]
    i = np.argmin(np.abs(roots - bottom))
    left_end = max(roots[i - 1], bottom - MAX_CONTINUUM_DISTANCE)
    right_end = min(roots[i + 1], bottom + MAX_CONTINUUM_DISTANCE)
    return [left_end, right_end]


def run_line_finder_steps(order):
    """
    Runs steps 1 to 7 of find_stellar_lines on a BSPEC order of the ``STEP_TEMPLATE`` model with the DRP's own functions, and returns what each step finds in a dict.

    The template is kept from ``STEP_PAD`` below the order to ``STEP_PAD`` above it, and the
    convolved template is that order's, convolved as _measure_convolved_lines convolves it. The dict
    holds the spline of the template (``spline``) and of the convolved template (``convolved``), the
    ends of the convolved range (``grid_ends``), the minima of the template (``bottoms_all``), for
    each pass of steps 3 to 5 the minima and maxima of the convolved template, their continuum, the
    wavelengths where it is taken, and the prominence (``passes``, a list of dicts), and whether
    step 7 keeps each minimum of the template (``found``).
    """
    order_values = line_masks.SPECTRAL_RESOLUTIONS[line_masks._RESOLUTION_FIBER][order]
    wave, flux = get_phoenix_template(STEP_TEMPLATE)
    wave = wave.to_value(u.micron)
    flux = flux.value
    keep = (wave > order_values["wave_min"] - STEP_PAD) & (
        wave < order_values["wave_max"] + STEP_PAD
    )
    wave = wave[keep]
    flux = flux[keep]

    # Step 6: the minima of the template, which step 7 matches
    spline = CubicSpline(wave, flux)
    roots = np.unique(spline.derivative().roots(extrapolate=False))
    roots = roots[np.isfinite(roots)]
    bottoms = roots[spline(roots, 2) > 0]

    # Steps 1 and 2: the convolved template of this order and its minima, with its maxima for step 3
    pad = (
        2 * line_masks._TILT_WINDOW_WIDTHS * line_masks._MAX_CONTINUUM_DISTANCE
        + line_masks._MAX_MATCH_DISTANCE
    )
    grid, convolved = line_masks._convolve_order(spline, wave, order_values, pad)
    convolved_spline = CubicSpline(grid, convolved)
    convolved_roots = np.unique(convolved_spline.derivative().roots(extrapolate=False))
    convolved_roots = convolved_roots[np.isfinite(convolved_roots)]
    is_bottom = convolved_spline(convolved_roots, 2) > 0
    pass_bottoms = convolved_roots[is_bottom]
    pass_tops = convolved_roots[~is_bottom]

    # Steps 3 to 5 in the convolved template, repeated until no minimum is below min_prominence
    passes = []
    while True:
        extrema = np.concatenate(
            [[grid[0]], np.sort(np.concatenate([pass_bottoms, pass_tops])), [grid[-1]]],
        )
        continuum, left, right = line_masks._calc_local_continuum(
            convolved_spline,
            extrema,
            pass_bottoms,
            line_masks._MAX_CONTINUUM_DISTANCE,
        )
        bottom_index = np.searchsorted(extrema, pass_bottoms)
        prominence = (
            scipy.signal.peak_prominences(-convolved_spline(extrema), bottom_index)[0] / continuum
        )
        small = prominence < 0.01
        passes.append(
            {
                "bottoms": pass_bottoms,
                "tops": pass_tops,
                "extrema": extrema,
                "continuum": continuum,
                "left": left,
                "right": right,
                "prominence": prominence,
                "small": small,
            },
        )
        if not np.any(small):
            break
        pass_bottoms, pass_tops = line_masks._drop_minima(
            convolved_spline,
            pass_bottoms,
            pass_tops,
            small,
        )

    # Step 7: a minimum of the template is a line when a kept minimum of the convolved template is near
    nearest = np.clip(np.searchsorted(pass_bottoms, bottoms), 1, len(pass_bottoms) - 1)
    match_distance = np.minimum(
        np.abs(bottoms - pass_bottoms[nearest - 1]),
        np.abs(bottoms - pass_bottoms[nearest]),
    )
    found = match_distance / bottoms * scipy.constants.c <= line_masks._MAX_MATCH_DISTANCE
    return {
        "wave": wave,
        "spline": spline,
        "convolved": convolved_spline,
        "grid_ends": (grid[0], grid[-1]),
        "bottoms_all": bottoms,
        "found": found,
        "passes": passes,
    }


def make_line_mask_example():
    """Makes the figure of the lines a mask holds over its spectrum, and which ones the CCF keeps."""
    # Lines 1 km/s wide (sigma), like PHOENIX lines at their native resolution, on a velocity axis
    vel = np.arange(-90.0, 110.0, 0.02)
    centers = [-65.0, -40.0, -8.0, -4.5, 30.0, 31.8, 55.0, 85.0]
    depths = [0.55, 0.30, 0.50, 0.35, 0.60, 0.40, 0.015, 0.45]
    flux = make_gaussian_lines(vel, centers, depths, 1.0)
    spline = CubicSpline(vel, flux)

    # The lines of the mask, its minima. The lines at 30 and 31.8 km/s blend into a single minimum,
    # which is the mask's only line there.
    line_vel = np.array(
        [
            find_bottom(spline, lo, hi)
            for lo, hi in (
                (-67, -63),
                (-42, -38),
                (-10, -6.3),
                (-6.2, -2),
                (28, 34),
                (53, 57),
                (83, 87),
            )
        ],
    )
    values = [calc_line_values(spline, vel, v) for v in line_vel]
    line_depths = np.array([value[1] for value in values])
    prominences = np.array([value[2] for value in values])
    widths = np.full(len(line_vel), FWHM_PER_SIGMA)

    # Why the CCF keeps or rejects each line, with the cuts in the order the CCF applies them
    absorption = calc_line_neighbor_absorption(line_vel, prominences, widths)
    observed_widths = np.hypot(widths, LSF_FWHM)
    broadened_flux = broaden_gaussian_lines(vel, centers, depths, np.ones(len(centers)))
    broadened_spline = CubicSpline(vel, broadened_flux)
    reasons = []
    for i, (v, value) in enumerate(zip(line_vel, values)):
        asymmetry = calc_line_asymmetry(spline, v, value[0], value[3], value[4])[0]
        if absorption[i] > MAX_BLEND_RATIO * line_depths[i] * widths[i] / observed_widths[i]:
            reasons.append("blended")
        elif line_depths[i] < MIN_DEPTH:
            reasons.append("shallow")
        elif asymmetry > MAX_ASYMMETRY:
            reasons.append(f"asymmetric\n({asymmetry:.3f})")
        elif calc_line_tilt(broadened_spline, v, observed_widths[i])[0] > MAX_TILT:
            reasons.append("tilted")
        else:
            reasons.append("kept")

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(vel, flux, color="black", linewidth=1)
    n_blended = 0
    for v, depth, reason in zip(line_vel, line_depths, reasons):
        is_kept = reason == "kept"
        color = KEPT_COLOR if is_kept else REJECTED_COLOR
        ax.plot([v, v], [1.0, 1.0 - depth], color=color, linewidth=2.5)
        xytext = (0, -14)
        ha = "center"
        if reason == "blended":
            # The two lines of the blended pair are labeled on their outer sides
            xytext = (-6, -14) if n_blended == 0 else (6, -14)
            ha = "right" if n_blended == 0 else "left"
            n_blended += 1
        ax.annotate(
            reason,
            (v, 1.0 - depth),
            xytext=xytext,
            textcoords="offset points",
            ha=ha,
            va="top",
            fontsize=8,
            color=color if is_kept else "dimgray",
        )
    ax.set_ylim(0.1, 1.1)
    ax.set_xlabel("Velocity (km/s)")
    ax.set_ylabel("Flux / continuum")
    ax.plot([], [], color=KEPT_COLOR, linewidth=2.5, label="Line used by the CCF")
    ax.plot([], [], color=REJECTED_COLOR, linewidth=2.5, label="Line rejected by the CCF")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save_figure(fig, "line_mask_example")


def make_asymmetric_line_figure():
    """Makes the figure of two nearly blended lines with a single minimum, which the asymmetry cut rejects."""
    vel = np.arange(-40.0, 40.0, 0.02)
    flux = make_gaussian_lines(vel, [0.0, 1.8], [0.6, 0.4], 1.0)
    spline = CubicSpline(vel, flux)
    bottom = find_bottom(spline, -2.0, 4.0)
    continuum, _, _, left, right = calc_line_values(spline, vel, bottom)
    asymmetry, v_a = calc_line_asymmetry(spline, bottom, continuum, left, right)

    fig, (ax_line, ax_fold) = plt.subplots(
        1,
        2,
        figsize=(10, 3.4),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )

    # The blend and its two lines
    ax_line.plot(
        vel,
        make_gaussian_lines(vel, [0.0], [0.6], 1.0),
        color="gray",
        linestyle=":",
        linewidth=1,
        label="Line 1",
    )
    ax_line.plot(
        vel,
        make_gaussian_lines(vel, [1.8], [0.4], 1.0),
        color="gray",
        linestyle="--",
        linewidth=1,
        label="Line 2",
    )
    ax_line.plot(vel, flux, color="black", linewidth=1.5, label="Spectrum")
    ax_line.plot(bottom, spline(bottom), "o", color=KEPT_COLOR, label="The only minimum found")
    ax_line.annotate(
        "the red side almost\nlevels off, but has\nno minimum of its own",
        xy=(2.3, 0.55),
        xytext=(3.4, 0.38),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "dimgray"},
    )
    ax_line.set_xlim(-5, 7)
    ax_line.set_xlabel("Velocity (km/s)")
    ax_line.set_ylabel("Flux / continuum")
    ax_line.legend(loc="lower left", frameon=False, fontsize=8)
    ax_line.set_title("(a) Two lines blended into one minimum", fontsize=12)

    # The two sides of the minimum folded onto each other, divided by the line's local continuum
    shift = np.linspace(0.0, 1.5 * v_a, 400)
    f_red = spline(bottom + shift) / continuum
    f_blue = spline(bottom - shift) / continuum
    ax_fold.plot(shift, f_blue, color=BLUE, label=r"blue side, $f_-(\Delta\lambda)$")
    ax_fold.plot(shift, f_red, color=RED, label=r"red side, $f_+(\Delta\lambda)$")
    inside = shift <= v_a
    ax_fold.fill_between(
        shift[inside],
        f_blue[inside],
        f_red[inside],
        color="orange",
        alpha=0.4,
        label="antisymmetric part",
    )
    ax_fold.axhline(1.0, color="dimgray", linestyle=":", linewidth=1)
    ax_fold.axvline(v_a, color="dimgray", linestyle="--", linewidth=1)
    ax_fold.text(
        v_a + 0.05,
        0.5,
        rf"$\Delta\lambda_A$ = {v_a:.2f} km/s",
        fontsize=8,
        color="dimgray",
    )
    ax_fold.text(
        0.97,
        0.05,
        f"asymmetry = {asymmetry:.3f} > {MAX_ASYMMETRY}\nso the line is rejected",
        transform=ax_fold.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
    )
    ax_fold.set_xlabel(r"Offset from the minimum, $\Delta\lambda$ (as a velocity, km/s)")
    ax_fold.set_ylabel("Flux / continuum")
    ax_fold.legend(loc="upper left", frameon=False, fontsize=8)
    ax_fold.set_title("(b) The two sides of the minimum", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "line_mask_asymmetric_blend")


def make_tilted_line_figure():
    """Makes the figure of a line on the wing of a broad, deeper line, whose broadened spectrum slopes under it, so the tilt cut rejects it."""
    vel = np.arange(-40.0, 40.0, 0.02)
    # The line at 0 km/s and a deeper, broader line 12 km/s to its red, at the mask's resolution and
    # broadened by the LSF
    centers = [0.0, 12.0]
    depths = [0.3, 0.5]
    sigmas = [1.0, 5.0]
    flux = (
        make_gaussian_lines(vel, centers[:1], depths[:1], sigmas[0])
        + make_gaussian_lines(vel, centers[1:], depths[1:], sigmas[1])
        - 1.0
    )
    spline = CubicSpline(vel, flux)
    broadened_spline = CubicSpline(vel, broaden_gaussian_lines(vel, centers, depths, sigmas))

    # The line's center is the minimum of the unbroadened spectrum, as the line finder finds it, and
    # its observed FWHM is its own FWHM and the LSF FWHM added in quadrature
    bottom = find_bottom(spline, -2.0, 2.0)
    observed_width = np.hypot(FWHM_PER_SIGMA * sigmas[0], LSF_FWHM)
    tilt, edges, fit = calc_line_tilt(broadened_spline, bottom, observed_width)
    edge_flux = broadened_spline(edges)
    edge_mean = 0.5 * (edge_flux[0] + edge_flux[1])
    f_center = broadened_spline(bottom)
    window_vel = vel[(vel >= edges[0]) & (vel <= edges[1])]

    fig, (ax_line, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(10, 3.4),
        gridspec_kw={"width_ratios": [1.3, 1]},
    )

    # The line and its neighbor, at the mask's resolution and broadened, with the tilt window
    ax_line.plot(
        vel,
        flux,
        color="gray",
        linestyle=":",
        linewidth=1,
        label="Spectrum at the mask's resolution",
    )
    ax_line.plot(
        vel,
        broadened_spline(vel),
        color="black",
        linewidth=1.5,
        label=f"Broadened by a {LSF_FWHM} km/s LSF",
    )
    ax_line.axvspan(
        edges[0],
        edges[1],
        color=BLUE,
        alpha=0.12,
        label=r"Tilt window, $\pm 1.5\,\mathrm{FWHM}_\mathrm{eff}$",
    )
    ax_line.text(
        16.5,
        0.5,
        "deeper, broader\nneighbor",
        ha="left",
        va="center",
        fontsize=8,
        color="dimgray",
    )
    ax_line.set_xlim(-10, 28)
    ax_line.set_ylim(0.4, 1.05)
    ax_line.set_xlabel("Velocity (km/s)")
    ax_line.set_ylabel("Flux / continuum")
    ax_line.legend(loc="lower left", frameon=False, fontsize=8)
    ax_line.set_title("(a) A line on the wing of a deeper line", fontsize=12)

    # The window close up, with the straight-line fit, its edges and the line's center
    ax_zoom.plot(
        window_vel,
        broadened_spline(window_vel),
        color="black",
        linewidth=1.5,
        label="Broadened spectrum",
    )
    ax_zoom.plot(edges, fit, color=RED, linewidth=1.5, label="Straight-line fit")
    ax_zoom.plot(
        edges,
        edge_flux,
        "o",
        color=BLUE,
        label=r"Window edges, $\tilde F_-$ and $\tilde F_+$",
    )
    ax_zoom.plot(
        bottom,
        f_center,
        "o",
        color=KEPT_COLOR,
        label=r"Line center, $\tilde F(\lambda_0)$",
    )
    ax_zoom.axhline(edge_mean, color=BLUE, linestyle="--", linewidth=1)
    ax_zoom.text(
        0.97,
        0.05,
        f"tilt = {abs(fit[-1] - fit[0]):.3f} / {edge_mean - f_center:.3f}\n= {tilt:.2f} > {MAX_TILT}, so the line is rejected",
        transform=ax_zoom.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
    )
    ax_zoom.set_ylim(0.68, 1.02)
    ax_zoom.set_xlabel("Velocity (km/s)")
    ax_zoom.set_ylabel("Flux / continuum")
    ax_zoom.legend(loc="upper right", frameon=False, fontsize=7.5)
    ax_zoom.set_title("(b) The slope across the window", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "line_mask_tilted_line")


def calc_velocity(wave, center):
    """Returns the velocity in km/s of each wavelength relative to ``center`` (both in microns)."""
    return (np.asarray(wave) / center - 1.0) * scipy.constants.c / 1e3


def get_nearest(values, target):
    """Returns the element of ``values`` nearest ``target``."""
    return values[np.argmin(np.abs(values - target))]


def make_blended_minima_figure():
    """Makes the figure of step 7: two minima of the 3800 K template 3 km/s apart that blend into a single minimum of the convolved template, so step 7 drops both."""
    steps = run_line_finder_steps(BLENDED_PAIR_ORDER)
    spline = steps["spline"]
    convolved = steps["convolved"]
    pair = np.array([get_nearest(steps["bottoms_all"], wave) for wave in BLENDED_PAIR])
    center = pair.mean()
    wave = center * (1 + np.linspace(-12.0, 12.0, 2000) * 1e3 / scipy.constants.c)
    vel = calc_velocity(wave, center)
    scale = np.max(spline(wave))

    # The kept minima of the convolved template in the window, and each minimum's distance to the nearest
    convolved_minima = steps["passes"][-1]["bottoms"]
    in_window = (convolved_minima > wave[0]) & (convolved_minima < wave[-1])
    convolved_minima = convolved_minima[in_window]
    distance = [np.min(np.abs(calc_velocity(convolved_minima, bottom))) for bottom in pair]

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(vel, spline(wave) / scale, color="black", linewidth=1.5, label=r"Template $F$")
    ax.plot(
        vel,
        convolved(wave) / scale,
        color=BLUE,
        linewidth=1.5,
        label=r"Convolved template $\tilde F$",
    )
    ax.plot(
        calc_velocity(pair, center),
        spline(pair) / scale,
        "x",
        color=RED,
        markersize=8,
        mew=2,
        label=r"Minima of $F$, dropped",
    )
    ax.plot(
        calc_velocity(convolved_minima, center),
        convolved(convolved_minima) / scale,
        "o",
        color=BLUE,
        label=r"Minimum of $\tilde F$",
    )
    for bottom, d, side in zip(pair, distance, ("right", "left")):
        ax.annotate(
            f"{1e3 * d:.0f} m/s from the\nminimum of $\\tilde F$",
            (calc_velocity(bottom, center), spline(bottom) / scale),
            xytext=(-10, 0) if side == "right" else (10, 0),
            textcoords="offset points",
            ha=side,
            va="center",
            fontsize=8,
            color=RED,
        )
    ax.set_ylim(None, 1.07)
    ax.set_xlabel(f"Velocity from {center:.5f} µm (km/s)")
    ax.set_ylabel("Flux (normalized)")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    ax.set_title(
        f"Two minima {abs(np.diff(calc_velocity(pair, center))[0]):.1f} km/s apart blend into one",
        fontsize=12,
    )
    fig.tight_layout()
    save_figure(fig, "line_mask_blended_minima")


def make_local_continuum_figure():
    """Makes the figure of step 3: a minimum of the convolved 3800 K template whose continuum is taken 6 km/s out on one side and at the nearest kept maximum on the other."""
    steps = run_line_finder_steps(CONTINUUM_LINE_ORDER)
    convolved = steps["convolved"]
    last = steps["passes"][-1]
    i = np.argmin(np.abs(last["bottoms"] - CONTINUUM_LINE))
    bottom = last["bottoms"][i]
    continuum = last["continuum"][i]
    ends = [last["left"][i], last["right"][i]]
    wave = bottom * (1 + np.linspace(-11.0, 11.0, 2000) * 1e3 / scipy.constants.c)
    vel = calc_velocity(wave, bottom)
    tops = last["tops"][(last["tops"] > wave[0]) & (last["tops"] < wave[-1])]

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axvspan(
        -MAX_CONTINUUM_DISTANCE,
        MAX_CONTINUUM_DISTANCE,
        color="gray",
        alpha=0.08,
        label=f"Within {MAX_CONTINUUM_DISTANCE:g} km/s of the minimum",
    )
    ax.plot(
        vel,
        convolved(wave) / continuum,
        color="black",
        linewidth=1.5,
        label=r"Convolved template $\tilde F$",
    )
    ax.plot(
        0.0,
        convolved(bottom) / continuum,
        "o",
        color=KEPT_COLOR,
        label=r"Minimum of $\tilde F$",
    )
    for end in ends:
        end_vel = calc_velocity(end, bottom)
        reached_cap = np.isclose(abs(end_vel), MAX_CONTINUUM_DISTANCE, atol=1e-3)
        text = (
            f"{MAX_CONTINUUM_DISTANCE:g} km/s, no kept\nmaximum nearer"
            if reached_cap
            else "nearest kept\nmaximum"
        )
        ax.plot(end_vel, convolved(end) / continuum, "s", color=BLUE, markersize=9)
        ax.annotate(
            text,
            (end_vel, convolved(end) / continuum),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            color=BLUE,
        )
    ax.axhline(1.0, color=BLUE, linestyle="--", linewidth=1)
    ax.text(
        -10.8,
        1.0,
        r"$\tilde F_c$, the lower side",
        ha="left",
        va="bottom",
        fontsize=8,
        color=BLUE,
    )
    ax.plot([], [], "s", color=BLUE, label="Where each side's continuum is taken")
    ax.plot(
        calc_velocity(tops, bottom),
        convolved(tops) / continuum,
        "^",
        color="white",
        markeredgecolor="black",
        markersize=5,
        label="Kept maxima",
    )
    ax.set_xlim(-11, 11)
    ax.set_xlabel(f"Velocity from the minimum at {bottom:.5f} µm (km/s)")
    ax.set_ylabel(r"$\tilde F / \tilde F_c$")
    ax.legend(loc="lower left", frameon=False, fontsize=7.5)
    ax.set_title("The local continuum of a minimum", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "line_mask_local_continuum")


def make_prominence_figure():
    """Makes the figure of step 4: the prominence of a minimum of the convolved 3800 K template, from the highest maxima on each side out to the first lower minimum."""
    steps = run_line_finder_steps(PROMINENCE_LINE_ORDER)
    convolved = steps["convolved"]
    last = steps["passes"][-1]
    i = np.argmin(np.abs(last["bottoms"] - PROMINENCE_LINE))
    bottom = last["bottoms"][i]
    continuum = last["continuum"][i]

    # The bases of the prominence, the highest maxima on each side out to the first lower minimum
    extrema = last["extrema"]
    bottom_index = np.searchsorted(extrema, bottom)
    _, left_base, right_base = scipy.signal.peak_prominences(-convolved(extrema), [bottom_index])
    bases = extrema[[left_base[0], right_base[0]]]
    f_top = np.min(convolved(bases))
    prominence = (f_top - convolved(bottom)) / continuum
    # The first minimum lower than the line on each side, which ends the search for its maximum
    lower_minima = last["bottoms"][convolved(last["bottoms"]) < convolved(bottom)]
    first_lower = np.array(
        [lower_minima[lower_minima < bottom].max(), lower_minima[lower_minima > bottom].min()],
    )

    reach = np.max(np.abs(calc_velocity(first_lower, bottom))) + 2.0
    wave = bottom * (1 + np.linspace(-reach, reach, 4000) * 1e3 / scipy.constants.c)
    vel = calc_velocity(wave, bottom)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(
        vel,
        convolved(wave) / continuum,
        color="black",
        linewidth=1,
        label=r"Convolved template $\tilde F$",
    )
    ax.plot(
        0.0,
        convolved(bottom) / continuum,
        "o",
        color=KEPT_COLOR,
        label=r"Minimum of $\tilde F$",
    )
    ax.plot(
        calc_velocity(first_lower, bottom),
        convolved(first_lower) / continuum,
        "v",
        color="dimgray",
        label="First lower minimum on each side",
    )
    ax.plot(
        calc_velocity(bases, bottom),
        convolved(bases) / continuum,
        "s",
        color=BLUE,
        markersize=7,
        label="Highest maximum on each side",
    )
    ax.axhline(f_top / continuum, color=BLUE, linestyle="--", linewidth=1)
    ax.text(
        vel[-1],
        f_top / continuum - 0.004,
        r"$F_\mathrm{top}$, the lower of the two",
        ha="right",
        va="top",
        fontsize=8,
        color=BLUE,
    )
    x_arrow = 0.03 * reach
    ax.annotate(
        "",
        xy=(x_arrow, f_top / continuum),
        xytext=(x_arrow, convolved(bottom) / continuum),
        arrowprops={"arrowstyle": "<->", "color": KEPT_COLOR},
    )
    ax.text(
        2 * x_arrow,
        0.5 * (f_top + convolved(bottom)) / continuum,
        f"$P$ = {prominence:.3f}",
        fontsize=8.5,
        color=KEPT_COLOR,
        va="center",
    )
    ax.set_xlim(vel[0], vel[-1])
    ax.set_ylim(None, 1.01 * np.max(convolved(wave)) / continuum)
    ax.set_xlabel(f"Velocity from the minimum at {bottom:.5f} µm (km/s)")
    ax.set_ylabel(r"$\tilde F / \tilde F_c$")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)
    ax.set_title("The prominence of a minimum", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "line_mask_prominence")


def make_small_ripple_figure():
    """Makes the figure of step 5: a small ripple on the wing of a minimum of the convolved template, dropped with the maximum next to it, after which the minimum's continuum is taken farther out."""
    steps = run_line_finder_steps(RIPPLE_LINE_ORDER)
    spline = steps["convolved"]
    first = steps["passes"][0]
    last = steps["passes"][-1]
    i_last = np.argmin(np.abs(last["bottoms"] - RIPPLE_LINE))
    bottom = last["bottoms"][i_last]
    i_first = np.argmin(np.abs(first["bottoms"] - bottom))
    wave = bottom * (1 + np.linspace(-11.0, 11.0, 2000) * 1e3 / scipy.constants.c)
    vel = calc_velocity(wave, bottom)
    scale = last["continuum"][i_last]
    is_ripple = first["small"] & (first["bottoms"] > wave[0]) & (first["bottoms"] < wave[-1])
    ripples = first["bottoms"][is_ripple]
    ripple_prominence = first["prominence"][is_ripple]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    panels = [
        (axes[0], first, i_first, "(a) First pass, with the ripple"),
        (axes[1], last, i_last, "(b) After the ripple is dropped"),
    ]
    for ax, step_pass, i, title in panels:
        tops = step_pass["tops"][(step_pass["tops"] > wave[0]) & (step_pass["tops"] < wave[-1])]
        ax.plot(vel, spline(wave) / scale, color="black", linewidth=1.5)
        ax.plot(0.0, spline(bottom) / scale, "o", color=KEPT_COLOR, label=r"Minimum of $\tilde F$")
        ends = np.array([step_pass["left"][i], step_pass["right"][i]])
        ax.plot(
            calc_velocity(ends, bottom),
            spline(ends) / scale,
            "s",
            color=BLUE,
            markersize=9,
            label="Where the continuum is taken",
        )
        ax.plot(
            calc_velocity(tops, bottom),
            spline(tops) / scale,
            "^",
            color="white",
            markeredgecolor="black",
            markersize=5,
            label="Kept maxima",
        )
        ax.axhline(step_pass["continuum"][i] / scale, color=BLUE, linestyle="--", linewidth=1)
        ax.set_xlim(-11, 11)
        ax.set_xlabel(f"Velocity from the minimum at {bottom:.5f} µm (km/s)")
        ax.set_title(title, fontsize=12)
    axes[0].plot(
        calc_velocity(ripples, bottom),
        spline(ripples) / scale,
        "x",
        color=RED,
        markersize=8,
        mew=2,
        label="Small ripples",
    )
    for ripple, prominence in zip(ripples, ripple_prominence):
        ripple_vel = calc_velocity(ripple, bottom)
        axes[0].annotate(
            f"$P$ = {prominence:.3f} < 0.01",
            (ripple_vel, spline(ripple) / scale),
            xytext=(-6 if ripple_vel < -9.0 else 0, -14),
            textcoords="offset points",
            ha="left" if ripple_vel < -9.0 else "center",
            va="top",
            fontsize=8,
            color=RED,
        )
    axes[0].set_ylabel(r"$\tilde F / \tilde F_c$")
    axes[0].legend(loc="lower left", frameon=False, fontsize=7.5)
    fig.tight_layout()
    save_figure(fig, "line_mask_small_ripple")


def make_mask_ccf_figure():
    """Makes the figure of a line mask shifted across a spectrum and the CCF it traces out."""
    x = np.linspace(-45.0, 45.0, 3000)
    line_x = np.array([-30.0, -12.0, 4.0, 22.0, 35.0])
    line_depth = np.array([0.45, 0.7, 0.3, 0.6, 0.4])
    flux = make_gaussian_lines(x, line_x, line_depth, 2.0)
    vel_grid = np.linspace(-8.0, 8.0, 161)
    ccf = np.array(
        [
            np.sum(line_depth * np.interp(line_x + v, x, flux)) / np.sum(line_depth)
            for v in vel_grid
        ],
    )

    trial_vels = [-2.5, 0.0, 4.0]
    labels = [r"$v_1$", r"$v_2$", r"$v_3$"]
    fig = plt.figure(figsize=(11, 5.2))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], wspace=0.35, hspace=0.45)
    ax_ccf = fig.add_subplot(grid[:, 1])
    ax_ccf.plot(vel_grid, ccf, color="black", linewidth=1.5)
    ax_ccf.set_xlabel("Trial velocity v (km/s)", fontsize=12)
    ax_ccf.set_ylabel("CCF: weighted mean flux of the lines", fontsize=12)
    ax_ccf.set_title("The CCF", fontsize=12)

    for row, (v, label) in enumerate(zip(trial_vels, labels)):
        ax = fig.add_subplot(grid[row, 0])
        ax.plot(x, flux, color="black", linewidth=1)
        # Each mask line is a delta function from the bottom of the axes, rising past the
        # continuum by an amount that grows with its weight
        for center, depth in zip(line_x + v, line_depth):
            ax.plot(
                [center, center],
                [0.2, 1.0 + 0.2 * depth],
                color=KEPT_COLOR,
                linewidth=2,
                zorder=1,
            )
            ax.plot(
                center,
                np.interp(center, x, flux),
                "o",
                color=KEPT_COLOR,
                markersize=4,
                zorder=3,
            )
        ax.set_ylim(0.2, 1.18)
        ax.set_xlim(-45, 45)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(0.01, 0.06, f"mask at {label}", transform=ax.transAxes, fontsize=12)
        if row == 0:
            ax.set_title(
                "Mask lines (weight = stick length) shifted to a trial velocity",
                fontsize=12,
            )
        if row == 2:
            ax.set_xlabel("Velocity along the spectrum (km/s)", fontsize=12)
        ccf_value = np.interp(v, vel_grid, ccf)
        ax_ccf.plot(v, ccf_value, "o", color=KEPT_COLOR, markersize=7)
        ax_ccf.annotate(
            label,
            (v, ccf_value),
            xytext=(8, -4),
            textcoords="offset points",
            fontsize=18,
        )
        arrow = ConnectionPatch(
            xyA=(45, 0.65),
            coordsA=ax.transData,
            xyB=(v, ccf_value),
            coordsB=ax_ccf.transData,
            arrowstyle="-|>",
            color="dimgray",
            linewidth=1,
            mutation_scale=12,
        )
        fig.add_artist(arrow)
    save_figure(fig, "stellar_rv_ccf_mask_shift")


def make_line_sampling_figure():
    """Makes the figure of how a delta line and a tophat line read the spectrum between pixels."""
    pix = np.arange(-6, 7).astype(float)
    flux_pix = make_gaussian_lines(pix, [0.3], [0.6], 1.3)
    x = np.linspace(-3.5, 3.5, 1000)
    flux_linear = np.interp(x, pix, flux_pix)
    flux_spline = CubicSpline(pix, flux_pix)(x)
    # Renormalized Lanczos-3, as in get_lanczos_weights
    kernel = np.sinc(x[:, None] - pix[None, :]) * np.sinc((x[:, None] - pix[None, :]) / 3.0)
    kernel[np.abs(x[:, None] - pix[None, :]) >= 3.0] = 0.0
    flux_lanczos = np.sum(kernel * flux_pix, axis=1) / np.sum(kernel, axis=1)

    fig, (ax_delta, ax_tophat) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax in (ax_delta, ax_tophat):
        ax.plot(pix, flux_pix, "s", color="black", markersize=5, label="Pixel values", zorder=5)
        ax.plot(x, flux_linear, color="tab:green", linestyle="--", linewidth=1.2, label="linear")
        ax.plot(
            x,
            flux_lanczos,
            color="tab:purple",
            linestyle=":",
            linewidth=1.6,
            label="lanczos (Lanczos-3)",
        )
        ax.plot(x, flux_spline, color=BLUE, linewidth=1.5, label="spline (cubic)")
        ax.set_xlim(-3.5, 3.5)
        ax.set_xlabel("Pixel")

    # A delta line reads each interpolant at its shifted center
    center = 0.55
    ax_delta.axvline(center, color=KEPT_COLOR, linewidth=2)
    for values, color in (
        (flux_linear, "tab:green"),
        (flux_lanczos, "tab:purple"),
        (flux_spline, BLUE),
    ):
        ax_delta.plot(
            center,
            np.interp(center, x, values),
            "o",
            color=color,
            markersize=6,
            zorder=6,
        )
    ax_delta.annotate(
        "delta line at its\nshifted center",
        xy=(center, 0.95),
        xytext=(1.3, 0.95),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "dimgray"},
    )
    ax_delta.set_ylabel("Flux")
    ax_delta.set_title("(a) Delta line: the interpolant at one point", fontsize=12)
    ax_delta.legend(loc="lower left", frameon=False, fontsize=8)

    # A tophat line takes the mean of the interpolant over its shifted edges
    left, right = -0.6, 1.6
    inside = (x >= left) & (x <= right)
    ax_tophat.axvspan(left, right, color=KEPT_COLOR, alpha=0.1)
    ax_tophat.axvline(left, color=KEPT_COLOR, linewidth=1.5)
    ax_tophat.axvline(right, color=KEPT_COLOR, linewidth=1.5)
    mean_spline = np.trapezoid(flux_spline[inside], x[inside]) / (right - left)
    ax_tophat.plot([left, right], [mean_spline, mean_spline], color=BLUE, linewidth=2.5)
    ax_tophat.annotate(
        "mean of the spline\nover the tophat",
        xy=(right, mean_spline),
        xytext=(2.0, 0.6),
        fontsize=8,
        arrowprops={"arrowstyle": "->", "color": "dimgray"},
    )
    ax_tophat.annotate(
        "",
        xy=(left, 1.08),
        xytext=(right, 1.08),
        arrowprops={"arrowstyle": "<->", "color": KEPT_COLOR},
    )
    ax_tophat.text(
        0.5 * (left + right),
        1.1,
        "mask_line_width",
        ha="center",
        va="bottom",
        fontsize=8,
        color=KEPT_COLOR,
    )
    ax_tophat.set_ylim(0.3, 1.18)
    ax_tophat.set_title("(b) Tophat line: the mean over its width", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "stellar_rv_line_sampling")


def make_chunking_figure():
    """Makes the figure of the two chunk modes, one chunk per order and one chunk per line."""
    pix = np.arange(0.0, 300.0, 0.25)
    line_pix = np.array([30.0, 62.0, 74.0, 128.0, 170.0, 205.0, 250.0, 275.0])
    line_depth = np.array([0.5, 0.35, 0.6, 0.45, 0.3, 0.55, 0.4, 0.5])
    flux = make_gaussian_lines(pix, line_pix, line_depth, 1.6)
    edge = 8
    band_half_width = 9.0

    fig, (ax_order, ax_lbl) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True)
    for ax in (ax_order, ax_lbl):
        ax.plot(pix, flux, color="black", linewidth=1)
        ax.axvspan(0, edge, color="gray", alpha=0.35, hatch="//", linewidth=0)
        ax.axvspan(300 - edge, 300, color="gray", alpha=0.35, hatch="//", linewidth=0)
        ax.set_ylim(0.3, 1.15)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax_order.axvspan(0, 300, color=BLUE, alpha=0.12)
    ax_order.text(
        150,
        1.05,
        'chunk_mode = "order": one chunk, every line of the order',
        ha="center",
        fontsize=9,
    )
    ax_order.text(edge + 2, 0.35, "ORDER_EDGE_PIXELS", fontsize=7, color="dimgray")

    # Each line's band over the velocity grid; the bands of close lines overlap
    for i, p in enumerate(line_pix):
        color = BLUE if i % 2 == 0 else "tab:orange"
        ax_lbl.axvspan(p - band_half_width, p + band_half_width, color=color, alpha=0.25)
    ax_lbl.annotate(
        "",
        xy=(line_pix[3] - band_half_width, 1.06),
        xytext=(line_pix[3] + band_half_width, 1.06),
        arrowprops={"arrowstyle": "<->", "color": "dimgray"},
    )
    ax_lbl.text(
        line_pix[3],
        1.08,
        "± half window",
        ha="center",
        va="bottom",
        fontsize=8,
        color="dimgray",
    )
    ax_lbl.text(
        0.5,
        1.15,
        'chunk_mode = "lbl": one chunk per line',
        transform=ax_lbl.transAxes,
        ha="center",
        fontsize=9,
    )
    ax_lbl.set_xlabel("Pixel")
    fig.tight_layout()
    save_figure(fig, "stellar_rv_chunk_modes")


def make_gaussian_fit_figure():
    """Makes the figure of the Gaussian fit to a CCF, with its RV, FWHM and offset."""
    # A made-up CCF: a Gaussian plus noise. The "fit" drawn is the Gaussian it was made from.
    rng = np.random.default_rng(3)
    vel = np.arange(-10000.0, 10000.0 + 20.0, 40.0)
    rv = 400.0
    sigma = 3000.0
    fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma
    contrast = 0.35
    offset = 0.95
    model = offset - contrast * np.exp(-0.5 * ((vel - rv) / sigma) ** 2)
    ccf = model + 0.004 * rng.standard_normal(len(vel))

    v = vel / 1e3
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(v[::5], ccf[::5], ".", color="gray", markersize=4, label="CCF (every 5th point)")
    ax.plot(v, model, color=KEPT_COLOR, linewidth=1.8, label="Gaussian fit")
    ax.axhline(offset, color="dimgray", linestyle="--", linewidth=1)
    ax.text(-9.8, offset + 0.01, "offset", fontsize=8, color="dimgray")
    ax.axvline(rv / 1e3, color="black", linewidth=1)
    ax.text(rv / 1e3 + 0.15, 0.53, f"RV = {rv:.0f} m/s", fontsize=9)
    half_level = offset - 0.5 * contrast
    ax.annotate(
        "",
        xy=(rv / 1e3 - 0.5 * fwhm / 1e3, half_level),
        xytext=(rv / 1e3 + 0.5 * fwhm / 1e3, half_level),
        arrowprops={"arrowstyle": "<->", "color": "black"},
    )
    ax.text(rv / 1e3 + 0.5 * fwhm / 1e3 + 0.2, half_level, "FWHM", va="center", fontsize=9)
    ax.set_xlabel("Trial velocity (km/s)")
    ax.set_ylabel("CCF")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    save_figure(fig, "stellar_rv_gaussian_fit")


def make_bisector_figure():
    """Makes the figure of the line bisector of an asymmetric CCF and its bisector inverse slope."""
    vel = np.arange(-10000.0, 10000.0 + 20.0, 40.0)
    ccf = (
        1.0
        - 0.36 * np.exp(-0.5 * (vel / 3000.0) ** 2)
        - 0.1 * np.exp(-0.5 * ((vel - 3500.0) / 2500.0) ** 2)
    )

    # The bisector as the CCF page describes it: the depth is measured from the mean of the CCF's two
    # ends toward its minimum, and at 99 levels from 1% to 99% of the depth the midpoint of the two
    # flanks, found by linear interpolation outward from the minimum, is the bisector.
    continuum = 0.5 * (ccf[0] + ccf[-1])
    full_depth = continuum - ccf.min()
    i_min = np.argmin(ccf)
    fractions = np.arange(1, 100) / 100
    levels = continuum - fractions * full_depth
    bisector = 0.5 * (
        np.interp(levels, ccf[: i_min + 1][::-1], vel[: i_min + 1][::-1])
        + np.interp(levels, ccf[i_min:], vel[i_min:])
    )
    bis_shallow = np.mean(bisector[(fractions >= 0.10) & (fractions <= 0.40)])
    bis_core = np.mean(bisector[(fractions >= 0.55) & (fractions <= 0.90)])
    bis = bis_shallow - bis_core

    fig, (ax_ccf, ax_bis) = plt.subplots(
        1,
        2,
        figsize=(10, 4.2),
        sharey=True,
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    ax_ccf.plot(vel / 1e3, ccf, color="black", linewidth=1.5, label="CCF")
    for fraction in (0.1, 0.25, 0.4, 0.55, 0.7, 0.9):
        level = continuum - fraction * full_depth
        v_blue = np.interp(level, ccf[: i_min + 1][::-1], vel[: i_min + 1][::-1])
        v_red = np.interp(level, ccf[i_min:], vel[i_min:])
        ax_ccf.plot([v_blue / 1e3, v_red / 1e3], [level, level], color="gray", linewidth=0.8)
        ax_ccf.plot([v_blue / 1e3, v_red / 1e3], [level, level], "o", color="gray", markersize=3)
        ax_ccf.plot(0.5 * (v_blue + v_red) / 1e3, level, "o", color=KEPT_COLOR, markersize=4)
    ax_ccf.plot(
        bisector / 1e3,
        levels,
        color=KEPT_COLOR,
        linewidth=1.5,
        label="bisector (midpoints)",
    )
    ax_ccf.set_xlabel("Trial velocity (km/s)")
    ax_ccf.set_ylabel("CCF")
    ax_ccf.legend(loc="lower left", frameon=False, fontsize=8)
    ax_ccf.set_title("(a) Midpoints of the CCF at each level", fontsize=12)

    # The bisector stretched in velocity, with the shallow and core regions
    for (lo, hi), name in (((0.10, 0.40), "shallow, 10–40%"), ((0.55, 0.90), "core, 55-90%")):
        ax_bis.axhspan(
            continuum - hi * full_depth,
            continuum - lo * full_depth,
            color=BLUE,
            alpha=0.1,
        )
        ax_bis.text(
            0.02,
            continuum - 0.5 * (lo + hi) * full_depth,
            name,
            transform=ax_bis.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=8,
        )
    ax_bis.plot(bisector, levels, color=KEPT_COLOR, linewidth=1.5)
    y_shallow = continuum - 0.25 * full_depth
    y_core = continuum - 0.725 * full_depth
    ax_bis.plot(
        [bis_shallow] * 2,
        [continuum - 0.4 * full_depth, continuum - 0.1 * full_depth],
        color="black",
        linewidth=1.5,
    )
    ax_bis.plot(
        [bis_core] * 2,
        [continuum - 0.9 * full_depth, continuum - 0.55 * full_depth],
        color="black",
        linewidth=1.5,
    )
    ax_bis.text(
        bis_shallow,
        continuum - 0.08 * full_depth,
        r"$v_\mathrm{shallow}$",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax_bis.text(
        bis_core,
        continuum - 0.92 * full_depth,
        r"$v_\mathrm{core}$",
        ha="center",
        va="top",
        fontsize=9,
    )
    y_arrow = 0.5 * (y_shallow + y_core)
    ax_bis.annotate(
        "",
        xy=(bis_shallow, y_arrow),
        xytext=(bis_core, y_arrow),
        arrowprops={"arrowstyle": "->", "color": "black"},
    )
    ax_bis.text(
        0.5 * (bis_shallow + bis_core),
        y_arrow + 0.005,
        f"BIS = {bis:.0f} m/s",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    ax_bis.set_xlabel("Bisector velocity (m/s)")
    ax_bis.set_title("(b) The bisector, stretched in velocity", fontsize=12)
    fig.tight_layout()
    save_figure(fig, "stellar_rv_bisector")


if __name__ == "__main__":
    make_line_mask_example()
    make_blended_minima_figure()
    make_local_continuum_figure()
    make_prominence_figure()
    make_small_ripple_figure()
    make_asymmetric_line_figure()
    make_tilted_line_figure()
    make_mask_ccf_figure()
    make_line_sampling_figure()
    make_chunking_figure()
    make_gaussian_fit_figure()
    make_bisector_figure()
