"""
Makes the schematic figures of the stellar line mask and stellar RV CCF pages of the documentation.

The figures show made-up lines, spectra and CCFs, not real data. The line masks are found with
:func:`~hispecdrp.primitives.utils.ccf.line_masks.find_stellar_lines` and filtered with
:func:`~hispecdrp.primitives.utils.ccf.line_masks.filter_blended_lines`, and the CCFs are fit with
:func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`, so the figures show what the
code does with these inputs. Run it from the repository root with::

    python docs/scripts/make_stellar_rv_figures.py

The SVG files are written to ``docs/source/_static/images/algorithms/``.
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch
from scipy.interpolate import CubicSpline

from hispecdrp.primitives.utils.ccf.ccf_fitting import calc_ccf_metrics
from hispecdrp.primitives.utils.ccf.line_masks import filter_blended_lines, find_stellar_lines, LineMask

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "source" / "_static" / "images" / "algorithms"

# The speed of light in km/s
C_KM_S = scipy.constants.c / 1e3

# The primitive's default line filters
BLEND_SEPARATION = 10.0e3
MAX_BLEND_RATIO = 0.1
MIN_DEPTH = 0.02
MAX_ASYMMETRY = 0.075

KEPT_COLOR = "crimson"
REJECTED_COLOR = "darkgray"
BLUE = "#1f77b4"
RED = "#d62728"

plt.rcParams.update({
    "svg.hashsalt": "hispecdrp",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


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


FLOW_COLOR = "#4a6fa5"
FLOW_BOX_WIDTH = 3.5
FLOW_BOX_HEIGHT = 2.25


def draw_flowchart_box(ax, x0, y0, title, function, text):
    """Draws one step of the flowchart as a box with a bold title, a function name and a description."""
    box = FancyBboxPatch(
        (x0, y0), FLOW_BOX_WIDTH, FLOW_BOX_HEIGHT, boxstyle="round,pad=0.02,rounding_size=0.1",
        facecolor="#eef3fa", edgecolor=FLOW_COLOR, linewidth=1.2,
    )
    ax.add_patch(box)
    top = y0 + FLOW_BOX_HEIGHT
    ax.text(x0 + 0.12, top - 0.12, title, ha="left", va="top", fontsize=11, fontweight="bold")
    ax.text(x0 + 0.12, top - 0.42, function, ha="left", va="top", fontsize=9, family="monospace", color=FLOW_COLOR)
    ax.text(x0 + 0.12, top - 0.72, textwrap.fill(text, 36), ha="left", va="top", fontsize=9.5, linespacing=1.35)


def draw_flowchart_arrow(ax, points):
    """Draws an arrow along the straight segments joining the points, with its head at the last point."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.plot(xs[:-1], ys[:-1], color=FLOW_COLOR, linewidth=1.2, solid_joinstyle="miter")
    arrow = FancyArrowPatch(
        points[-2], points[-1], arrowstyle="-|>", mutation_scale=14, color=FLOW_COLOR, linewidth=1.2,
        shrinkA=0, shrinkB=0, zorder=3,
    )
    ax.add_patch(arrow)


def make_mask_flowchart():
    """Makes the flowchart of how a line mask is made and how the CCF picks the lines it uses."""
    fig, ax = plt.subplots(figsize=(12.6, 6.1))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0, 6.1)
    ax.set_aspect("equal")
    ax.axis("off")

    x = [0.6, 4.65, 8.7]
    y_top_row = 3.35
    y_bottom_row = 0.1

    ax.text(
        x[0], y_top_row + FLOW_BOX_HEIGHT + 0.3,
        "Making the mask: done once for each PHOENIX model, by make_line_mask_from_template",
        ha="left", va="center", fontsize=11.5, fontweight="bold", color="#333333",
    )
    draw_flowchart_box(
        ax, x[0], y_top_row, "1. Pick a model spectrum", "get_phoenix_spectrum",
        "The PHOENIX model nearest to the star's effective temperature (Teff) and surface gravity "
        "(logg) from Gaia DR3, with solar metallicity. Without a Gaia logg, logg 4.5 is used.",
    )
    draw_flowchart_box(
        ax, x[1], y_top_row, "2. Find the absorption lines", "find_stellar_lines",
        "Finds every absorption line from 0.95 to 2.5 µm in the model at its full resolution: each "
        "minimum of the spectrum, and each line that sits on another line's wing.",
    )
    draw_flowchart_box(
        ax, x[2], y_top_row, "3. Save the line mask", "LineMask.save",
        "Saves the center, weight (depth), prominence and asymmetry of each line in a .mask.fits "
        "file next to the PHOENIX file. Later runs load this file.",
    )

    ax.text(
        x[0], y_bottom_row + FLOW_BOX_HEIGHT + 0.3,
        "Choosing the lines: done each time StellarRVCCFPrimitive runs, by filter_lines",
        ha="left", va="center", fontsize=11.5, fontweight="bold", color="#333333",
    )
    draw_flowchart_box(
        ax, x[0], y_bottom_row, "4. Reject unsuitable lines", "filter_blended_lines",
        "With the default settings, rejects lines blended with a neighbor within 10 km/s + 2 vsini, "
        "lines shallower than 0.02, and hidden blends and lines on wings (asymmetry above 0.075).",
    )
    draw_flowchart_box(
        ax, x[1], y_bottom_row, "5. Keep lines on good pixels", "drop_lines_off_usable_pixels",
        "In each order, keeps a line only if it stays on good pixels, away from the order's ends, "
        "at every velocity it can be seen at: the star's RV ± 31 km/s (barycentric) ± the CCF window.",
    )
    draw_flowchart_box(
        ax, x[2], y_bottom_row, "6. Lines used by the CCF", "StellarRVCCFPrimitive",
        "The CCF of each order uses the lines left in it. Every exposure of a star uses the same "
        "lines, as long as its wavelength solution and bad pixels don't change.",
    )

    for y0 in [y_top_row, y_bottom_row]:
        y_mid = y0 + 0.5 * FLOW_BOX_HEIGHT
        draw_flowchart_arrow(ax, [(x[0] + FLOW_BOX_WIDTH + 0.04, y_mid), (x[1] - 0.04, y_mid)])
        draw_flowchart_arrow(ax, [(x[1] + FLOW_BOX_WIDTH + 0.04, y_mid), (x[2] - 0.04, y_mid)])
    # From the saved mask down to the first step of choosing the lines
    y_turn = y_top_row - 0.32
    draw_flowchart_arrow(ax, [
        (x[2] + 0.5 * FLOW_BOX_WIDTH, y_top_row - 0.04),
        (x[2] + 0.5 * FLOW_BOX_WIDTH, y_turn),
        (0.25, y_turn),
        (0.25, y_bottom_row + 0.5 * FLOW_BOX_HEIGHT),
        (x[0] - 0.04, y_bottom_row + 0.5 * FLOW_BOX_HEIGHT),
    ])
    save_figure(fig, "line_mask_flowchart")


def make_line_mask_example():
    """Makes the figure of the lines a mask holds over its spectrum, and which ones the CCF keeps."""
    # Lines 1 km/s wide (sigma), like PHOENIX lines at their native resolution, on a velocity axis
    vel = np.arange(-90.0, 110.0, 0.1)
    wave = 1.0 * (1 + vel / C_KM_S)
    centers = [-65.0, -40.0, -8.0, -3.0, 30.0, 31.8, 55.0, 85.0]
    depths = [0.55, 0.30, 0.50, 0.35, 0.60, 0.40, 0.015, 0.45]
    flux = make_gaussian_lines(vel, centers, depths, 1.0)

    line_centers, line_depths, asymmetry, prominence = find_stellar_lines(wave, flux)
    line_mask = LineMask(line_centers, line_depths, asymmetry=asymmetry, prominence=prominence)
    kept = filter_blended_lines(line_mask, BLEND_SEPARATION, MAX_BLEND_RATIO, MIN_DEPTH, MAX_ASYMMETRY)
    blend_only = filter_blended_lines(line_mask, BLEND_SEPARATION, MAX_BLEND_RATIO, 0.0, np.inf)
    line_vel = (line_centers / 1.0 - 1) * C_KM_S

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(vel, flux, color="black", linewidth=1)
    n_blended = 0
    for i in range(len(line_mask)):
        is_kept = np.isin(line_centers[i], kept.centers)
        color = KEPT_COLOR if is_kept else REJECTED_COLOR
        ax.plot([line_vel[i], line_vel[i]], [1.0, 1.0 - line_depths[i]], color=color, linewidth=2.5)
        xytext = (0, -14)
        ha = "center"
        if is_kept:
            reason = "kept"
        elif not np.isin(line_centers[i], blend_only.centers):
            reason = "blended"
            # The two lines of the blended pair are labeled on their outer sides
            xytext = (-6, -14) if n_blended == 0 else (6, -14)
            ha = "right" if n_blended == 0 else "left"
            n_blended += 1
        elif line_depths[i] < MIN_DEPTH:
            reason = "shallow"
        else:
            reason = f"asymmetric\n({asymmetry[i]:.3f})"
        ax.annotate(
            reason, (line_vel[i], 1.0 - line_depths[i]), xytext=xytext, textcoords="offset points",
            ha=ha, va="top", fontsize=8, color=color if is_kept else "dimgray",
        )
    ax.annotate(
        "", xy=(-8.0 - 10.0, 1.08), xytext=(-8.0 + 10.0, 1.08),
        arrowprops={"arrowstyle": "<->", "color": "dimgray"},
    )
    ax.text(-8.0, 1.10, "blend separation, ±10 km/s", ha="center", va="bottom", fontsize=8, color="dimgray")
    ax.set_ylim(0.1, 1.2)
    ax.set_xlabel("Velocity (km/s)")
    ax.set_ylabel("Flux / continuum")
    ax.plot([], [], color=KEPT_COLOR, linewidth=2.5, label="Line used by the CCF")
    ax.plot([], [], color=REJECTED_COLOR, linewidth=2.5, label="Line rejected by the CCF")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save_figure(fig, "line_mask_example")


def make_asymmetric_line_figure():
    """Makes the figure of two nearly blended lines with a single minimum, which the asymmetry cut rejects."""
    vel = np.arange(-40.0, 40.0, 0.02)
    wave = 1.0 * (1 + vel / C_KM_S)
    flux = make_gaussian_lines(vel, [0.0, 1.8], [0.6, 0.4], 1.0)
    line_centers, line_depths, asymmetry, prominence = find_stellar_lines(wave, flux)
    bottom = (line_centers[0] - 1.0) * C_KM_S

    fig, (ax_line, ax_fold) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})

    # The blend and its two lines
    ax_line.plot(vel, make_gaussian_lines(vel, [0.0], [0.6], 1.0), color="gray", linestyle=":", linewidth=1, label="Line 1")
    ax_line.plot(vel, make_gaussian_lines(vel, [1.8], [0.4], 1.0), color="gray", linestyle="--", linewidth=1, label="Line 2")
    ax_line.plot(vel, flux, color="black", linewidth=1.5, label="Spectrum")
    ax_line.plot(bottom, 1.0 - line_depths[0], "o", color=KEPT_COLOR, label="The only minimum found")
    ax_line.annotate(
        "the red side almost\nlevels off, but has\nno minimum of its own", xy=(2.3, 0.55), xytext=(3.4, 0.38),
        fontsize=8, arrowprops={"arrowstyle": "->", "color": "dimgray"},
    )
    ax_line.set_xlim(-5, 7)
    ax_line.set_xlabel("Velocity (km/s)")
    ax_line.set_ylabel("Flux / continuum")
    ax_line.legend(loc="lower left", frameon=False, fontsize=8)
    ax_line.set_title("(a) Two lines blended into one minimum", fontsize=10)

    # The two sides of the minimum folded onto each other
    shift = np.linspace(0.0, 4.0, 400)
    spline = CubicSpline(vel, flux)
    f_red = spline(bottom + shift)
    f_blue = spline(bottom - shift)
    ax_fold.plot(shift, f_blue, color=BLUE, label=r"blue side, $f(\lambda_0 - x)$")
    ax_fold.plot(shift, f_red, color=RED, label=r"red side, $f(\lambda_0 + x)$")
    inside = shift <= 2.0
    ax_fold.fill_between(shift[inside], f_blue[inside], f_red[inside], color="orange", alpha=0.4, label="antisymmetric part")
    ax_fold.axvline(2.0, color="dimgray", linestyle="--", linewidth=1)
    ax_fold.text(2.05, 0.5, "2 km/s", fontsize=8, color="dimgray")
    ax_fold.text(
        0.97, 0.05, f"asymmetry = {asymmetry[0]:.3f} > {MAX_ASYMMETRY}\nso the line is rejected",
        transform=ax_fold.transAxes, ha="right", va="bottom", fontsize=8.5,
    )
    ax_fold.set_xlabel("Distance from the minimum, x (km/s)")
    ax_fold.set_ylabel("Flux / continuum")
    ax_fold.legend(loc="upper left", frameon=False, fontsize=8)
    ax_fold.set_title("(b) The two sides of the minimum", fontsize=10)
    fig.tight_layout()
    save_figure(fig, "line_mask_asymmetric_blend")


def make_mask_ccf_figure():
    """Makes the figure of a line mask shifted across a spectrum and the CCF it traces out."""
    x = np.linspace(-45.0, 45.0, 3000)
    line_x = np.array([-30.0, -12.0, 4.0, 22.0, 35.0])
    line_depth = np.array([0.45, 0.7, 0.3, 0.6, 0.4])
    flux = make_gaussian_lines(x, line_x, line_depth, 2.0)
    vel_grid = np.linspace(-8.0, 8.0, 161)
    ccf = np.array([np.sum(line_depth * np.interp(line_x + v, x, flux)) / np.sum(line_depth) for v in vel_grid])

    trial_vels = [-2.5, 0.0, 4.0]
    labels = [r"$v_1 < v_\star$", r"$v_2 = v_\star$", r"$v_3 > v_\star$"]
    fig = plt.figure(figsize=(11, 5.2))
    grid = fig.add_gridspec(3, 2, width_ratios=[1.6, 1], wspace=0.35, hspace=0.45)
    ax_ccf = fig.add_subplot(grid[:, 1])
    ax_ccf.plot(vel_grid, ccf, color="black", linewidth=1.5)
    ax_ccf.set_xlabel("Trial velocity v (km/s)")
    ax_ccf.set_ylabel("CCF: weighted mean flux of the lines")
    ax_ccf.set_title("The CCF", fontsize=10)

    for row, (v, label) in enumerate(zip(trial_vels, labels)):
        ax = fig.add_subplot(grid[row, 0])
        ax.plot(x, flux, color="black", linewidth=1)
        # Each mask line is a delta function from the bottom of the axes, rising past the
        # continuum by an amount that grows with its weight
        for center, depth in zip(line_x + v, line_depth):
            ax.plot([center, center], [0.2, 1.0 + 0.2 * depth], color=KEPT_COLOR, linewidth=2, zorder=1)
            ax.plot(center, np.interp(center, x, flux), "o", color=KEPT_COLOR, markersize=4, zorder=3)
        ax.set_ylim(0.2, 1.18)
        ax.set_xlim(-45, 45)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(0.01, 0.06, f"mask at {label}", transform=ax.transAxes, fontsize=9)
        if row == 0:
            ax.set_title("Mask lines (weight = stick length) shifted to a trial velocity", fontsize=10)
        if row == 2:
            ax.set_xlabel("Velocity along the spectrum (km/s)")
        ccf_value = np.interp(v, vel_grid, ccf)
        ax_ccf.plot(v, ccf_value, "o", color=KEPT_COLOR, markersize=7)
        ax_ccf.annotate(label, (v, ccf_value), xytext=(8, -4), textcoords="offset points", fontsize=9)
        arrow = ConnectionPatch(
            xyA=(45, 0.65), coordsA=ax.transData, xyB=(v, ccf_value), coordsB=ax_ccf.transData,
            arrowstyle="-|>", color="dimgray", linewidth=1, mutation_scale=12,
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
        ax.plot(x, flux_lanczos, color="tab:purple", linestyle=":", linewidth=1.6, label="lanczos (Lanczos-3)")
        ax.plot(x, flux_spline, color=BLUE, linewidth=1.5, label="spline (cubic)")
        ax.set_xlim(-3.5, 3.5)
        ax.set_xlabel("Pixel")

    # A delta line reads each interpolant at its shifted center
    center = 0.55
    ax_delta.axvline(center, color=KEPT_COLOR, linewidth=2)
    for values, color in ((flux_linear, "tab:green"), (flux_lanczos, "tab:purple"), (flux_spline, BLUE)):
        ax_delta.plot(center, np.interp(center, x, values), "o", color=color, markersize=6, zorder=6)
    ax_delta.annotate("delta line at its\nshifted center", xy=(center, 0.95), xytext=(1.3, 0.95), fontsize=8,
                      arrowprops={"arrowstyle": "->", "color": "dimgray"})
    ax_delta.set_ylabel("Flux")
    ax_delta.set_title("(a) Delta line: the interpolant at one point", fontsize=10)
    ax_delta.legend(loc="lower left", frameon=False, fontsize=8)

    # A tophat line takes the mean of the interpolant over its shifted edges
    left, right = -0.6, 1.6
    inside = (x >= left) & (x <= right)
    ax_tophat.axvspan(left, right, color=KEPT_COLOR, alpha=0.1)
    ax_tophat.axvline(left, color=KEPT_COLOR, linewidth=1.5)
    ax_tophat.axvline(right, color=KEPT_COLOR, linewidth=1.5)
    mean_spline = np.trapezoid(flux_spline[inside], x[inside]) / (right - left)
    ax_tophat.plot([left, right], [mean_spline, mean_spline], color=BLUE, linewidth=2.5)
    ax_tophat.annotate("mean of the spline\nover the tophat", xy=(right, mean_spline), xytext=(2.0, 0.6), fontsize=8,
                       arrowprops={"arrowstyle": "->", "color": "dimgray"})
    ax_tophat.annotate("", xy=(left, 1.08), xytext=(right, 1.08), arrowprops={"arrowstyle": "<->", "color": KEPT_COLOR})
    ax_tophat.text(0.5 * (left + right), 1.1, "mask_line_width", ha="center", va="bottom", fontsize=8, color=KEPT_COLOR)
    ax_tophat.set_ylim(0.3, 1.18)
    ax_tophat.set_title("(b) Tophat line: the mean over its width", fontsize=10)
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
    ax_order.text(150, 1.05, "chunk_mode = \"order\": one chunk, every line of the order", ha="center", fontsize=9)
    ax_order.text(edge + 2, 0.35, "ORDER_EDGE_PIXELS", fontsize=7, color="dimgray")

    # Each line's band over the velocity grid; the bands of close lines overlap
    for i, p in enumerate(line_pix):
        color = BLUE if i % 2 == 0 else "tab:orange"
        ax_lbl.axvspan(p - band_half_width, p + band_half_width, color=color, alpha=0.25)
    ax_lbl.annotate("", xy=(line_pix[3] - band_half_width, 1.06), xytext=(line_pix[3] + band_half_width, 1.06),
                    arrowprops={"arrowstyle": "<->", "color": "dimgray"})
    ax_lbl.text(line_pix[3], 1.08, "± half window", ha="center", va="bottom", fontsize=8, color="dimgray")
    ax_lbl.text(0.5, 1.15, "chunk_mode = \"lbl\": one chunk per line", transform=ax_lbl.transAxes, ha="center", fontsize=9)
    ax_lbl.set_xlabel("Pixel")
    fig.tight_layout()
    save_figure(fig, "stellar_rv_chunk_modes")


def make_gaussian_fit_figure():
    """Makes the figure of the Gaussian fit to a CCF and the window of its RV error."""
    rng = np.random.default_rng(3)
    vel = np.arange(-10000.0, 10000.0 + 20.0, 40.0)
    ccf_true = 0.95 - 0.35 * np.exp(-0.5 * ((vel - 400.0) / 3000.0) ** 2)
    ccf_err = np.full(len(vel), 0.004)
    ccf = ccf_true + ccf_err * rng.standard_normal(len(vel))
    metrics = calc_ccf_metrics(vel, -ccf, 0.0, ccf_err, absorption=False, calc_bis=False)
    sigma = metrics.fwhm / (2 * np.sqrt(2 * np.log(2)))
    model = -(metrics.contrast * np.exp(-0.5 * ((vel - metrics.rv) / sigma) ** 2) + metrics.offset)
    offset = -metrics.offset

    v = vel / 1e3
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(v[::5], ccf[::5], ".", color="gray", markersize=4, label="CCF (every 5th point)")
    ax.plot(v, model, color=KEPT_COLOR, linewidth=1.8, label="Gaussian fit")
    half = 0.425 * metrics.fwhm / 1e3
    ax.axvspan(metrics.rv / 1e3 - half, metrics.rv / 1e3 + half, color=BLUE, alpha=0.12, label="RV_ERR window, ±0.425 FWHM")
    ax.axhline(offset, color="dimgray", linestyle="--", linewidth=1)
    ax.text(-9.8, offset + 0.01, "offset", fontsize=8, color="dimgray")
    ax.axvline(metrics.rv / 1e3, color="black", linewidth=1)
    ax.text(metrics.rv / 1e3 + 0.15, 0.53, f"RV = {metrics.rv:.0f} m/s", fontsize=9)
    half_level = offset - 0.5 * metrics.contrast
    ax.annotate("", xy=(metrics.rv / 1e3 - 0.5 * metrics.fwhm / 1e3, half_level), xytext=(metrics.rv / 1e3 + 0.5 * metrics.fwhm / 1e3, half_level),
                arrowprops={"arrowstyle": "<->", "color": "black"})
    ax.text(metrics.rv / 1e3 + 0.5 * metrics.fwhm / 1e3 + 0.2, half_level, "FWHM", va="center", fontsize=9)
    ax.annotate("", xy=(6.5, offset - metrics.contrast), xytext=(6.5, offset), arrowprops={"arrowstyle": "<->", "color": "black"})
    ax.text(6.7, offset - 0.5 * metrics.contrast, "contrast", va="center", fontsize=9)
    ax.axhline(offset - metrics.contrast, xmin=0.7, xmax=0.85, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Trial velocity (km/s)")
    ax.set_ylabel("CCF")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    save_figure(fig, "stellar_rv_gaussian_fit")


def make_bisector_figure():
    """Makes the figure of the line bisector of an asymmetric CCF and its bisector inverse slope."""
    vel = np.arange(-10000.0, 10000.0 + 20.0, 40.0)
    ccf = 1.0 - 0.36 * np.exp(-0.5 * (vel / 3000.0) ** 2) - 0.1 * np.exp(-0.5 * ((vel - 3500.0) / 2500.0) ** 2)
    metrics = calc_ccf_metrics(vel, -ccf, 0.0, np.zeros(len(vel)), absorption=False, calc_bis=True)

    # The bisector code measures depth from the mean of the CCF's two ends toward its minimum
    continuum = 0.5 * (ccf[0] + ccf[-1])
    full_depth = continuum - ccf.min()
    levels = continuum - metrics.bis_levels * full_depth
    i_min = np.argmin(ccf)

    fig, (ax_ccf, ax_bis) = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
    ax_ccf.plot(vel / 1e3, ccf, color="black", linewidth=1.5, label="CCF")
    for fraction in (0.1, 0.25, 0.4, 0.55, 0.7, 0.9):
        level = continuum - fraction * full_depth
        v_blue = np.interp(level, ccf[:i_min + 1][::-1], vel[:i_min + 1][::-1])
        v_red = np.interp(level, ccf[i_min:], vel[i_min:])
        ax_ccf.plot([v_blue / 1e3, v_red / 1e3], [level, level], color="gray", linewidth=0.8)
        ax_ccf.plot([v_blue / 1e3, v_red / 1e3], [level, level], "o", color="gray", markersize=3)
        ax_ccf.plot(0.5 * (v_blue + v_red) / 1e3, level, "o", color=KEPT_COLOR, markersize=4)
    ax_ccf.plot(metrics.bisector / 1e3, levels, color=KEPT_COLOR, linewidth=1.5, label="bisector (midpoints)")
    ax_ccf.set_xlabel("Trial velocity (km/s)")
    ax_ccf.set_ylabel("CCF")
    ax_ccf.legend(loc="lower left", frameon=False, fontsize=8)
    ax_ccf.set_title("(a) Midpoints of the CCF at each level", fontsize=10)

    # The bisector stretched in velocity, with the shallow and core regions
    for (lo, hi), name in (((0.10, 0.40), "shallow, 10–40%"), ((0.55, 0.90), "core, 55–90%")):
        ax_bis.axhspan(continuum - hi * full_depth, continuum - lo * full_depth, color=BLUE, alpha=0.1)
        ax_bis.text(0.02, continuum - 0.5 * (lo + hi) * full_depth, name, transform=ax_bis.get_yaxis_transform(), ha="left", va="center", fontsize=8)
    ax_bis.plot(metrics.bisector, levels, color=KEPT_COLOR, linewidth=1.5)
    y_shallow = continuum - 0.25 * full_depth
    y_core = continuum - 0.725 * full_depth
    ax_bis.plot([metrics.bis_shallow] * 2, [continuum - 0.4 * full_depth, continuum - 0.1 * full_depth], color="black", linewidth=1.5)
    ax_bis.plot([metrics.bis_core] * 2, [continuum - 0.9 * full_depth, continuum - 0.55 * full_depth], color="black", linewidth=1.5)
    ax_bis.text(metrics.bis_shallow, continuum - 0.08 * full_depth, r"$v_\mathrm{shallow}$", ha="center", va="bottom", fontsize=9)
    ax_bis.text(metrics.bis_core, continuum - 0.92 * full_depth, r"$v_\mathrm{core}$", ha="center", va="top", fontsize=9)
    y_arrow = 0.5 * (y_shallow + y_core)
    ax_bis.annotate("", xy=(metrics.bis_shallow, y_arrow), xytext=(metrics.bis_core, y_arrow), arrowprops={"arrowstyle": "->", "color": "black"})
    ax_bis.text(0.5 * (metrics.bis_shallow + metrics.bis_core), y_arrow + 0.005, f"BIS = {metrics.bis:.0f} m/s", ha="center", va="bottom", fontsize=9)
    ax_bis.set_xlabel("Bisector velocity (m/s)")
    ax_bis.set_title("(b) The bisector, stretched in velocity", fontsize=10)
    fig.tight_layout()
    save_figure(fig, "stellar_rv_bisector")


make_mask_flowchart()
make_line_mask_example()
make_asymmetric_line_figure()
make_mask_ccf_figure()
make_line_sampling_figure()
make_chunking_figure()
make_gaussian_fit_figure()
make_bisector_figure()
