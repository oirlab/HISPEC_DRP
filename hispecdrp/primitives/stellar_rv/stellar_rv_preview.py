"""
Preview of the stellar RV primitive (:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`).

:func:`create_stellar_rv_preview` makes one HTML page from the fiber's ``RVCCF_FIB*`` table. The
top panel shows the RV of every chunk against its wavelength. A slider picks one chunk, whose
spectrum (with the mask lines at the chunk's RV), CCF and CCF bisector are shown below.
"""

import logging

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...utils.plotly_utils import show_figure
from ..line_fitting.fit_lines import _gauss_emission_model, fit_line_gauss
from ..utils.ccf.ccf_bisector import calc_bisector_inverse_slope
from ..utils.spectral_utils import doppler_shift_wave, get_fiber_spectrum


logger = logging.getLogger(__name__)

__all__ = ["create_stellar_rv_preview"]

# Plotly can't angle slider labels, so this script adds a style that rotates the tick labels by
# 45 degrees about their tick. The current-value text has the same class but is not in a label group.
_ANGLE_SLIDER_LABELS_JS = """
var style = document.createElement("style");
style.textContent = "g.slider-label-group text.slider-label { text-anchor: end; transform-box: fill-box; transform-origin: right center; transform: rotate(-45deg); }";
document.head.appendChild(style);
"""


def create_stellar_rv_preview(primitive) -> None:
    """
    Makes the preview page of the fiber with the starlight: the RV of every chunk, and the CCF, spectrum and bisector of the active chunk, which a slider picks.

    The page is built from the fiber's ``rvccf_fib{fiber}`` and ``rvccfavg_fib{fiber}`` tables on
    the output model. With ``primitive.save_preview`` it is written next to the output file as
    ``*_preview.html``. With ``primitive.show_preview`` it is opened in the browser. The path and
    the figure are stored in ``primitive._output['preview']``.

    The top left panel shows the RV of every chunk against its wavelength, relative to the fiber's
    RV. The chunks used in the fiber's RV (INLIER 1) are filled blue circles and the others are open
    grey circles; the dashed line is the fiber's RV and the shaded band is its error. The active
    chunk is always drawn on top as a red diamond.

    The other panels show the active chunk. To the right of the RV panel, the CCF panel shows the
    chunk's CCF from the table, the Gaussian fit that gave its RV, and a vertical line at that RV,
    and the small panel below it shows the CCF minus the fit. The fit is redone here as the pipeline
    does it (:func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`): one Gaussian on a
    constant, fit unweighted to the CCF of the table, which the pipeline negated so that it peaks at
    the RV, and started at the center of the velocity grid.
    Below the RV panel, the spectrum panel shows the chunk's good pixels (data-quality flag 0)
    between WAVEMIN and WAVEMAX in the star's rest frame, with a vertical line at the center of each mask
    line. The rest frame removes the systemic RV (the primitive's ``rvsys``, else the target's Gaia
    RV, else 0) and the barycentric velocity, so the lines are off their features only by the star's
    RV relative to its systemic RV. The mask lines are those of
    :meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_line_mask`.
    To its right, the bisector panel shows the bisector of the CCF, from
    :func:`~hispecdrp.primitives.utils.ccf.ccf_bisector.calc_bisector_inverse_slope`, which is
    the function that computed the BIS in the table.

    Each slider position is labeled with the chunk's order (``m=``) and wavelength in microns.
    The labels are angled by a script that the page is written and shown with.

    Parameters
    ----------
    primitive : StellarRVCCFPrimitive
        The primitive that made the tables, whose output model holds the tables and the spectrum.
    """
    model = primitive._output["output"]
    do_fibers, _ = primitive.get_do_traces(
        model,
        do_fibers=primitive.do_fibers,
        do_orders=primitive.do_orders,
    )
    fiber = do_fibers[0]
    table = getattr(model, f"rvccf_fib{fiber}")
    avg_table = getattr(model, f"rvccfavg_fib{fiber}")

    title = f"Stellar RV (fiber {fiber}, {primitive.method})"
    if model.meta.filename is not None:
        title += f" — {model.meta.filename}"

    rv_fiber = avg_table["RV"][0]
    rv_fiber_err = avg_table["RV_ERR"][0]

    # The spectrum and mask lines of each order in the table
    orders = list(np.unique(table["ORDER"]))
    spectrum = get_fiber_spectrum(model, fiber, orders)
    lines_by_order = primitive.get_line_mask(model, fiber, orders)

    # The CCF velocity grid of the table, which is the same for every chunk
    vel_grid = table["VEL_MIN"][0] + table["VEL_STEP"][0] * np.arange(len(table["CCF"][0]))
    vel_center = 0.5 * (vel_grid[0] + vel_grid[-1])
    vel_bc = primitive.get_barycentric_velocity(model)

    # The spectrum panel is in the star's rest frame: the observed wavelengths are divided by the
    # Doppler factor of the systemic RV and the barycentric velocity. The systemic RV in m/s is the
    # one filter_lines uses.
    rvsys = primitive.get_rvsys(model)
    rest_factor = doppler_shift_wave(1.0, rvsys, vel_bc)

    # Left: the RV panel over two rows, then the spectrum. Right: the CCF, its residuals, then the bisector.
    fig = make_subplots(
        rows=3,
        cols=2,
        specs=[[{"rowspan": 2}, {}], [None, {}], [{}, {}]],
        subplot_titles=(
            "RV of each chunk",
            "CCF of the chunk",
            "",
            "Spectrum of the chunk in the star's rest frame, with the mask lines",
            "Bisector of the CCF",
        ),
        column_widths=[0.62, 0.38],
        row_heights=[0.33, 0.12, 0.55],
        horizontal_spacing=0.08,
        vertical_spacing=0.09,
    )

    # The RV of each chunk against wavelength (traces 0 and 1). Arrays read from a FITS file are
    # big-endian, which plotly can't write, so every plotted array is converted to native float64.
    wave_chunks = table["WAVECENTER"].astype(np.float64)
    rv = table["RV"].astype(np.float64)
    rv_err = table["RV_ERR"].astype(np.float64)
    inlier = np.asarray(table["INLIER"]) == 1
    customdata = np.column_stack(
        [
            table["ORDER"],
            table["CHUNK_ID"],
            rv,
            rv_err,
            table["WEIGHT"],
            table["N_GOOD"],
        ],
    )
    hovertemplate = (
        "Order %{customdata[0]:d}, chunk %{customdata[1]:d}<br>"
        "λ = %{x:.5f} µm<br>"
        "RV = %{customdata[2]:.2f} ± %{customdata[3]:.2f} m/s<br>"
        "RV − ⟨RV⟩ = %{y:.2f} m/s<br>"
        "Weight = %{customdata[4]:.3g}, good pixels = %{customdata[5]:d}<extra></extra>"
    )
    fig.add_trace(
        go.Scatter(
            x=wave_chunks[inlier],
            y=rv[inlier] - rv_fiber,
            error_y=dict(type="data", array=rv_err[inlier], width=0),
            mode="markers",
            name=f"Used ({np.sum(inlier)})",
            marker=dict(size=6, color="royalblue"),
            customdata=customdata[inlier],
            hovertemplate=hovertemplate,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=wave_chunks[~inlier],
            y=rv[~inlier] - rv_fiber,
            error_y=dict(type="data", array=rv_err[~inlier], width=0),
            mode="markers",
            name=f"Not used ({np.sum(~inlier)})",
            marker=dict(size=6, color="grey", symbol="circle-open"),
            customdata=customdata[~inlier],
            hovertemplate=hovertemplate,
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=0.0, line=dict(color="crimson", dash="dash", width=2), row=1, col=1)
    if np.isfinite(rv_fiber_err):
        fig.add_hrect(
            y0=-rv_fiber_err,
            y1=rv_fiber_err,
            fillcolor="crimson",
            opacity=0.15,
            line_width=0,
            row=1,
            col=1,
        )

    # The data of each chunk, which the slider puts into traces 2 to 9
    chunks = []
    for row in table:
        order = row["ORDER"]
        s = spectrum[order]

        # The good pixels in the chunk, in increasing wavelength, at their rest wavelengths
        in_chunk = (s["wave"] >= row["WAVEMIN"]) & (s["wave"] <= row["WAVEMAX"]) & (s["dq"] == 0)
        ii = np.argsort(s["wave"][in_chunk])
        wave = s["wave"][in_chunk][ii].astype(np.float64) / rest_factor
        spec = s["spec"][in_chunk][ii].astype(np.float64)

        # The mask lines in the chunk at their rest centers, drawn as vertical lines over the spectrum's range
        centers = lines_by_order[order].centers
        centers = centers[
            (centers >= row["WAVEMIN"] / rest_factor) & (centers <= row["WAVEMAX"] / rest_factor)
        ]
        spec_lo = np.nanmin(spec)
        spec_hi = np.nanmax(spec)
        line_x = np.repeat(centers, 3)
        line_x[2::3] = np.nan
        line_y = np.tile([spec_lo, spec_hi, np.nan], len(centers))

        # The CCF, its Gaussian fit and its bisector. The table holds the CCF the pipeline fit,
        # which it negated so that it peaks at the star's RV.
        ccf = row["CCF"].astype(np.float64)
        fit = fit_line_gauss(
            vel_grid,
            ccf,
            None,
            mu_guess=vel_center,
            background_poly_deg=0,
            absorption=False,
        )
        ccf_fit = _gauss_emission_model(fit.popt, vel_grid)
        _, _, _, _, _, _, levels, bisector = calc_bisector_inverse_slope(vel_grid, ccf)

        chunks.append(
            {
                "x": [
                    [row["WAVECENTER"]],
                    wave,
                    line_x,
                    vel_grid,
                    [row["RV"], row["RV"]],
                    vel_grid,
                    vel_grid,
                    bisector,
                ],
                "y": [
                    [row["RV"] - rv_fiber],
                    spec,
                    line_y,
                    ccf,
                    [np.nanmin(ccf), np.nanmax(ccf)],
                    ccf_fit,
                    ccf - ccf_fit,
                    levels,
                ],
                "title": (
                    f"Order {order}, chunk {row['CHUNK_ID']}: RV = {row['RV']:.2f} ± {row['RV_ERR']:.2f} m/s, "
                    f"BIS = {row['BIS']:.2f} ± {row['BIS_ERR']:.2f} m/s"
                ),
                "label": f"m={order} | {row['WAVECENTER']:.4f}",
            },
        )

    # The active chunk (traces 2 to 9), starting with the first
    first = chunks[0]
    fig.add_trace(
        go.Scatter(
            x=first["x"][0],
            y=first["y"][0],
            mode="markers",
            name="Active chunk",
            marker=dict(
                size=14,
                color="crimson",
                symbol="diamond",
                line=dict(color="black", width=1),
            ),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][1],
            y=first["y"][1],
            mode="lines",
            name="Spectrum",
            line=dict(color="black", width=1),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][2],
            y=first["y"][2],
            mode="lines",
            name="Mask lines",
            line=dict(color="darkorange", width=1),
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][3],
            y=first["y"][3],
            mode="markers",
            name="CCF",
            marker=dict(size=3, color="#2c3e50"),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][4],
            y=first["y"][4],
            mode="lines",
            name="Chunk RV",
            line=dict(color="crimson", dash="dash", width=1.5),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][5],
            y=first["y"][5],
            mode="lines",
            name="Gaussian fit",
            line=dict(color="darkorange", width=1.5),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][6],
            y=first["y"][6],
            mode="markers",
            name="CCF − fit",
            marker=dict(size=3, color="#2c3e50"),
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=first["x"][7],
            y=first["y"][7],
            mode="lines+markers",
            name="Bisector",
            line=dict(color="seagreen", width=1.5),
            marker=dict(size=3),
        ),
        row=3,
        col=2,
    )
    fig.add_hline(y=0.0, line=dict(color="grey", width=1), row=2, col=2)

    # One slider position per chunk, labeled with its order and wavelength
    title_top = f"{title}<br>⟨RV⟩ = {rv_fiber:.2f} ± {rv_fiber_err:.2f} m/s from {np.sum(inlier)}/{len(table)} chunks"
    steps = []
    for chunk in chunks:
        steps.append(
            dict(
                method="update",
                label=chunk["label"],
                args=[
                    {"x": chunk["x"], "y": chunk["y"]},
                    {"title.text": f"{title_top}<br>{chunk['title']}"},
                    [2, 3, 4, 5, 6, 7, 8, 9],
                ],
            ),
        )

    fig.update_layout(
        title=dict(
            text=f"{title_top}<br>{first['title']}",
            yref="container",
            y=0.99,
            yanchor="top",
        ),
        sliders=[
            dict(
                active=0,
                steps=steps,
                currentvalue=dict(prefix="Active chunk: ", suffix=" µm"),
                # Above the top panel. Plotly makes room only for horizontal labels, so the bottom pad
                # leaves room for the angled labels and the panel's title.
                y=1.0,
                yanchor="bottom",
                pad=dict(t=0, b=110),
            ),
        ],
        hovermode="closest",
        width=1400,
        height=1250,
        margin=dict(t=260, b=60),
    )
    fig.update_xaxes(title_text="Wavelength (µm)", row=1, col=1)
    fig.update_yaxes(title_text="RV − ⟨RV⟩ (m/s)", row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(title_text="CCF", row=1, col=2)
    fig.update_xaxes(title_text="Velocity (m/s)", matches="x2", row=2, col=2)
    fig.update_yaxes(title_text="Residual", row=2, col=2)
    fig.update_xaxes(title_text="Rest wavelength (µm)", row=3, col=1)
    fig.update_yaxes(title_text="Flux", row=3, col=1)
    fig.update_xaxes(title_text="Bisector velocity (m/s)", row=3, col=2)
    fig.update_yaxes(title_text="Depth fraction", autorange="reversed", row=3, col=2)

    base_path = model.get_output_path(output_dir=primitive.output_dir, suffix=primitive.suffix)
    output_path_html = base_path.replace(".fits", "_preview.html")

    if primitive.save_preview:
        fig.write_html(
            output_path_html,
            include_plotlyjs="cdn",
            post_script=_ANGLE_SLIDER_LABELS_JS,
        )
        logger.info(f"Wrote the stellar RV preview {output_path_html}")

    if primitive.show_preview:
        show_figure(fig, post_script=_ANGLE_SLIDER_LABELS_JS)

    primitive._output["preview"] = {
        "html": output_path_html,
        "fig": fig,
    }
