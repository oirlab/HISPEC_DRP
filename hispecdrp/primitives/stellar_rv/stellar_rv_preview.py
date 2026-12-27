"""
Preview of the stellar RV primitive (:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`).

:func:`create_stellar_rv_preview` makes one HTML page from the fiber's ``RVCCF_FIB*`` table. The
top panel shows the RV of every chunk against its wavelength. A click on a chunk in that panel or
the arrow keys pick one chunk, whose
spectrum (with the mask lines at the chunk's RV), CCF and CCF bisector are shown below.
"""

import logging

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ...utils.plotly_utils import show_figure
from ..line_fitting.fit_lines import _gauss_emission_model
from ..utils.ccf.ccf_bisector import calc_bisector_inverse_slope
from ..utils.ccf.ccf_fitting import calc_ccf_metrics
from ..utils.ccf.rv_combine_utils import combine_rvs_median_mad
from ..utils.spectral_utils import doppler_shift_wave, get_fiber_spectrum


logger = logging.getLogger(__name__)

__all__ = ["create_stellar_rv_preview"]

# The script that the page is written and shown with, which picks the active chunk. Clicking a
# chunk in the RV panel (traces 0 to 2, whose last customdata column is the chunk's row in the
# table) or pressing the left and right arrow keys puts that chunk's data into traces 3 to 10 and
# its line into the title, from the layout's meta. The arrow keys step to the chunk at the next
# shorter or longer wavelength, from the rows of the table in increasing WAVECENTER in the layout's
# meta. Plotly fills in {plot_id}.
_PREVIEW_JS = """
var gd = document.getElementById("{plot_id}");
var active = 0;
function selectChunk(i) {
    var updates = gd.layout.meta.chunk_updates;
    active = i;
    Plotly.update(gd, updates[i][0], updates[i][1], [3, 4, 5, 6, 7, 8, 9, 10]);
}
function stepChunk(step) {
    var byWave = gd.layout.meta.rows_by_wavelength;
    var position = byWave.indexOf(active) + step;
    if (position < 0 || position >= byWave.length) {
        return;
    }
    selectChunk(byWave[position]);
}
gd.on("plotly_click", function (data) {
    var point = data.points[0];
    if (point.curveNumber <= 2) {
        selectChunk(point.customdata[point.customdata.length - 1]);
    }
});
document.addEventListener("keydown", function (event) {
    if (event.key === "ArrowRight") {
        stepChunk(1);
    } else if (event.key === "ArrowLeft") {
        stepChunk(-1);
    }
});
"""


def create_stellar_rv_preview(primitive) -> None:
    """
    Makes the preview page of the fiber with the starlight: the RV of every chunk, and the CCF, spectrum and bisector of the active chunk, which a click on the chunk or the arrow keys pick.

    The page is built from the fiber's ``rvccf_fib{fiber}`` and ``rvccfavg_fib{fiber}`` tables on
    the output model. With ``primitive.save_preview`` it is written next to the output file as
    ``*_preview.html``. With ``primitive.show_preview`` it is opened in the browser. The path and
    the figure are stored in ``primitive._output['preview']``.

    The top left panel shows the RV of every chunk against its wavelength, with its RV error
    as an error bar. The chunks used in the fiber's RV (INLIER 1) are filled
    blue circles and the others are grey X markers; the dashed line is the fiber's RV and the
    shaded band is its error. When ``primitive.rv_outlier_sigma`` is finite (not None or
    ``np.inf``), the chunks rejected as outliers are orange X markers instead, and two dotted
    orange lines are drawn at the median RV plus and minus ``rv_outlier_sigma`` times the MAD, both
    from :func:`~hispecdrp.primitives.utils.ccf.rv_combine_utils.combine_rvs_median_mad`. A chunk
    is rejected when it is more than ``rv_outlier_sigma`` times the larger of the MAD and its own
    RV error from the median, so a chunk with a large error can lie outside the lines and still be
    used. An outlier is a chunk the primitive could combine (finite RV and RV error and a positive
    WEIGHT) that isn't used. The active chunk is always drawn on top as a red diamond.

    The other panels show the active chunk. To the right of the RV panel, the CCF panel shows the
    chunk's CCF from the table, the Gaussian fit that gave its RV, and a vertical line at that RV,
    and the small panel below it shows the CCF minus the fit. The fit is redone here as the pipeline
    does it (:func:`~hispecdrp.primitives.utils.ccf.ccf_fitting.calc_ccf_metrics`): one Gaussian on a
    constant, fit unweighted to the negative of the CCF of the table, which peaks at the RV,
    started at the center of the velocity grid, with its FWHM bounded by the chunk's LINE_FWHM.
    The CCF panel also shows the CCF of
    ``rvccfavg_fib{fiber}``, the mean of the CCFs of the chunks used weighted by WEIGHT, which stays
    the same for every chunk. Nothing is measured from it. Each CCF, and the chunk's fit and
    residuals, are plotted divided by the continuum of that CCF, the mean of its first and last
    points, so every continuum is at 1. The table keeps the CCFs as they were computed.
    Below the RV panel, the spectrum panel shows the chunk's good pixels (data-quality flag 0)
    between WAVEMIN and WAVEMAX in the star's rest frame, with a vertical line at the center of each mask
    line. The rest frame removes the fiber's RV (``RV`` of ``rvccfavg_fib{fiber}``) and the
    barycentric velocity, so the lines sit on their features at any RV, and a chunk whose RV is
    off from the fiber's shows its lines off their features. The mask lines are those of
    :meth:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive.get_line_mask`.
    To its right, the bisector panel shows the bisector of the CCF, from
    :func:`~hispecdrp.primitives.utils.ccf.ccf_bisector.calc_bisector_inverse_slope`, which is
    the function that computed the BIS in the table.

    The first chunk of the table is active at first. A script that the page is written and shown
    with makes a chunk active when its point in the RV panel is clicked, and steps the active chunk
    to the next shorter or longer wavelength with the left and right arrow keys. The title gives the number of mask lines
    of all the orders in the table, and the active chunk's order, number, wavelength, RV and BIS,
    and, when ``chunk_mode`` is ``"order"``, its number of lines, or, when it is ``"lbl"``, the
    ``WEIGHT`` (its depth), ``ASYMMETRY`` and ``TILT`` of its line from the mask, when the lines
    have those columns.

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
    # Doppler factor of the fiber's RV and the barycentric velocity.
    rest_factor = doppler_shift_wave(1.0, rv_fiber, vel_bc)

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

    # The RV of each chunk against wavelength (traces 0 to 2). Arrays read from a FITS file are
    # big-endian, which plotly can't write, so every plotted array is converted to native float64.
    wave_chunks = table["WAVECENTER"].astype(np.float64)
    rv = table["RV"].astype(np.float64)
    rv_err = table["RV_ERR"].astype(np.float64)
    inlier = np.asarray(table["INLIER"]) == 1

    # The outliers: the chunks the primitive could combine that the outlier test rejected. Trace 2
    # is always added, empty without an outlier test, so the traces after it keep their numbers.
    outlier_sigma = primitive.rv_outlier_sigma
    has_outlier_test = outlier_sigma is not None and outlier_sigma != np.inf
    valid = np.isfinite(rv) & np.isfinite(rv_err) & (table["WEIGHT"].astype(np.float64) > 0)
    outlier = valid & ~inlier & has_outlier_test
    not_used = ~inlier & ~outlier
    customdata = np.column_stack(
        [
            table["ORDER"],
            table["CHUNK_ID"],
            rv,
            rv_err,
            table["WEIGHT"],
            table["N_GOOD"],
            # The chunk's row in the table, for the click in _PREVIEW_JS
            np.arange(len(table)),
        ],
    )
    hovertemplate = (
        "Order %{customdata[0]:d}, chunk %{customdata[1]:d}<br>"
        "λ = %{x:.5f} µm<br>"
        "RV = %{customdata[2]:.2f} ± %{customdata[3]:.2f} m/s<br>"
        "Weight = %{customdata[4]:.3g}, good pixels = %{customdata[5]:d}<extra></extra>"
    )
    fig.add_trace(
        go.Scatter(
            x=wave_chunks[inlier],
            y=rv[inlier],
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
            x=wave_chunks[not_used],
            y=rv[not_used],
            error_y=dict(type="data", array=rv_err[not_used], width=0),
            mode="markers",
            name=f"Not used ({np.sum(not_used)})",
            marker=dict(size=7, color="grey", symbol="x"),
            customdata=customdata[not_used],
            hovertemplate=hovertemplate,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=wave_chunks[outlier],
            y=rv[outlier],
            error_y=dict(type="data", array=rv_err[outlier], width=0),
            mode="markers",
            name=f"Outliers ({np.sum(outlier)})",
            marker=dict(size=8, color="darkorange", symbol="x"),
            customdata=customdata[outlier],
            hovertemplate=hovertemplate,
            showlegend=has_outlier_test,
        ),
        row=1,
        col=1,
    )
    if has_outlier_test:
        # The MAD part of the outlier threshold, around the median, as the primitive computes them
        _, median_rv, mad_rv = combine_rvs_median_mad(
            rv,
            np.where(valid, rv_err, np.nan),
            outlier_sigma,
        )
        for y in (median_rv - outlier_sigma * mad_rv, median_rv + outlier_sigma * mad_rv):
            fig.add_hline(y=y, line=dict(color="darkorange", dash="dot", width=1.5), row=1, col=1)
    fig.add_hline(y=rv_fiber, line=dict(color="crimson", dash="dash", width=2), row=1, col=1)
    if np.isfinite(rv_fiber_err):
        fig.add_hrect(
            y0=rv_fiber - rv_fiber_err,
            y1=rv_fiber + rv_fiber_err,
            fillcolor="crimson",
            opacity=0.15,
            line_width=0,
            row=1,
            col=1,
        )

    # The data of each chunk, which _PREVIEW_JS puts into traces 3 to 10. In "order" mode a chunk is
    # its whole order, so its lines are those of the order.
    is_order_mode = primitive.get_chunk_mode() == "order"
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
        order_lines = lines_by_order[order]
        centers = order_lines["CENTER"].data
        in_chunk_lines = (centers >= row["WAVEMIN"] / rest_factor) & (
            centers <= row["WAVEMAX"] / rest_factor
        )
        chunk_lines = order_lines[in_chunk_lines]
        centers = centers[in_chunk_lines]
        spec_lo = np.nanmin(spec)
        spec_hi = np.nanmax(spec)
        line_x = np.repeat(centers, 3)
        line_x[2::3] = np.nan
        line_y = np.tile([spec_lo, spec_hi, np.nan], len(centers))

        # The CCF, its Gaussian fit and its bisector. The CCF in the table dips at the star's RV,
        # and the pipeline fit its negative, which peaks there.
        ccf = row["CCF"].astype(np.float64)
        fit = calc_ccf_metrics(vel_grid, -ccf, vel_center, row["LINE_FWHM"], calc_bis=False)
        ccf_fit = -_gauss_emission_model(fit.popt, vel_grid)
        _, _, _, _, _, _, levels, bisector = calc_bisector_inverse_slope(vel_grid, ccf)

        # The CCF, fit and residuals are plotted divided by the CCF's continuum, the mean of its
        # first and last points, as for the bisector, so the continuum is at 1
        continuum = 0.5 * (ccf[0] + ccf[-1])
        ccf = ccf / continuum
        ccf_fit = ccf_fit / continuum

        # The chunk's part of the title: a bold heading, its RV and BIS, then its number of lines
        # in "order" mode or, in "lbl" mode, its line's depth (the mask WEIGHT), asymmetry and tilt
        chunk_items = [
            f"<b>RV</b> {row['RV']:.2f} ± {row['RV_ERR']:.2f} m/s",
            f"<b>BIS</b> {row['BIS']:.2f} ± {row['BIS_ERR']:.2f} m/s",
        ]
        if is_order_mode:
            chunk_items.append(f"<b>Lines</b> {len(lines_by_order[order])}")
        else:
            for name, label in (("WEIGHT", "Depth"), ("ASYMMETRY", "Asymmetry"), ("TILT", "Tilt")):
                if name in chunk_lines.colnames:
                    values = ", ".join(f"{v:.3f}" for v in chunk_lines[name])
                    chunk_items.append(f"<b>{label}</b> {values}")
        chunk_title = (
            f"<span style='font-size:17px'><b>Order {order} · chunk {row['CHUNK_ID']} · "
            f"{row['WAVECENTER']:.5f} µm</b></span><br>"
            f"<span style='font-size:14px'>{'    ·    '.join(chunk_items)}</span>"
        )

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
                    [row["RV"]],
                    spec,
                    line_y,
                    ccf,
                    [np.nanmin(ccf), np.nanmax(ccf)],
                    ccf_fit,
                    ccf - ccf_fit,
                    levels,
                ],
                "title": chunk_title,
            },
        )

    # The active chunk (traces 3 to 10), starting with the first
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
            name="Chunk CCF",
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

    # The mean CCF of the chunks used, from the avg table (trace 11), which _PREVIEW_JS leaves alone,
    # divided by its own continuum like the chunk's CCF
    ccf_mean = avg_table["CCF"][0].astype(np.float64)
    ccf_mean = ccf_mean / (0.5 * (ccf_mean[0] + ccf_mean[-1]))
    fig.add_trace(
        go.Scatter(
            x=vel_grid,
            y=ccf_mean,
            mode="lines",
            name=f"Mean CCF of the {np.sum(inlier)} chunks used",
            line=dict(color="mediumpurple", width=1.5),
        ),
        row=1,
        col=2,
    )

    # The update of traces 3 to 10 and the title for each chunk, in table order, which _PREVIEW_JS
    # reads from the layout's meta
    # The mask lines of every order in the table
    n_lines_total = sum(len(lines_by_order[order]) for order in orders)
    # The fiber's part of the title: the title in bold, then its RV and line counts in grey, above
    # the active chunk's part
    title_top = (
        f"<b>{title}</b><br>"
        f"<span style='font-size:13px;color:grey'>⟨RV⟩ {rv_fiber:.2f} ± {rv_fiber_err:.2f} m/s"
        f"    ·    {np.sum(inlier)}/{len(table)} chunks used    ·    {n_lines_total} lines</span>"
    )
    chunk_updates = [
        [
            {"x": chunk["x"], "y": chunk["y"]},
            {"title.text": f"{title_top}<br><br>{chunk['title']}"},
        ]
        for chunk in chunks
    ]
    # The rows of the table in increasing wavelength, which the arrow keys step through
    rows_by_wavelength = np.argsort(wave_chunks, kind="stable").tolist()

    fig.update_layout(
        title=dict(
            text=f"{title_top}<br><br>{first['title']}",
            yref="container",
            y=0.975,
            yanchor="top",
        ),
        meta={"chunk_updates": chunk_updates, "rows_by_wavelength": rows_by_wavelength},
        hovermode="closest",
        width=1400,
        height=1250,
        margin=dict(t=180, b=60),
    )
    fig.update_xaxes(title_text="Wavelength (µm)", row=1, col=1)
    fig.update_yaxes(title_text="RV (m/s)", row=1, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=2)
    fig.update_yaxes(title_text="CCF / continuum", row=1, col=2)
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
            post_script=_PREVIEW_JS,
        )
        logger.info(f"Wrote the stellar RV preview {output_path_html}")

    if primitive.show_preview:
        show_figure(fig, post_script=_PREVIEW_JS)

    primitive._output["preview"] = {
        "html": output_path_html,
        "fig": fig,
    }
