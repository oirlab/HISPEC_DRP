"""
Interactive Plotly preview of the line-based wavelength solution fit (CalculateChebyshev2DWLSPrimitive),
for the LFC, etalon and HCL.
"""

import logging

import numpy as np
from plotly.colors import qualitative
import plotly.graph_objects as go

from .order_preview import (
    add_order_controls,
    get_order_wavelength_decimals,
    get_pixel_axis_ticks,
    write_order_preview,
)
from .wavesol_cheb2d_primitive import _STATUS_CLIPPED, _STATUS_FLAGGED, _STATUS_KEPT


logger = logging.getLogger(__name__)

__all__ = ["create_wavesol_cheb2d_preview"]

# Marker style of each line status, in the order the traces are drawn (kept lines on top). The
# color is that of the line's order.
_STYLES = {
    _STATUS_FLAGGED: dict(label="Rejected (LINE_DQ)", symbol="circle-open", size=6, opacity=0.4),
    _STATUS_CLIPPED: dict(label="Clipped by fit", symbol="x", size=7, opacity=1.0),
    _STATUS_KEPT: dict(label="Used in fit", symbol="circle", size=6, opacity=1.0),
}


def create_wavesol_cheb2d_preview(primitive):
    """
    Interactive preview of the line-based wavelength solution: the velocity residual of every line
    against the fitted wavelength.

    The plot shows, one fit order at a time, the lines used in the fit, the lines the fit clipped
    and the lines rejected by their LINE_DQ flags before the fit, with the RMS of the used lines as
    dashed lines. A pixel axis runs along its top. The slider, the fiber dropdown and the Order /
    Full bandpass buttons are those of the gas cell preview, from
    :func:`.order_preview.add_order_controls`.

    Reads ``output``, ``line_data`` and ``source`` from ``primitive._output``, saves the HTML if
    ``primitive.save_preview``, shows the figure if ``primitive.show_preview``, and stores
    ``dict(html, fig)`` in ``primitive._output['preview']``.
    """
    output_model = primitive._output["output"]
    line_data = primitive._output.get("line_data") or {}
    if not line_data:
        logger.warning("No line data available; skipping wavelength solution preview.")
        return

    source = primitive._output.get("source") or ""
    src_label = {"lfc": "LFC", "etalon": "Etalon", "hcl": "HCL"}.get(source, source)
    order_vec = output_model.make_order_vec()
    fibers = list(line_data)

    # Mean wavelength of each fit order, from the fitted wavelength solution
    mean_waves_all = []
    for fiber in fibers:
        wave = getattr(output_model, f"wave_fib{fiber}")
        mean_waves_all.append(
            np.array(
                [
                    np.nanmean(wave[np.flatnonzero(order_vec == order)[0]])
                    for order in line_data[fiber]["fit_orders"]
                ],
            ),
        )
    wave_decimals = get_order_wavelength_decimals(
        [line_data[fiber]["fit_orders"] for fiber in fibers],
        mean_waves_all,
    )

    hovertemplate = (
        "Order %{customdata[4]:d}<br>"
        "λ = %{x:.6f} µm<br>"
        "pixel = %{customdata[0]:.2f}<br>"
        "Δv = %{y:.1f} m/s<br>"
        "Δ = %{customdata[1]:+.4f} px<br>"
        "σ(centroid) = %{customdata[2]:.1f} m/s<br>"
        "LINE_DQ = %{customdata[3]:d}"
        "<extra>%{meta}</extra>"
    )

    fig = go.Figure()

    # One entry per fiber, as add_order_controls describes
    fiber_meta = []
    for fiber, mean_waves in zip(fibers, mean_waves_all):
        d = line_data[fiber]
        wave = getattr(output_model, f"wave_fib{fiber}")
        fit_orders = np.asarray(d["fit_orders"])
        # Orders in increasing mean wavelength (decreasing order number). Every per-order list
        # below and the traces follow this sequence, so index 0 is the shortest wavelength.
        o_sorted = np.argsort(mean_waves, kind="stable")
        orders = fit_orders[o_sorted]
        # One color per order from a qualitative palette, so neighboring orders stand apart. The
        # palette repeats after 24 orders.
        palette = qualitative.Dark24
        order_colors = [palette[k % len(palette)] for k in range(len(orders))]
        finite = np.isfinite(d["resid_vel"])
        kept = finite & (d["status"] == _STATUS_KEPT)

        # Statistics of the lines used in the fit, per order and for the fiber. The y-range comes
        # from the used lines, so a few wild outliers do not flatten the plot.
        stats = []
        for order in orders:
            in_o = finite & (d["order"] == order)
            r_kept = d["resid_vel"][in_o & kept]
            rms = float(np.sqrt(np.mean(r_kept**2))) if r_kept.size else np.nan
            stats.append(
                dict(
                    rms=rms,
                    mean=float(np.mean(r_kept)) if r_kept.size else np.nan,
                    lim=_get_residual_limit(r_kept if r_kept.size else d["resid_vel"][in_o], rms),
                    n=[
                        int(np.sum(in_o & (d["status"] == s)))
                        for s in (_STATUS_KEPT, _STATUS_CLIPPED, _STATUS_FLAGGED)
                    ],
                ),
            )
        rms_fiber = float(np.sqrt(np.mean(d["resid_vel"][kept] ** 2))) if kept.any() else np.nan
        mean_fiber = float(np.mean(d["resid_vel"][kept])) if kept.any() else np.nan
        lim_fiber = _get_residual_limit(d["resid_vel"][kept], rms_fiber)
        n_fiber = [
            int(np.sum(finite & (d["status"] == s)))
            for s in (_STATUS_KEPT, _STATUS_CLIPPED, _STATUS_FLAGGED)
        ]

        first_trace = len(fig.data)
        visible = []
        subtitles = []
        notes = []
        pixel_ticks = []
        layouts = []
        for k, (order, st) in enumerate(zip(orders, stats)):
            is_visible = len(fiber_meta) == 0 and k == 0
            oi = np.flatnonzero(order_vec == order)[0]
            w = wave[oi].astype(np.float32)
            order_first = len(fig.data)
            color = order_colors[k]

            # ±RMS of the used lines as dashed lines over the whole order. The +RMS line comes
            # first and holds the full order row, so the preview script reads pixels from it.
            for sign, showlegend in ((1, True), (-1, False)):
                fig.add_trace(
                    go.Scatter(
                        x=w,
                        y=np.full(w.size, sign * st["rms"], dtype=np.float32),
                        mode="lines",
                        name="±RMS (order)",
                        line=dict(color=color, width=1, dash="dash"),
                        hoverinfo="skip",
                        legendgroup="rms",
                        showlegend=showlegend,
                        visible=is_visible,
                    ),
                )

            in_o = finite & (d["order"] == order)
            for status, sty in _STYLES.items():
                sel = in_o & (d["status"] == status)
                fig.add_trace(
                    go.Scatter(
                        x=d["wave"][sel],
                        y=d["resid_vel"][sel],
                        mode="markers",
                        name=sty["label"],
                        marker=dict(
                            color=color,
                            symbol=sty["symbol"],
                            size=sty["size"],
                            opacity=sty["opacity"],
                            line=dict(width=1, color=color),
                        ),
                        error_y=dict(
                            type="data",
                            array=d["err_vel"][sel],
                            visible=status == _STATUS_KEPT,
                            thickness=0.8,
                            width=0,
                            color=color,
                        ),
                        customdata=np.column_stack(
                            [
                                d["pixel"][sel],
                                d["resid_px"][sel],
                                d["err_vel"][sel],
                                d["line_dq"][sel],
                                d["order"][sel],
                            ],
                        ),
                        meta=sty["label"],
                        hovertemplate=hovertemplate,
                        legendgroup=sty["label"],
                        visible=is_visible,
                    ),
                )

            visible.append(list(range(order_first, len(fig.data))))
            subtitles.append(f"Order {order} ({mean_waves[o_sorted[k]]:.{wave_decimals}f} µm)")
            notes.append(_get_stats_latex("order", st["rms"], st["mean"], st["n"]))
            pixel_ticks.append(get_pixel_axis_ticks(wave[oi]))
            layouts.append({"yaxis.range": [-st["lim"], st["lim"]]})

        # Full bandpass: every order's lines and RMS lines. One legend entry per line type, from
        # the first order.
        fiber_meta.append(
            dict(
                fiber=fiber,
                orders=orders,
                mean_waves=np.asarray(mean_waves)[o_sorted],
                title=f"{src_label} wavesol — Fiber {fiber}",
                summary=_get_stats_latex("fiber", rms_fiber, mean_fiber, n_fiber),
                subtitles=subtitles,
                notes=notes,
                pixel_ticks=pixel_ticks,
                visible=visible,
                layouts=layouts,
                full_visible=list(range(first_trace, len(fig.data))),
                full_legend=[i for i in visible[0] if fig.data[i].showlegend is not False],
                full_subtitle="All orders",
                full_layout={"yaxis.range": [-lim_fiber, lim_fiber]},
            ),
        )

    add_order_controls(
        fig,
        fiber_meta,
        wave_decimals,
        reset_axes={"xaxis.autorange": True},
        pixel_axis_matches="x",
    )
    grid = dict(showgrid=True, gridcolor="rgba(200,200,200,0.3)")
    fig.add_hline(y=0, line=dict(color="black", width=1))
    fig.update_layout(
        xaxis=dict(title="Wavelength (micron)", **grid),
        yaxis=dict(
            title="Residual (m/s)",
            range=fiber_meta[0]["layouts"][0]["yaxis.range"],
            zeroline=False,
            **grid,
        ),
        xaxis3_showgrid=False,  # pixel ticks don't get their own grid lines
        hovermode="closest",
    )

    suffix = getattr(primitive, "suffix", None) or "wavesol"
    base_path = output_model._generate_output_path(output_dir=primitive.output_dir, suffix=suffix)
    write_order_preview(primitive, fig, base_path)


def _get_residual_limit(resid_vel, rms):
    """
    Returns the half-height in m/s of the residual panel's y-range: 1.25 times the largest of the
    largest absolute residual, 3 times the RMS and 1 m/s, or 10 m/s without residuals.
    """
    if resid_vel.size == 0:
        return 10.0
    return 1.25 * max(float(np.max(np.abs(resid_vel))), 3 * (rms if np.isfinite(rms) else 0.0), 1.0)


def _get_stats_latex(label, rms, mean, counts):
    """
    Returns the LaTeX for the RMS and mean residual of the used lines and the numbers of used,
    clipped and rejected lines, e.g. RMS_fiber = 3.2 m/s, mean = +0.1 m/s (5012 used, 3 clipped,
    20 rejected), all in bold like the reduced chi2 of the gas cell preview.
    """
    return (
        rf"$\boldsymbol{{\mathrm{{RMS}}_{{\mathrm{{{label}}}}} = {rms:.1f}\ \mathrm{{m/s}},\ "
        rf"\mathrm{{mean}} = {mean:+.1f}\ \mathrm{{m/s}}\ "
        rf"\mathrm{{({counts[0]}\ used,\ {counts[1]}\ clipped,\ {counts[2]}\ rejected)}}}}$"
    )
