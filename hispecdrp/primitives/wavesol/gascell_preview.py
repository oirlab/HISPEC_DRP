"""
Interactive Plotly preview of the gas cell wavelength solution fit (FitGasCellWavesolPrimitive).
"""

import logging

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .order_preview import (
    add_order_controls,
    get_order_wavelength_decimals,
    get_pixel_axis_ticks,
    write_order_preview,
)


logger = logging.getLogger(__name__)

__all__ = ["create_gascell_preview"]


def create_gascell_preview(primitive):
    """
    Interactive preview of the gas cell fit: the data and the best-fit forward model (top) and
    their residuals (bottom) against the fitted wavelength, one fit order at a time.

    A slider steps through the fitted orders in increasing wavelength (decreasing order number).
    Each tick shows the order number above the rail and the order's mean wavelength below it
    (from the starting wavelength grid where available, otherwise from the fit). With more than
    one fitted fiber, a dropdown at the top right selects the fiber and rebuilds the slider
    for it. Order / Full bandpass buttons, left of the slider, switch between
    one order and every order of the fiber. Each (fiber, order) combination has its own three
    traces, and the controls only toggle their visibility. The controls come from
    :func:`.order_preview.add_order_controls`.

    Reads ``output`` and ``fit_results`` from ``primitive._output``, saves the HTML if
    ``primitive.save_preview``, shows the figure if ``primitive.show_preview``, and stores
    ``dict(html, fig)`` in ``primitive._output['preview']``.
    """
    output_model = primitive._output["output"]
    fit_results = primitive._output["fit_results"]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        vertical_spacing=0.08,
    )

    if not fit_results:
        logger.warning("No gas cell fits available to preview.")
        fig.update_layout(title="No gas cell fits available to preview.")
        primitive._output["preview"] = dict(html=None, fig=fig)
        return

    order_vec = output_model.make_order_vec()
    traces_per_order = 3  # data, model, residuals

    # Mean wavelength of each fit order, from the model's wavelength grid
    mean_waves_all = []
    for fit_result in fit_results:
        wave = getattr(output_model, f"wave_fib{fit_result['fiber']}")
        oi_fit = [np.flatnonzero(order_vec == order)[0] for order in fit_result["orders"]]
        mean_waves_all.append(np.array([np.nanmean(wave[oi]) for oi in oi_fit]))
    wave_decimals = get_order_wavelength_decimals(
        [fit_result["orders"] for fit_result in fit_results],
        mean_waves_all,
    )

    # Hover shows the pixel (0-indexed): each trace holds a full order row, so the point index
    # is the pixel
    HOVER = "Order {order}<br>Pixel %{{pointNumber}}<br>%{{x:.6f}} µm<br>%{{y:.2f}} e-/s"

    # One entry per fit fiber, as add_order_controls describes
    fiber_meta = []
    for fit_result, mean_waves in zip(fit_results, mean_waves_all):
        fiber = fit_result["fiber"]
        wave = getattr(output_model, f"wave_fib{fiber}")
        spec = getattr(output_model, f"spec_fib{fiber}")
        first_trace = len(fig.data)
        subtitles = []
        notes = []
        pixel_ticks = []
        visible = []
        # Orders in increasing mean wavelength (decreasing order number). Every per-order list
        # below and the traces follow this sequence, so index 0 is the shortest wavelength.
        o_sorted = np.argsort(mean_waves, kind="stable")
        for k, o in enumerate(o_sorted):
            order = fit_result["orders"][o]
            oi = np.flatnonzero(order_vec == order)[0]
            w = wave[oi].astype(np.float32)
            is_visible = len(fiber_meta) == 0 and k == 0
            hover = HOVER.format(order=order)
            visible.append(list(range(len(fig.data), len(fig.data) + traces_per_order)))
            fig.add_trace(
                go.Scatter(
                    x=w,
                    y=spec[oi].astype(np.float32),
                    mode="lines",
                    name="Data",
                    line=dict(color="black", width=2),
                    legendgroup="data",
                    showlegend=True,
                    visible=is_visible,
                    hovertemplate=hover,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=w,
                    y=fit_result["model"][o].astype(np.float32),
                    mode="lines",
                    name="Model",
                    line=dict(color="#e03d6b", width=2),
                    legendgroup="model",
                    showlegend=True,
                    visible=is_visible,
                    hovertemplate=hover,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=w,
                    y=fit_result["residuals"][o].astype(np.float32),
                    mode="lines",
                    name="Residuals",
                    line=dict(color="#0088CC", width=2),
                    legendgroup="resid",
                    showlegend=True,
                    visible=is_visible,
                    hovertemplate=hover,
                ),
                row=2,
                col=1,
            )
            subtitles.append(f"Order {order} ({mean_waves[o]:.{wave_decimals}f} µm)")
            notes.append(_chi2_red_latex("order", fit_result["chi2_red_orders"][o]))
            pixel_ticks.append(get_pixel_axis_ticks(wave[oi]))
        # Plain-text title per fiber and subtitle per order. Plotly cannot mix LaTeX with plain
        # text in one string, so the reduced chi2 values are separate LaTeX annotations.
        fiber_meta.append(
            dict(
                fiber=fiber,
                orders=np.asarray(fit_result["orders"])[o_sorted],
                mean_waves=np.asarray(mean_waves)[o_sorted],
                title=f"Gas cell fit — Fiber {fiber}",
                summary=_chi2_red_latex("global", fit_result["chi2_red"]),
                subtitles=subtitles,
                notes=notes,
                pixel_ticks=pixel_ticks,
                visible=visible,
                layouts=[{}] * len(o_sorted),
                full_visible=list(range(first_trace, len(fig.data))),
                full_legend=list(
                    range(first_trace, first_trace + traces_per_order),
                ),  # one entry per line type
                full_subtitle="All orders",
                full_layout={},
            ),
        )

    add_order_controls(
        fig,
        fiber_meta,
        wave_decimals,
        reset_axes={
            "xaxis.autorange": True,
            "xaxis2.autorange": True,
            "yaxis.autorange": True,
            "yaxis2.autorange": True,
        },
        pixel_axis_matches="x2",
    )
    grid = dict(showgrid=True, gridcolor="rgba(200,200,200,0.3)")
    fig.update_xaxes(**grid)
    fig.update_layout(xaxis3_showgrid=False)  # pixel ticks don't get their own grid lines
    fig.update_xaxes(title_text="Wavelength (micron)", row=2, col=1)
    fig.update_yaxes(**grid)
    fig.update_yaxes(title_text="Flux (e-/s)", row=1, col=1)
    fig.update_yaxes(title_text="Residuals (e-/s)", row=2, col=1)

    base_path = output_model._generate_output_path(
        output_dir=primitive.output_dir,
        suffix=primitive.suffix,
    )
    write_order_preview(primitive, fig, base_path)


def _chi2_red_latex(label, value):
    """
    Returns the LaTeX for a reduced chi2, e.g. chi^2_{nu, global} = 1.10, all in bold (\\boldsymbol
    so the Greek letters are bold too; needs the full MathJax build, see utils.plotly_utils.MATHJAX_URL).
    """
    return rf"$\boldsymbol{{\chi^2_{{\nu,\,\mathrm{{{label}}}}} = {value:.2f}}}$"
