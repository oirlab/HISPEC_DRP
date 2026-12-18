"""
Preview of the trace position primitive (:class:`~hispecdrp.primitives.trace_fitting.tracepos_primitive.TracePositionPrimitive`).

:func:`create_tracepos_preview` makes one HTML page that shows the image of one fiber with its
fitted traces on top, and the position residuals and FWHM of one order of that fiber, with
dropdown lists that pick the fiber and the order.
"""

import base64
import io
import logging

import matplotlib
import numpy as np
from PIL import Image
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ... import datamodels
from ...utils.plotly_utils import show_figure


logger = logging.getLogger(__name__)

__all__ = ["create_tracepos_preview"]

# The fiber and order dropdowns of the preview would each overwrite the visibility the other set,
# so their buttons do nothing themselves and this script keeps the chosen fiber and order and
# shows the traces whose meta matches them (an order of null matches every order).
_SHOW_FIBER_AND_ORDER_JS = """
var gd = document.getElementById('{plot_id}');
var choice = {fiber: gd.data[0].meta.fiber, order: gd.data[2].meta.order};
gd.on('plotly_buttonclicked', function(e) {
    choice[e.menu.name] = e.button.args[0];
    var visible = gd.data.map(function(t) {
        return t.meta.fiber === choice.fiber && (t.meta.order === null || t.meta.order === choice.order);
    });
    Plotly.restyle(gd, {visible: visible});
});
"""


def create_tracepos_preview(primitive) -> None:
    """
    Makes the preview page of the trace position primitive, from its input images and its
    output model.

    The page holds the figure of :func:`make_tracepos_preview_figure`. With
    ``primitive.save_preview`` it is written next to the output file as ``*_preview.html``; with
    ``primitive.show_preview`` it is opened. The path and the figure are stored in
    ``primitive._output['preview']``.
    """
    tracepos_model = primitive._output["output"]
    output_path = primitive.generate_output_path(tracepos_model).replace(".fits", "_preview.html")
    title = f"Trace positions: {output_path.split('/')[-1]}"
    fig = make_tracepos_preview_figure(primitive._input_by_fiber, tracepos_model, title)

    if primitive.save_preview:
        fig.write_html(output_path, include_plotlyjs="cdn", post_script=_SHOW_FIBER_AND_ORDER_JS)
        logger.info(f"Wrote the trace position preview {output_path}")

    if primitive.show_preview:
        show_figure(fig, post_script=_SHOW_FIBER_AND_ORDER_JS)

    primitive._output["preview"] = {"html": output_path, "fig": fig}


def make_tracepos_preview_figure(input_by_fiber: dict, tracepos_model, title: str) -> go.Figure:
    """
    Returns the preview figure of the trace positions: the image of one fiber with its fitted
    traces on top, and the position residuals and FWHM of one order of that fiber, with
    dropdown lists that pick the fiber and the order.

    Each image is binned by 2 x 2 pixels, colored from 0 to its 98th percentile and embedded as a
    PNG, which takes far less space than the image values. Each trace is drawn every 8 pixels
    along the dispersion axis. The residuals are the measured positions (``POS_MEAS``) minus the
    polynomial (``POS``), and the FWHM is the measured ``FWHM``, both at every pixel. The
    dropdowns work only on a page written with ``_SHOW_FIBER_AND_ORDER_JS`` (see
    :func:`create_tracepos_preview`).

    Parameters
    ----------
    input_by_fiber : dict
        The input image (a model or a path) of each fiber, keyed by fiber.
    tracepos_model : TracePosModel
        The trace positions fitted to those images.
    title : str
        The title of the figure.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    fibers = list(input_by_fiber.keys())
    res = 2
    step = 8
    order_vec = datamodels.open(input_by_fiber[fibers[0]]).make_order_vec()

    fig = make_subplots(
        rows=2,
        cols=2,
        specs=[[{"rowspan": 2}, {}], [None, {}]],
        column_widths=[0.55, 0.45],
        horizontal_spacing=0.08,
        vertical_spacing=0.1,
        subplot_titles=(
            "Image with the fitted traces",
            "Trace position residuals: measured minus polynomial",
            "Measured trace FWHM",
        ),
    )

    # Each trace's meta names its fiber and order (None for every order), and the script in
    # _SHOW_FIBER_AND_ORDER_JS shows the traces of the fiber and order the dropdowns pick
    for fiber in fibers:
        input_model = datamodels.open(input_by_fiber[fiber])
        image = input_model.rate
        vmax = np.nanquantile(image, 0.98)
        fig.add_trace(
            go.Image(
                source=make_image_png_uri(image, vmax, res),
                x0=(res - 1) / 2,
                dx=res,
                y0=(res - 1) / 2,
                dy=res,
                hoverinfo="skip",
                meta={"fiber": fiber, "order": None},
                visible=fiber == fibers[0],
            ),
            row=1,
            col=1,
        )

        # All orders in one line, split by NaN, so each fiber is one trace
        pos = getattr(tracepos_model, f"POS_FIB{fiber}")
        pixels = np.append(np.arange(0, pos.shape[1], step), pos.shape[1] - 1)
        xdisp, disp, orders = [], [], []
        for i in range(pos.shape[0]):
            xdisp.extend(pos[i, pixels])
            disp.extend(pixels)
            orders.extend([order_vec[i]] * pixels.size)
            xdisp.append(np.nan)
            disp.append(np.nan)
            orders.append(np.nan)
        if tracepos_model.meta.orders_are_vertical:
            x, y = xdisp, disp
        else:
            x, y = disp, xdisp
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                customdata=orders,
                mode="lines",
                line=dict(color="red", width=1),
                hovertemplate="Order %{customdata}<br>x = %{x:.2f}<br>y = %{y:.2f}<extra></extra>",
                meta={"fiber": fiber, "order": None},
                visible=fiber == fibers[0],
            ),
            row=1,
            col=1,
        )

        # The position residuals and FWHM of every order, as float32 at every pixel (NaN where not measured)
        pos_meas = getattr(tracepos_model, f"POS_MEAS_FIB{fiber}")
        pos_resid = (pos_meas - pos).astype(np.float32)
        fwhm = getattr(tracepos_model, f"FWHM_FIB{fiber}").astype(np.float32)
        for i in range(pos_resid.shape[0]):
            visible = fiber == fibers[0] and i == 0
            fig.add_trace(
                go.Scatter(
                    x0=0,
                    dx=1,
                    y=pos_resid[i],
                    mode="markers",
                    marker=dict(size=3, color="black"),
                    hovertemplate="pixel %{x}<br>%{y:.5f} px<extra></extra>",
                    meta={"fiber": fiber, "order": int(order_vec[i])},
                    visible=visible,
                ),
                row=1,
                col=2,
            )
            fig.add_trace(
                go.Scatter(
                    x0=0,
                    dx=1,
                    y=fwhm[i],
                    mode="markers",
                    marker=dict(size=3, color="black"),
                    hovertemplate="pixel %{x}<br>%{y:.5f} px<extra></extra>",
                    meta={"fiber": fiber, "order": int(order_vec[i])},
                    visible=visible,
                ),
                row=2,
                col=2,
            )

    # The buttons only carry their value; the script does the switching
    fiber_buttons = [dict(label=f"Fiber {fiber}", method="skip", args=[fiber]) for fiber in fibers]
    order_buttons = [
        dict(label=f"Order {order}", method="skip", args=[int(order)]) for order in order_vec
    ]
    fig.update_layout(
        title=dict(text=title, y=0.98, yref="container"),
        updatemenus=[
            dict(
                name="fiber",
                buttons=fiber_buttons,
                direction="down",
                x=0.0,
                xanchor="left",
                y=1.04,
                yanchor="bottom",
            ),
            dict(
                name="order",
                buttons=order_buttons,
                direction="down",
                x=0.6,
                xanchor="left",
                y=1.04,
                yanchor="bottom",
            ),
        ],
        showlegend=False,
        width=1500,
        height=950,
        margin=dict(t=120),
    )
    fig.update_xaxes(title_text="Column (pix)", row=1, col=1)
    fig.update_yaxes(title_text="Row (pix)", scaleanchor="x", row=1, col=1)
    fig.update_xaxes(title_text="Pixel along the dispersion axis", row=2, col=2)
    fig.update_xaxes(matches="x3", row=1, col=2)
    fig.update_yaxes(title_text="Residuals (pix)", row=1, col=2)
    fig.update_yaxes(title_text="FWHM (pix)", row=2, col=2)
    return fig


def make_image_png_uri(image: np.ndarray, vmax: float, res: int) -> str:
    """
    Returns an image as a base64 PNG data URI for a Plotly ``go.Image``: binned by ``res`` x
    ``res`` pixels and colored with viridis from 0 to ``vmax``.

    The edge rows and columns that don't fill a whole bin are dropped, and NaN pixels are drawn
    as 0.

    Parameters
    ----------
    image : np.ndarray
        The image, with shape ``(Nrows, Ncols)``.
    vmax : float
        The value drawn with the top color of the colormap.
    res : int
        The number of pixels on each side of a bin.

    Returns
    -------
    str
        The data URI of the PNG.
    """
    Nrows = image.shape[0] // res * res
    Ncols = image.shape[1] // res * res
    binned = (
        np.nan_to_num(image[:Nrows, :Ncols])
        .reshape(Nrows // res, res, Ncols // res, res)
        .mean(axis=(1, 3))
    )
    scaled = np.clip(binned / vmax, 0.0, 1.0)
    rgb = (matplotlib.colormaps["viridis"](scaled)[:, :, :3] * 255).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
