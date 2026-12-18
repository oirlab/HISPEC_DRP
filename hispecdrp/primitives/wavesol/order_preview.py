"""
Controls shared by the interactive Plotly previews that show a wavelength solution fit one echelle
order at a time (the gas cell fit and the LFC, etalon and HCL line fits).

The figure has a wavelength axis (``xaxis``) with a pixel axis (``xaxis3``) above it, an order
slider in increasing wavelength, a fiber dropdown and Order / Full bandpass buttons.
"""

import numpy as np
import plotly.graph_objects as go

from ...utils.plotly_utils import FONT_FAMILY, MATHJAX_URL, show_figure


__all__ = [
    "add_order_controls",
    "get_order_wavelength_decimals",
    "get_pixel_axis_ticks",
    "write_order_preview",
]

# Runs in the preview HTML after the plot is drawn, and again after every redraw:
# - Plotly can only label slider ticks below the rail, one label per tick. Draw the order number
#   above the rail and the mean wavelength below each tick, both parsed from the step label
#   "<order> (<wavelength> µm)". The wavelengths are always tilted 45 degrees. Labels that would
#   still overlap are thinned.
# - The "Order" / "Full bandpass" buttons (method 'skip') are handled here, since their action
#   depends on the current fiber and slider position. Full bandpass shows every order of the
#   current fiber using the existing traces (no copies), hides the pixel axis, and zooms out.
#   "Order" re-applies the slider's current step. Picking a fiber while in full bandpass stays in
#   full bandpass. Which traces, legend entries and texts full bandpass shows come from layout.meta.
# - Plotly cannot recompute the pixel axis ticks on zoom (they are a fixed list placed at the
#   wavelengths of round pixels). Recompute them for the visible range of the shown order, with
#   about 8 ticks, the same rule as get_pixel_axis_ticks. The pixel of a point is its index in the
#   wavelength array of the first visible trace on the wavelength axis, which holds a full order row.
# Plotly substitutes {plot_id} with a plain string replace, so other braces are literal.
ORDER_PREVIEW_SCRIPT = """
(function() {
  var gd = document.getElementById('{plot_id}');
  var NS = 'http://www.w3.org/2000/svg';
  var STYLE = 'font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 10px; font-weight: bold; fill: #000000; pointer-events: none;';

  function makeText(parent, x, y, s) {
    var t = document.createElementNS(NS, 'text');
    t.setAttribute('class', 'order-tick-label');
    t.setAttribute('x', x);
    t.setAttribute('y', y);
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('style', STYLE);
    t.textContent = s;
    parent.appendChild(t);
    return t;
  }

  function maxWidth(texts) {
    return texts.reduce(function(w, t) { return Math.max(w, t.getComputedTextLength()); }, 0);
  }

  // Keep every k-th label so neighbours do not overlap
  function thin(texts, spacing, width) {
    var k = Math.ceil((width + 4) / spacing);
    if (k > 1) {
      texts.forEach(function(t, i) { if (i % k !== 0) { t.remove(); } });
    }
  }

  function draw() {
    var ticks = gd.querySelectorAll('.slider-container rect.slider-tick-rect');
    var slider = gd.layout.sliders && gd.layout.sliders[0];
    if (!ticks.length || !slider || !slider.steps) { return; }
    var parent = ticks[0].parentNode;
    parent.querySelectorAll('text.order-tick-label').forEach(function(t) { t.remove(); });

    var orders = [], waves = [], xs = [], tickY = 0, tickLen = 0;
    ticks.forEach(function(tick, i) {
      // Sum the tick's translations without changing them. transform.baseVal.consolidate() would
      // be shorter, but Firefox then rewrites the transform attribute as a matrix, and Plotly adds
      // its next translate after that matrix instead of replacing it, which moves the ticks.
      var list = tick.transform.baseVal, e = 0, f = 0;
      for (var j = 0; j < list.numberOfItems; j++) { e += list.getItem(j).matrix.e; f += list.getItem(j).matrix.f; }
      var x = e + 0.5 * parseFloat(tick.getAttribute('width'));
      tickY = f;
      tickLen = parseFloat(tick.getAttribute('height'));
      var parts = /^(\\S+) \\((\\S+) /.exec(slider.steps[i].label);
      if (!parts) { return; }
      xs.push(x);
      // The rail and grip fill the 25 px above the ticks
      orders.push(makeText(parent, x, tickY - 29, parts[1]));
      waves.push(makeText(parent, x, tickY + tickLen + 11, parts[2]));
    });
    if (xs.length < 2) { return; }
    var spacing = (xs[xs.length - 1] - xs[0]) / (xs.length - 1);

    thin(orders, spacing, maxWidth(orders));

    // Wavelengths are always tilted 45 degrees. Neighbouring labels are then
    // spacing * sin(45) apart across their baselines.
    waves.forEach(function(t) {
      var x = t.getAttribute('x'), y = parseFloat(t.getAttribute('y')) - 4;
      t.setAttribute('y', y);
      t.setAttribute('text-anchor', 'end');
      t.setAttribute('transform', 'rotate(-45 ' + x + ' ' + y + ')');
    });
    thin(waves, spacing * Math.SQRT1_2, 10);
  }

  var lastPixelTicks = null;

  function updatePixelTicks() {
    var fl = gd._fullLayout;
    if (!fl.xaxis3 || !fl.xaxis || !fl.xaxis3.visible) { return; }
    // Wavelengths of the shown order: the first visible trace on the wavelength axis
    var x = null;
    for (var i = 0; i < gd._fullData.length; i++) {
      var d = gd._fullData[i];
      if (d.visible === true && d.xaxis === 'x' && d.x && d.x.length > 1) { x = d.x; break; }
    }
    if (!x) { return; }
    var lo = Math.min(fl.xaxis.range[0], fl.xaxis.range[1]);
    var hi = Math.max(fl.xaxis.range[0], fl.xaxis.range[1]);
    var first = -1, last = -1;
    for (var p = 0; p < x.length; p++) {
      if (x[p] >= lo && x[p] <= hi) { if (first < 0) { first = p; } last = p; }
    }
    if (first < 0) { return; }
    var raw = Math.max((last - first) / 8, 1);
    var mag = Math.pow(10, Math.floor(Math.log10(raw)));
    var step = [1, 2, 5, 10].map(function(m) { return m * mag; }).reduce(function(a, b) {
      return Math.abs(b - raw) < Math.abs(a - raw) ? b : a;
    });
    step = Math.max(1, Math.round(step));
    var vals = [], text = [];
    for (var q = Math.ceil(first / step) * step; q <= last; q += step) {
      if (isFinite(x[q])) { vals.push(x[q]); text.push(String(q)); }
    }
    // Skip when nothing changed, so this relayout does not trigger itself again
    var key = vals.join(',');
    if (key === lastPixelTicks) { return; }
    lastPixelTicks = key;
    Plotly.relayout(gd, {'xaxis3.tickvals': vals, 'xaxis3.ticktext': text});
  }

  function menuIndex(name) {
    var menus = gd.layout.updatemenus || [];
    for (var i = 0; i < menus.length; i++) { if (menus[i].name === name) { return i; } }
    return -1;
  }

  function menuActive(name) {
    var i = menuIndex(name);
    return i < 0 ? 0 : (gd.layout.updatemenus[i].active || 0);
  }

  function showFullBandpass() {
    var meta = gd.layout.meta, f = meta.fibers[menuActive('fiber')];
    var n = gd.data.length, vis = [], legend = [];
    for (var i = 0; i < n; i++) {
      vis.push(f.full_visible.indexOf(i) >= 0 || i === n - 1);  // the last trace is the pixel axis placeholder
      legend.push(f.full_legend.indexOf(i) >= 0);
    }
    var layout = {
      'title.text': f.title, 'title.subtitle.text': f.full_subtitle,
      'annotations[0].text': f.summary, 'annotations[1].text': '', 'xaxis3.visible': false
    };
    Object.assign(layout, meta.reset_axes, f.full_layout);
    Plotly.update(gd, {visible: vis, showlegend: legend}, layout);
  }

  function showOrder() {
    var slider = gd.layout.sliders[0], step = slider.steps[slider.active || 0];
    Plotly.update(gd, step.args[0], step.args[1]);
  }

  gd.on('plotly_buttonclicked', function(e) {
    var name = e.menu && e.menu.name;
    if (name === 'view') {
      if (e.active === 1) { showFullBandpass(); } else { showOrder(); }
    } else if (name === 'fiber' && menuActive('view') === 1) {
      // The fiber button shows that fiber's first order; switch back to full bandpass after it
      setTimeout(showFullBandpass, 50);
    }
  });

  function redraw() { setTimeout(function() { draw(); updatePixelTicks(); }, 0); }
  draw();
  updatePixelTicks();
  ['plotly_afterplot', 'plotly_sliderchange', 'plotly_buttonclicked', 'plotly_relayout'].forEach(function(ev) {
    gd.on(ev, redraw);
  });
})();
"""


def add_order_controls(fig, fiber_meta, wave_decimals, reset_axes, pixel_axis_matches):
    """
    Adds the order slider, the fiber dropdown, the Order / Full bandpass buttons, the title, the two
    summary annotations right of the title and the pixel axis to a preview figure.

    The figure must already hold every trace of every (fiber, order), with only those of the first
    fiber's first order visible. This function adds one more, empty trace last, which makes Plotly
    draw the pixel axis. The legend entries of the single-order view are taken from each trace's
    own ``showlegend``.

    Each entry of ``fiber_meta`` describes one fiber, with its orders in increasing wavelength:

    - ``fiber``: the fiber number.
    - ``orders`` and ``mean_waves``: the order numbers and their mean wavelengths in microns.
    - ``title``: the plain-text title.
    - ``summary``: the text of the first annotation, for the whole fiber.
    - ``subtitles`` and ``notes``: per order, the subtitle and the text of the second annotation.
    - ``pixel_ticks``: per order, the pixel axis ticks from :func:`get_pixel_axis_ticks`.
    - ``visible``: per order, the indices of the traces shown for that order.
    - ``layouts``: per order, extra layout settings applied with that order, such as a y-range.
    - ``full_visible`` and ``full_legend``: the indices of the traces shown, and of those with a
      legend entry, in the full bandpass view.
    - ``full_subtitle`` and ``full_layout``: the subtitle and the extra layout settings of the full
      bandpass view.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        The figure, changed in place.
    fiber_meta : list of dict
        The fibers, as described above.
    wave_decimals : int
        The number of decimals of the mean wavelengths on the slider.
    reset_axes : dict
        The layout settings that zoom out the axes, applied with every order and in full bandpass.
    pixel_axis_matches : str
        The wavelength axis the pixel axis shares its range with (``'x'``, or ``'x2'`` when the
        panels share their wavelength axis).
    """
    # Plotly only draws an axis that has a trace, so the pixel axis gets an empty one (last)
    fig.add_trace(go.Scatter(x=[], y=[], xaxis="x3", yaxis="y", showlegend=False, hoverinfo="skip"))
    n_traces = len(fig.data)
    order_legend = [trace.showlegend is not False for trace in fig.data]

    def make_visibility(f_idx, o_idx):
        vis = [False] * n_traces
        for i in fiber_meta[f_idx]["visible"][o_idx]:
            vis[i] = True
        vis[-1] = True  # pixel axis placeholder
        return vis

    # Layout settings that return to the single-order view (from full bandpass or a zoom)
    VIEW_MENU = 0  # index of the Order / Full bandpass buttons in layout.updatemenus
    ORDER_AXES = {"xaxis3.visible": True, **reset_axes}
    # The fiber buttons leave the toggle alone, so the script can keep full bandpass on
    ORDER_VIEW = {f"updatemenus[{VIEW_MENU}].active": 0, **ORDER_AXES}

    def make_order_layout(meta, o_idx):
        return {
            "title.text": meta["title"],
            "title.subtitle.text": meta["subtitles"][o_idx],
            "annotations[0].text": meta["summary"],
            "annotations[1].text": meta["notes"][o_idx],
            "xaxis3.tickvals": meta["pixel_ticks"][o_idx][0],
            "xaxis3.ticktext": meta["pixel_ticks"][o_idx][1],
            **meta["layouts"][o_idx],
        }

    # Order slider steps for one fiber, labeled "<order> (<mean wavelength> µm)". The script in
    # ORDER_PREVIEW_SCRIPT parses this label to draw the order above and the wavelength below each tick.
    def build_order_slider_steps(f_idx):
        meta = fiber_meta[f_idx]
        return [
            dict(
                method="update",
                label=f"{order} ({meta['mean_waves'][o_idx]:.{wave_decimals}f} µm)",
                args=[
                    {"visible": make_visibility(f_idx, o_idx), "showlegend": order_legend},
                    {**make_order_layout(meta, o_idx), **ORDER_VIEW},
                ],
            )
            for o_idx, order in enumerate(meta["orders"])
        ]

    SLIDER_PAD_TOP_PX = 60  # space between the x-axis title and the slider
    PIXEL_AXIS_PX = 56  # height of the pixel axis (ticks and title) above the top panel
    SUBTITLE_PX = 26  # the subtitle hangs this far below the title's anchor

    # Fiber dropdown (only with more than one fiber): shows the fiber's first order and
    # rebuilds the order slider for that fiber
    fiber_buttons = [
        dict(
            label=f"Fiber {meta['fiber']}",
            method="update",
            args=[
                {"visible": make_visibility(f_idx, 0), "showlegend": order_legend},
                {
                    **make_order_layout(meta, 0),
                    **ORDER_AXES,
                    "sliders[0].steps": build_order_slider_steps(f_idx),
                    "sliders[0].active": 0,
                },
            ],
        )
        for f_idx, meta in enumerate(fiber_meta)
    ]
    # The Order / Full bandpass toggle sits left of the order slider, level with its rail. Its
    # width (px) is its rendered width plus a 30 px gap; the slider's left pad makes room for it.
    # The fiber dropdown (only with more than one fiber) sits above the top right of the plot, so
    # the slider row is the same for any number of fibers.
    MENU_PAD_TOP_PX = SLIDER_PAD_TOP_PX + 38  # puts the toggle level with the slider rail
    view_menu_width = 194
    fiber_menu = (
        [
            dict(
                name="fiber",
                buttons=fiber_buttons,
                direction="down",
                showactive=True,
                x=1,
                xanchor="right",
                y=1,
                yanchor="bottom",
                pad=dict(b=PIXEL_AXIS_PX + SUBTITLE_PX),
                bgcolor="#f0f0f0",
                bordercolor="#cccccc",
            ),
        ]
        if len(fiber_meta) > 1
        else []
    )
    # method='skip': the preview script does the switching (see ORDER_PREVIEW_SCRIPT)
    view_menu = dict(
        name="view",
        type="buttons",
        direction="right",
        showactive=True,
        active=0,
        buttons=[
            dict(label="Order", method="skip", args=[None]),
            dict(label="Full bandpass", method="skip", args=[None]),
        ],
        x=0,
        xanchor="left",
        y=0,
        yanchor="top",
        pad=dict(t=MENU_PAD_TOP_PX),
        bgcolor="#f0f0f0",
        bordercolor="#cccccc",
    )
    updatemenus = [view_menu] + fiber_menu  # view_menu at index VIEW_MENU

    meta0 = fiber_meta[0]
    fig.update_layout(
        # The title sits above the pixel axis, both anchored to the top of the top panel. The top
        # margin is fixed: with title.automargin, Plotly draws the traces before the margin grows,
        # so they end up offset from their axes.
        title=dict(
            text=meta0["title"],
            subtitle=dict(text=meta0["subtitles"][0], font=dict(size=14)),
            xref="paper",
            x=0,
            xanchor="left",
            yref="paper",
            y=1,
            yanchor="bottom",
            pad=dict(b=PIXEL_AXIS_PX + SUBTITLE_PX),
            automargin=False,
        ),
        # The right margin holds the legend. It is fixed, so the plot and the slider have the same
        # width in every preview, whatever the legend entries are.
        margin=dict(t=PIXEL_AXIS_PX + SUBTITLE_PX + 50, r=160),
        # The fiber's summary [0] and the shown order's note [1], right of the title. The title
        # starts at the plot's left edge and is ~170 px wide in the bold font.
        annotations=[
            dict(
                text=text,
                xref="paper",
                yref="paper",
                x=0,
                xanchor="left",
                xshift=200,
                y=1,
                yanchor="bottom",
                yshift=yshift,
                showarrow=False,
                font=dict(size=16),
            )
            for text, yshift in [
                (meta0["summary"], PIXEL_AXIS_PX + SUBTITLE_PX),
                (meta0["notes"][0], PIXEL_AXIS_PX),
            ]
        ],
        # Pixel axis (0-indexed) on top of the top panel. It shares the wavelength axis's range,
        # and its ticks sit at the wavelengths of round pixel numbers of the shown order.
        xaxis3=dict(
            matches=pixel_axis_matches,
            overlaying="x",
            anchor="y",
            side="top",
            showgrid=False,
            tickmode="array",
            tickvals=meta0["pixel_ticks"][0][0],
            ticktext=meta0["pixel_ticks"][0][1],
            title=dict(text="Pixel", standoff=4),
        ),
        updatemenus=updatemenus,
        # What the full bandpass view in ORDER_PREVIEW_SCRIPT shows
        meta=dict(
            reset_axes=reset_axes,
            fibers=[
                dict(
                    title=meta["title"],
                    summary=meta["summary"],
                    full_subtitle=meta["full_subtitle"],
                    full_visible=meta["full_visible"],
                    full_legend=meta["full_legend"],
                    full_layout=meta["full_layout"],
                )
                for meta in fiber_meta
            ],
        ),
        sliders=[
            dict(
                active=0,
                # The offset leaves room for the order numbers drawn above the rail
                currentvalue=dict(
                    prefix="Order: ",
                    offset=26,
                    font=dict(size=14, color="#000000", weight="bold"),
                ),
                # Plotly's own tick labels are hidden; ORDER_PREVIEW_SCRIPT draws the order and wavelength
                font=dict(color="rgba(0,0,0,0)"),
                # Same length for every tick (Plotly shortens ticks it doesn't label)
                ticklen=7,
                minorticklen=7,
                pad=dict(t=SLIDER_PAD_TOP_PX, b=25, l=view_menu_width),
                steps=build_order_slider_steps(0),
            ),
        ],
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        # Bold for all Plotly text (title, legend, axis titles, tick labels, slider, dropdown)
        font=dict(family=FONT_FAMILY, color="#000000", weight="bold"),
        legend=dict(bgcolor="#ffffff"),
        height=750,
    )


def write_order_preview(primitive, fig, base_path):
    """
    Saves the preview as HTML next to ``base_path`` if ``primitive.save_preview``, shows it if
    ``primitive.show_preview``, and stores ``dict(html, fig)`` in ``primitive._output['preview']``.

    Parameters
    ----------
    primitive : BasePrimitive
        The primitive whose fit the preview shows.
    fig : plotly.graph_objects.Figure
        The figure from :func:`add_order_controls`.
    base_path : str
        The path of the primitive's output FITS file; the preview ends in ``_preview.html`` in
        place of ``.fits``.
    """
    output_path_html = base_path.replace(".fits", "_preview.html")

    if primitive.save_preview:
        fig.write_html(
            output_path_html,
            include_plotlyjs="cdn",
            include_mathjax=MATHJAX_URL,
            post_script=ORDER_PREVIEW_SCRIPT,
        )

    if primitive.show_preview:
        show_figure(fig, post_script=ORDER_PREVIEW_SCRIPT)

    primitive._output["preview"] = {
        "html": output_path_html,
        "fig": fig,
    }


def get_pixel_axis_ticks(wave_row, target_nticks=8):
    """
    Returns the ticks of the pixel axis for one order: round pixel numbers (0-indexed) about
    ``Ncols / target_nticks`` apart, as ``(tickvals, ticktext)``, with ``tickvals`` the order's
    wavelengths at those pixels. Pixels with a non-finite wavelength are left out.
    """
    wave_row = np.asarray(wave_row, dtype=float)
    Ncols = wave_row.size
    raw = max(Ncols / target_nticks, 1)
    mag = 10 ** np.floor(np.log10(raw))
    step = int(min((m * mag for m in (1, 2, 5, 10)), key=lambda st: abs(st - raw)))
    pixels = np.arange(0, Ncols, step)
    pixels = pixels[np.isfinite(wave_row[pixels])]
    return wave_row[pixels].tolist(), [str(p) for p in pixels]


def get_order_wavelength_decimals(orders_all, mean_waves_all, frac=0.1, default=3):
    """
    Returns the number of decimals (in microns) that resolve ``frac`` of the smallest wavelength
    step between adjacent echelle orders.

    ``orders_all`` and ``mean_waves_all`` hold, per fiber, the order numbers and their mean
    wavelengths. The step between two listed orders is divided by their order-number difference,
    so subsampled orders give the per-order step. Returns ``default`` when there are fewer than two
    orders with a finite mean wavelength.
    """
    steps = []
    for orders, mean_waves in zip(orders_all, mean_waves_all):
        orders = np.asarray(orders, dtype=float)
        mean_waves = np.asarray(mean_waves, dtype=float)
        good = np.isfinite(mean_waves)
        isort = np.argsort(orders[good])
        dm = np.abs(np.diff(orders[good][isort]))
        dw = np.abs(np.diff(mean_waves[good][isort]))
        ok = (dm > 0) & (dw > 0)
        steps.extend(dw[ok] / dm[ok])
    if len(steps) == 0:
        return default
    return max(0, int(np.ceil(-np.log10(frac * np.min(steps)))))
