import logging

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ... import datamodels
from ...calibrations import LSFSelector
from ...datamodels.dqflags import DQ_FLAGS
from ...utils.plotly_utils import FONT_FAMILY
from ..base_primitive import BasePrimitive
from ..utils.convolve import make_fine_uniform_grid
from .telluric_models import get_telluric_transmission


logger = logging.getLogger(__name__)

__all__ = ["TelluricCorrectionPrimitive"]

TELLURIC = DQ_FLAGS["TELLURIC"]


class TelluricCorrectionPrimitive(BasePrimitive):
    """
    Divides the spectrum of the science fiber by a model of the telluric transmission.

    The model is the Maunakea transmission of
    :func:`~hispecdrp.primitives.telluric_correction.telluric_models.get_telluric_transmission`
    at the mean of ``meta.airmass_start`` and ``meta.airmass_end``. For each order, it is
    interpolated onto a uniform grid finer than the pixels
    (:func:`~hispecdrp.primitives.utils.convolve.make_fine_uniform_grid`), convolved with the
    Gaussian LSF of the science fiber and order, and sampled at the pixel wavelengths. The
    spectrum and its error are divided by the model and the variances by its square. Pixels
    where the model is below ``min_transmission`` are flagged ``TELLURIC``. The model is
    written to ``TEL_FIB<n>`` of the science fiber.

    Parameters
    ----------
    input : str or L1Model or L2Model
        The file path or data model to correct. The ``SPEC_UNCAL`` spectra of an L1 and the
        ``SPEC`` spectra of an L2 are corrected, and the result is an L2 in both cases.
    suffix : str or None, optional
        The suffix to append to the output filename. Default is ``'tell'``.
    do_orders : list of int or None, optional
        The orders to correct. If None, all orders are corrected. The other orders are copied
        unchanged, with a model of 1. Default is None.
    sci_fiber : int or None, optional
        The science fiber. If None, it is the fiber whose ``object_fiber`` keyword is
        ``'SCIENCE'``. Default is None.
    min_transmission : float, optional
        The model transmission below which pixels are flagged ``TELLURIC``. Default is 0.5.

    Calibrations
    ------------
    lsf : GaussianLSFModel
        - selector: :class:`~hispecdrp.calibrations.selectors.LSFSelector`

    Returns
    -------
    output : L2Model
        The telluric-corrected model.
    """

    PARAMETERS = {
        "suffix": "tell",
        "do_orders": None,
        "sci_fiber": None,
        "min_transmission": 0.5,
    }

    CALIBRATIONS = {
        "lsf": {
            "selector": LSFSelector,
            "selector_kwargs": {},
        },
    }

    def _perform(self):

        input_model = datamodels.open(self.dataset)
        output_model = self.get_output_model(input_model)

        lsf, _ = self.get_calibration(input_model, "lsf")
        lsf_model = datamodels.open(lsf)

        _, do_orders = self.get_do_traces(input_model, [1, 2, 3], self.do_orders)
        order_vec = input_model.make_order_vec()
        fiber = self._get_sci_fiber(input_model)

        # The spectra to correct
        if isinstance(input_model, datamodels.L1Model):
            prefix = "spec_uncal"
        else:
            prefix = "spec"
        spec = getattr(input_model, f"{prefix}_fib{fiber}")
        spec_err = getattr(input_model, f"{prefix}_err_fib{fiber}")
        var_poisson = getattr(input_model, f"{prefix}_var_poisson_fib{fiber}")
        var_rnoise = getattr(input_model, f"{prefix}_var_rnoise_fib{fiber}")
        dq = getattr(input_model, f"{prefix}_dq_fib{fiber}")
        wave = getattr(input_model, f"wave_fib{fiber}")

        # The telluric model of each order, convolved with the LSF and sampled at the pixels
        airmass = np.mean([input_model.meta.airmass_start, input_model.meta.airmass_end])
        tel_wave, tel_trans = get_telluric_transmission(airmass)
        tel = np.ones(spec.shape, dtype=np.float64)
        for i, order in enumerate(order_vec):
            if order not in do_orders:
                continue
            w_pix = wave[i]
            w_fine = make_fine_uniform_grid(w_pix)
            tel_fine = np.interp(w_fine, tel_wave, tel_trans)
            tel_fine = lsf_model.convolve_spectrum(w_fine, tel_fine, fiber=fiber, order=order)
            tel[i] = np.interp(w_pix, w_fine, tel_fine)

        dq_out = dq.copy()
        dq_out[tel < self.min_transmission] |= TELLURIC

        setattr(output_model, f"spec_fib{fiber}", (spec / tel).astype(np.float32))
        setattr(output_model, f"spec_err_fib{fiber}", (spec_err / tel).astype(np.float32))
        setattr(
            output_model,
            f"spec_var_poisson_fib{fiber}",
            (var_poisson / tel**2).astype(np.float32),
        )
        setattr(
            output_model,
            f"spec_var_rnoise_fib{fiber}",
            (var_rnoise / tel**2).astype(np.float32),
        )
        setattr(output_model, f"spec_dq_fib{fiber}", dq_out)
        setattr(output_model, f"tel_fib{fiber}", tel.astype(np.float32))

        return dict(output=output_model)

    def get_output_model(self, input_model, **kwargs):
        """
        Returns a new L2 for an L1 input, and the input itself for an L2 input.
        """
        if isinstance(input_model, datamodels.L1Model):
            output_model = "L2Model"
        elif isinstance(input_model, datamodels.L2Model):
            output_model = "input"
        else:
            raise TypeError(
                f"Unsupported input model type: {type(input_model)}. Expected L1Model or L2Model.",
            )
        return super().get_output_model(
            input_model,
            output_model=output_model,
            include_data=True,
            **kwargs,
        )

    def _get_sci_fiber(self, model):
        """
        Returns the science fiber: ``sci_fiber`` if it is set, and otherwise the fiber whose
        ``object_fiber`` keyword is ``'SCIENCE'``.
        """
        if self.sci_fiber is not None:
            return self.sci_fiber
        for fiber in range(1, model.num_fibers + 1):
            if model.meta.get(f"object_fiber{fiber}", "").upper() == "SCIENCE":
                return fiber
        raise ValueError(
            "No fiber is labeled SCIENCE in the object_fiber keywords; set sci_fiber to choose one.",
        )

    def _create_preview(self):
        """
        Builds an HTML preview with an order slider. The top panel shows the science spectrum
        before and after the correction, and the bottom panel shows the telluric model.
        """
        model = self._output["output"]
        fiber = self._get_sci_fiber(model)
        order_vec = model.make_order_vec()
        wave = getattr(model, f"wave_fib{fiber}")
        spec = getattr(model, f"spec_fib{fiber}")
        tel = getattr(model, f"tel_fib{fiber}")

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            row_heights=[0.65, 0.35],
            vertical_spacing=0.06,
        )
        for i in range(len(order_vec)):
            visible = i == 0
            fig.add_trace(
                go.Scatter(
                    x=wave[i],
                    y=spec[i] * tel[i],
                    mode="lines",
                    name="Before correction",
                    line=dict(color="lightslategray", width=1.2),
                    visible=visible,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=wave[i],
                    y=spec[i],
                    mode="lines",
                    name="Corrected",
                    line=dict(color="royalblue", width=1.5),
                    visible=visible,
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=wave[i],
                    y=tel[i],
                    mode="lines",
                    name="Telluric model",
                    line=dict(color="seagreen", width=1.5),
                    visible=visible,
                ),
                row=2,
                col=1,
            )

        steps = []
        for i, order in enumerate(order_vec):
            visible = [False] * len(fig.data)
            visible[3 * i] = True
            visible[3 * i + 1] = True
            visible[3 * i + 2] = True
            steps.append(dict(method="update", label=str(order), args=[{"visible": visible}]))

        fig.update_layout(
            title=f"Telluric correction of fiber {fiber}",
            sliders=[
                dict(active=0, currentvalue=dict(prefix="Order: "), pad=dict(t=50), steps=steps),
            ],
            font=dict(family=FONT_FAMILY, color="#000000"),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            height=700,
        )
        fig.update_xaxes(title_text="Wavelength (µm)", row=2, col=1)
        fig.update_yaxes(title_text="Flux", row=1, col=1)
        fig.update_yaxes(title_text="Transmission", row=2, col=1)

        output_path = model._generate_output_path(output_dir=self.output_dir, suffix=self.suffix)
        output_path_html = output_path.replace(".fits", "_preview.html")
        if self.save_preview:
            fig.write_html(output_path_html, include_plotlyjs="cdn")
        if self.show_preview:
            fig.show()
        self._output["preview"] = {"html": output_path_html, "fig": fig}
