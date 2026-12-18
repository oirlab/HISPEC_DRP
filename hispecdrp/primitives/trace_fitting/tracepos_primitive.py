from collections.abc import Sequence
import logging

import numpy as np
import scipy.signal

from ... import datamodels
from ..base_primitive import BasePrimitive
from ..utils.array_utils import median_filter_2d, nanmedian_axis0_ignore_empty_columns
from .trace_fit_preview import create_tracepos_preview
from .trace_fitting_gauss import walk_trace_gauss


logger = logging.getLogger(__name__)

__all__ = ["TracePositionPrimitive"]


class TracePositionPrimitive(BasePrimitive):
    """
    Calculate the trace positions for each fiber/order.

    Parameters
    ----------
    input : DataModel, str, Sequence[DataModel or str], or dict
        Input data. Can be a single DataModel or filename, a sequence of DataModels or filenames, or a dict mapping fiber numbers to DataModels or filenames.
    deg_pos : int
        Degree of polynomial to fit for trace position as a function of pixel.
    window_size : int
        Size of the window (in pixels) of the Gaussian fit to each row, which gives the trace center and FWHM.
    xdisp_range : tuple or dict
        Range in the cross dispersion direction (in pixels) to restrict trace finding for the central slice.
        Can be a single tuple for all fibers or a dict mapping fiber numbers to tuples.
    disp_range : tuple or dict
        Range in the dispersion direction (in pixels) to restrict trace finding.
        Can be a single tuple for all fibers or a dict mapping fiber numbers to tuples.
    prominence_factor : float
        Initial peak-finding threshold as a fraction of the maximum cross-dispersion
        profile value (default 0.05). Lower values recover fainter echelle orders on
        high dynamic-range fiber flats.
    min_flux_frac : float
        Per-order signal floor for the trace walker (default 0.05). Rows whose windowed
        flux falls below this fraction of the order's peak windowed flux are dropped from
        the polynomial fit, so faint blaze ends and partially illuminated orders cannot
        pull the trace into unphysical curves.

    Returns
    -------
    output : TracePosModel
        Output model with, for each fiber and order, the measured trace positions (``POS_MEAS``)
        and FWHMs (``FWHM``) at every pixel, and the polynomial fit to the positions
        (``COEFF_POS``, evaluated in ``POS``).
    """

    PARAMETERS = {
        "deg_pos": 4,
        "window_size": 8,
        "xdisp_range": None,
        "disp_range": None,
        "prominence_factor": 0.05,
        "min_flux_frac": 0.05,
        "output_model": "TracePosModel",
    }

    def _perform(self):

        # Associate inputs by fiber number
        if isinstance(self.dataset, (datamodels.DataModel, str)):
            self._input_by_fiber = datamodels.group_by_fiber_combination([self.dataset])
        if isinstance(self.dataset, Sequence):
            self._input_by_fiber = datamodels.group_by_fiber_combination(self.dataset)
        elif isinstance(self.dataset, dict):
            self._input_by_fiber = self.dataset
        else:
            raise ValueError(f"Unsupported input type: {type(self.dataset)}")

        first_key = next(iter(self._input_by_fiber))

        # Current keys: ('WHITELIGHT', 'BLOCKED', 'BLOCKED') : file, etc.
        # Want: ('1' : file, '2' : file, '3' : file)
        if not str(first_key).isdigit():
            self._input_by_fiber = {
                str(t.index(next(x for x in t if x.upper() != "BLOCKED")) + 1): v
                for t, v in self._input_by_fiber.items()
            }

        # Prepare output model
        first_model = datamodels.open(list(self._input_by_fiber.values())[0])
        output_model = datamodels.TracePosModel.from_datamodels(
            list(self._input_by_fiber.values()),
            primitive=self,
        )

        # Init trace dict
        trace_results = {}

        # Pixel array pos(xarr), xarr either rows or columns depending on orientation of orders
        ny, nx = first_model.rate.shape
        if first_model.meta.orders_are_vertical:
            pixel_arr = np.arange(ny)
        else:
            pixel_arr = np.arange(nx)

        # Order array
        order_vec = first_model.make_order_vec()
        n_orders = len(order_vec)

        # Loop over fibers and fit traces
        for fiber in self._input_by_fiber.keys():
            # Open input model for this fiber
            input_model = datamodels.open(self._input_by_fiber[fiber])

            # Get xdisp_range, disp_range, and prominence for this fiber.
            xdisp_range = self._get_xdisp_range(input_model)
            disp_range = self.disp_range
            if isinstance(self.prominence_factor, dict):
                prominence_factor = self.prominence_factor[fiber]
            else:
                prominence_factor = self.prominence_factor

            # Transpose if needed
            if input_model.meta.orders_are_vertical:
                _input_rate, _input_dq = input_model.rate, input_model.dq
            else:
                _input_rate, _input_dq = input_model.rate.T, input_model.dq.T

            logger.info(f"Performing trace finding on {input_model} fiber {fiber}")

            # Find trace positions
            r = find_trace_positions(
                data=_input_rate,
                dq=_input_dq,
                disp_range=disp_range,
                xdisp_range=xdisp_range,
                deg_pos=self.deg_pos,
                window_size=self.window_size,
                prominence_factor=prominence_factor,
                min_flux_frac=self.min_flux_frac,
                n_expected_orders=n_orders,
            )

            # Sanity check
            num_orders_found = r["coeffs_pos"].shape[0]
            assert num_orders_found == n_orders, (
                f"Found {num_orders_found} traces, expected {n_orders} for fiber {fiber}"
            )
            logger.info(f"Found {num_orders_found} traces")

            # Store results in output model: the polynomial at every pixel, and the measured
            # Gaussian centers and FWHMs (NaN in the rows not measured or not used in the fit)
            trace_results[fiber] = r
            pos = np.full((n_orders, len(pixel_arr)), np.nan)
            for i in range(num_orders_found):
                pos[i, :] = np.polyval(r["coeffs_pos"][i, :], pixel_arr)
            setattr(output_model, f"COEFF_POS_FIB{fiber}", r["coeffs_pos"])
            setattr(output_model, f"POS_FIB{fiber}", pos)
            setattr(output_model, f"POS_MEAS_FIB{fiber}", r["trace_centroids"])
            setattr(output_model, f"FWHM_FIB{fiber}", r["trace_widths"])

        # Return
        return dict(output=output_model, trace_results=trace_results)

    def _get_xdisp_range(self, input_model: datamodels.DataModel) -> tuple[int, int]:
        return self.xdisp_range or input_model.config.xdisp_range[input_model.meta.spectrograph]

    def _create_preview(self):
        """
        Makes the preview page of the trace positions (:func:`create_tracepos_preview`).
        """
        create_tracepos_preview(self)


def find_trace_positions(
    data: np.ndarray,
    dq: np.ndarray,
    deg_pos: int,
    xdisp_range: tuple = None,
    disp_range: tuple = None,
    fwhm: float = 2.5,
    window_size: int | None = None,
    distance_factor: float = 0.5,
    prominence_factor: float = 0.05,
    min_flux_frac: float = 0.05,
    max_step: float | None = None,
    n_expected_orders: int | None = None,
) -> dict:

    # Initial parameters
    ny, nx = data.shape
    if xdisp_range is None:
        xdisp_range = (16, nx - 16)
    if disp_range is None:
        disp_range = (16, ny - 16)
    if window_size is None:
        window_size = int(np.round(fwhm * 2.5))
    window_size_half = int(np.round(window_size / 2))
    min_distance = max(1, int(fwhm * distance_factor))
    # When the expected order count is known, require detected peaks to be separated by at
    # least a fraction of the mean inter-order spacing. This suppresses spurious split
    # peaks on bright orders (a single order resolving into two adjacent maxima) without
    # merging genuinely distinct orders, which are spaced far wider than this floor.
    if n_expected_orders is not None and n_expected_orders > 0:
        span = max(1, int(xdisp_range[1]) - int(xdisp_range[0]))
        spacing_distance = int(0.35 * span / n_expected_orders)
        min_distance = max(min_distance, spacing_distance)
    # Maximum allowed centroid shift between adjacent rows. Real echelle traces curve by
    # well under a pixel per row, so a tight cap rejects order-hopping and runaway drift
    # into inter-order gaps while still following genuine trace curvature.
    if max_step is None:
        max_step = float(window_size_half)

    # Fix negative values in data
    data = data.copy()
    data[data < 0] = 0

    # Find peaks for center column
    y0 = ny // 2
    ki, kf = max(0, y0 - 3), min(ny, y0 + 3)
    y = nanmedian_axis0_ignore_empty_columns(
        median_filter_2d(data[ki : kf + 1, :], dq[ki : kf + 1, :], window_size=(3, 3)),
    )
    y = y[xdisp_range[0] : xdisp_range[1] + 1]
    # Interpolate over NaNs (masked / flagged pixels) before peak finding: scipy.signal
    # find_peaks silently drops nearly all peaks when NaNs are present because comparisons
    # against NaN are False, so a handful of scattered bad pixels can collapse the detected
    # order count. Linear interpolation across finite samples preserves the order profile.
    finite = np.isfinite(y)
    if finite.any() and not finite.all():
        idx = np.arange(y.size)
        y = np.interp(idx, idx[finite], y[finite])
    y_max = np.nanmax(y) if np.any(np.isfinite(y)) else 0.0
    min_prominence = y_max * prominence_factor
    peaks0, _ = scipy.signal.find_peaks(
        y,
        prominence=min_prominence,
        distance=min_distance,
    )
    peaks0 += xdisp_range[0]
    num_traces = len(peaks0)

    coeffs_pos = np.full((num_traces, deg_pos + 1), np.nan)
    trace_centroids = np.full((num_traces, ny), np.nan)
    trace_widths = np.full((num_traces, ny), np.nan)
    trace_flux = np.full((num_traces, ny), np.nan)

    pixel_arr = np.arange(nx)

    # Replace NaN / non-finite pixels (e.g. dq-flagged) with zero before walking: a single
    # flagged pixel inside the centroid window makes the windowed flux non-finite, which
    # aborts the walk for the whole order. Treating bad pixels as zero signal lets the walk
    # bridge isolated flags while contributing negligibly to the local centroid.
    data_for_walk = np.where(np.isfinite(data), data, 0.0)

    # Walk each trace up/down from initial peak position, fitting a Gaussian to every row
    for i in range(num_traces):
        trace_centroids[i, :], trace_widths[i, :], trace_flux[i, :] = walk_trace_gauss(
            pixel_arr,
            data_for_walk,
            dq,
            y0,
            peaks0[i],
            disp_range,
            window_size_half,
            max_step,
        )
        # Reject low-signal rows: where the windowed flux falls below a fraction of the
        # order's peak windowed flux, the centroid is dominated by noise / inter-order
        # background and must not enter the polynomial fit (otherwise faint blaze ends and
        # partially illuminated orders pull the fit into wild, unphysical curves).
        flux_row = trace_flux[i, :]
        if np.any(np.isfinite(flux_row)):
            peak_flux = np.nanmax(flux_row)
            if np.isfinite(peak_flux) and peak_flux > 0:
                low = ~(flux_row > (min_flux_frac * peak_flux))
                trace_centroids[i, low] = np.nan
                trace_widths[i, low] = np.nan
        good = np.where(np.isfinite(trace_centroids[i, :]))[0]
        if len(good) >= deg_pos + 1:
            coeffs_pos[i, :] = np.polyfit(good, trace_centroids[i, good], deg_pos)
            # breakpoint()
            # plt.plot(good, trace_centroids[i, good], 'o')
            # plt.plot(np.arange(ny), np.polyval(coeffs_pos[i, :], np.arange(ny)))
            # plt.plot(good, trace_centroids[i, good] - np.polyval(coeffs_pos[i, :], good), 'o'); plt.show()
            # plt.show()

    return dict(
        coeffs_pos=coeffs_pos,
        trace_centroids=trace_centroids,
        trace_widths=trace_widths,
        trace_flux=trace_flux,
    )
