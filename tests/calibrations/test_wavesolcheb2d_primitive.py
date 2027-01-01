"""Tests of ``CalculateChebyshev2DWLSPrimitive`` on the fitted lines of simulated LFC and HCL L1s."""

import numpy as np

from hispecdrp import datamodels
from hispecdrp.primitives.blaze_correction.blaze_correction_primitive import (
    BlazeCorrectionPrimitive,
)
from hispecdrp.primitives.line_fitting.fit_hcl_lines_primitive import FitHCLLinesPrimitive
from hispecdrp.primitives.line_fitting.fit_lfc_lines_primitive import FitLFCLinesPrimitive
from hispecdrp.primitives.wavesol.wavesol_cheb2d_primitive import CalculateChebyshev2DWLSPrimitive
from hispecdrp.simulations.simulate_level1 import simulate_L1


# Limit on the stddev of each order's line residuals about the LFC wavesol (m/s), the RMS limit
# of test_process_lfc_pipeline. Measured on 2026-12-15: 3.7 to 5.8 m/s.
LFC_ORDER_STD_LIMIT = 10.0

# Limits on the stddev of each order's line residuals about the HCL wavesol, and on their median
# over the orders (m/s). Measured on 2026-12-15: 32 to 157 m/s, median 112 m/s.
HCL_ORDER_STD_LIMIT = 200.0
HCL_MEDIAN_ORDER_STD_LIMIT = 150.0


def _get_order_stds(prim, fiber):
    """Returns the stddev in m/s of the residuals of the lines kept in the fit, for each fit order."""
    lines = prim._output["line_data"][fiber]
    kept = lines["status"] == 0
    order_stds = []
    for order in lines["fit_orders"]:
        in_order = kept & (lines["order"] == order)
        order_stds.append(np.std(lines["resid_vel"][in_order]))
    return np.array(order_stds)


def test_wavesol_emissionline_cheb2d_lfc(zemax_cals):
    """Checks that the wavesol fitted to the LFC lines of a simulated BSPEC L1 leaves a residual
    stddev below 10 m/s in every order."""

    # An LFC-only L1 in fiber 2 with a peak SNR of 200, on the Zemax wavesol and LSF, blaze
    # corrected with the fiberflat of the simulation.
    cals = zemax_cals["BSPEC"]
    l1, sim_cals = simulate_L1(
        spectrograph="BSPEC",
        fibers={2: "lfc"},
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        seed=0,
    )
    l2 = BlazeCorrectionPrimitive.call(
        l1,
        fiberflat=sim_cals["fiberflat"],
        do_fibers=[2],
        save_result=False,
    )
    line_fits = FitLFCLinesPrimitive.call(l2, do_fibers=[2], save_result=False)
    wavesol, prim = CalculateChebyshev2DWLSPrimitive.call(
        line_fits,
        do_fibers=[2],
        save_result=False,
        return_instance=True,
    )

    assert isinstance(wavesol, datamodels.LFCWavesolModel)
    order_stds = _get_order_stds(prim, 2)
    assert order_stds.size == 39
    assert np.all(order_stds < LFC_ORDER_STD_LIMIT), f"Order residual stddevs (m/s): {order_stds}"


def test_wavesol_emissionline_cheb2d_hcl(zemax_cals):
    """Checks that the wavesol fitted to the HCL lines of a simulated BSPEC L1 leaves a residual
    stddev below 200 m/s in every order, with a median over the orders below 150 m/s."""

    # An HCL-only L1 in fiber 2 whose brightest pixel has an SNR of 200, on the Zemax wavesol and
    # LSF, blaze corrected with the fiberflat of the simulation.
    cals = zemax_cals["BSPEC"]
    l1, sim_cals = simulate_L1(
        spectrograph="BSPEC",
        fibers={2: "hcl"},
        max_snr=200,
        wavesol=cals["zemax_wavesol"],
        lsf=cals["lsf"],
        seed=0,
    )
    l2 = BlazeCorrectionPrimitive.call(
        l1,
        fiberflat=sim_cals["fiberflat"],
        do_fibers=[2],
        save_result=False,
    )
    line_fits = FitHCLLinesPrimitive.call(l2, do_fibers=[2], save_result=False)
    wavesol, prim = CalculateChebyshev2DWLSPrimitive.call(
        line_fits,
        do_fibers=[2],
        save_result=False,
        return_instance=True,
    )

    assert isinstance(wavesol, datamodels.HCLWavesolModel)
    order_stds = _get_order_stds(prim, 2)
    assert order_stds.size == 39
    assert np.all(order_stds < HCL_ORDER_STD_LIMIT), f"Order residual stddevs (m/s): {order_stds}"
    assert np.median(order_stds) < HCL_MEDIAN_ORDER_STD_LIMIT
