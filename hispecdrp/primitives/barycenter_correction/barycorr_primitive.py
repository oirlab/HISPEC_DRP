from ..base_primitive import BasePrimitive
from ... import datamodels
from .barycenter_corr import calc_barycenter_corrections, calc_solar_barycenter_corrections
from astropy.table import Table

from .barycenter_corr import get_barycorrpy_star_data

import logging
logger = logging.getLogger(__name__)

__all__ = [
    'BarycenterCorrectionPrimitive',
]


class BarycenterCorrectionPrimitive(BasePrimitive):
    """
    Primitive to calculate the barycenter correction for the input data.

    The correction is one value for the whole exposure, computed at its mid-point
    ``meta.mjd_mid`` (MJD, UTC). The per-pixel ``mid_time_fib*`` arrays are not used.

    When ``meta.target_barycentric_velocity`` is already set (for example by the simulators
    or by the user), that BERV is kept and ``barycorrpy`` is skipped.

    The result is written to a ``barycorr_fib*`` table for every fiber, which is the same for
    all fibers, and to ``meta.target_barycentric_velocity`` (m/s), which
    :class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`
    reads when its ``vel_bc`` is unset.

    Parameters
    ----------
    input : str or L1Model or L2Model
        Input file path or data model to process.
    suffix : str or None, optional
        Suffix to append to the output filename. Default is ``'barycorr'``.
    solar : bool or None, optional
        Whether the target is the Sun. If None, the target is the Sun when ``meta.target_name``
        contains "sun" or "solar". Default is None.

    Returns
    -------
    output
        The data model with per-fiber ``barycorr_fib*`` tables and
        ``meta.target_barycentric_velocity``.
    """
    PARAMETERS = {
        'suffix' : 'barycorr',
        'solar' : None,
    }

    def _perform(self):

        # Load the input model
        input_model = datamodels.open(self.dataset)
        output_model = self.get_output_model(input_model)

        # Exposure mid-point (MJD, UTC)
        mjd_mid = input_model.meta.mjd_mid
        if mjd_mid is None:
            raise ValueError("meta.mjd_mid is not set; the barycenter correction needs the exposure mid-point.")

        # Solar RVs?
        if self.solar is None:
            target_name = input_model.meta.target_name or ""
            solar = any(k in target_name.lower() for k in ("sun", "solar"))
        else:
            solar = self.solar

        # A barycentric velocity already in the metadata is used as is.
        preset_berv = input_model.meta.target_barycentric_velocity
        if preset_berv is not None:
            logger.info(
                "Using the BERV already in meta.target_barycentric_velocity = %.6f m/s; skipping barycorrpy.",
                preset_berv,
            )
            mbjd, vel_bc = mjd_mid, preset_berv
        elif solar:
            logger.info("Calculating SOLAR barycenter correction...")
            mbjds, vel_bcs = calc_solar_barycenter_corrections(mjd_mid, observatory=input_model.meta.telescope)
            mbjd, vel_bc = mbjds[0], vel_bcs[0]
        else:
            logger.info("Calculating barycenter correction...")
            star_data = get_barycorrpy_star_data(input_model)
            mbjds, vel_bcs = calc_barycenter_corrections(mjd_mid, star_data, observatory=input_model.meta.telescope)
            mbjd, vel_bc = mbjds[0], vel_bcs[0]

        # Same table for every fiber
        for fiber in range(1, input_model.num_fibers + 1):
            bc_table = Table(
                {
                    'MJDUTC' : [mjd_mid],
                    'MBJD' : [mbjd],
                    'BERV' : [vel_bc],
                }
            )
            setattr(output_model, f'barycorr_fib{fiber}', bc_table)

        # One barycentric velocity for the exposure, read by the stellar RV primitive.
        output_model.meta.target_barycentric_velocity = vel_bc

        # Output
        return dict(output=output_model)
