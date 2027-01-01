import logging

from astropy.table import Table

from ... import datamodels
from ..base_primitive import BasePrimitive
from .barycenter_corr import (
    calc_barycenter_corrections,
    calc_solar_barycenter_corrections,
    get_barycorrpy_star_data,
)


logger = logging.getLogger(__name__)

__all__ = [
    "BarycenterCorrectionPrimitive",
]


class BarycenterCorrectionPrimitive(BasePrimitive):
    """
    Primitive to calculate the barycenter correction for the input data.

    The correction is one value for the whole exposure, computed at its mid-point
    ``meta.mjd_mid`` (MJD, UTC). The per-pixel ``mid_time_fib*`` arrays are not used.

    When ``meta.target_barycentric_velocity`` is already set (for example by the simulators
    or by the user), that BERV is kept and ``barycorrpy`` is skipped.

    The result is written to a ``barycorr_fib*`` table for each fiber in ``do_fibers``, by default
    the fibers whose ``meta.object_fiber<N>`` is ``"SCIENCE"``, and to ``meta.target_barycentric_velocity`` (m/s), which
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
    do_fibers : list or None, optional
        The fibers that get a ``barycorr_fib*`` table. If None, they are the fibers whose
        ``meta.object_fiber<N>`` is ``"SCIENCE"`` (see :meth:`get_do_traces`). Default is None.

    Returns
    -------
    output
        The data model with per-fiber ``barycorr_fib*`` tables and
        ``meta.target_barycentric_velocity``.
    """

    PARAMETERS = {
        "suffix": "barycorr",
        "solar": None,
        "do_fibers": None,
    }

    def _perform(self):

        # Load the input model
        input_model = datamodels.open(self.dataset)
        output_model = self.get_output_model(input_model)

        # Exposure mid-point (MJD, UTC)
        mjd_mid = input_model.meta.mjd_mid
        if mjd_mid is None:
            raise ValueError(
                "meta.mjd_mid is not set; the barycenter correction needs the exposure mid-point.",
            )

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
            mbjds, vel_bcs = calc_solar_barycenter_corrections(
                mjd_mid,
                observatory=input_model.meta.telescope,
            )
            mbjd, vel_bc = mbjds[0], vel_bcs[0]
        else:
            logger.info("Calculating barycenter correction...")
            star_data = get_barycorrpy_star_data(input_model)
            mbjds, vel_bcs = calc_barycenter_corrections(
                mjd_mid,
                star_data,
                observatory=input_model.meta.telescope,
            )
            mbjd, vel_bc = mbjds[0], vel_bcs[0]

        # The same table for every fiber processed
        do_fibers, _ = self.get_do_traces(input_model, do_fibers=self.do_fibers)
        if len(do_fibers) == 0:
            logger.warning(
                "No fiber is marked SCIENCE in meta.object_fiber<N>; no barycorr_fib* table is written.",
            )
        for fiber in do_fibers:
            bc_table = Table(
                {
                    "MJDUTC": [mjd_mid],
                    "MBJD": [mbjd],
                    "BERV": [vel_bc],
                },
            )
            setattr(output_model, f"barycorr_fib{fiber}", bc_table)

        # One barycentric velocity for the exposure, read by the stellar RV primitive.
        output_model.meta.target_barycentric_velocity = vel_bc

        # Output
        return dict(output=output_model)

    @staticmethod
    def get_do_traces(
        input_model: datamodels.DataModel,
        do_fibers: list | None = None,
        do_orders: list[int] | None = None,
    ) -> tuple[list, list[int]]:
        """
        Returns the fibers that get a ``barycorr_fib*`` table, and the echelle orders of ``input_model``.

        The fibers are ``do_fibers`` when that is given, and otherwise every fiber whose
        ``meta.object_fiber<N>`` is ``"SCIENCE"``. The list is empty when no fiber is marked
        ``"SCIENCE"``. The orders are ``do_orders`` when that is given, and otherwise all the
        orders of ``input_model``.
        """
        if do_fibers is None:
            do_fibers = []
            for fiber in input_model.fibers:
                obj = getattr(input_model.meta, f"object_fiber{fiber}", None)
                if isinstance(obj, str) and obj.lower() == "science":
                    do_fibers.append(fiber)

        if do_orders is None:
            do_orders = input_model.orders

        return do_fibers, do_orders
