"""Generic utilities for the HISPEC simulations."""

from astropy.units import Quantity

from ..datamodels import hispec_config

def _get_telescope_primary_diameter() -> Quantity:
    """Returns the telescope primary diameter from the HISPEC config."""
    return hispec_config.HISPECConfig.telescope_primary_diameter

DEFAULT_MJD_START = 60577.0

def _resolve_simulation_mjd_start(mjd_start: float | None) -> float:
    """Return the MJD of the first ramp read (fixed default when ``mjd_start`` is unset)."""
    if mjd_start is not None:
        return float(mjd_start)
    return float(DEFAULT_MJD_START)