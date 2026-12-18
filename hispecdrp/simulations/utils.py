"""Generic utilities for the HISPEC simulations."""

import astropy.units as u
from astropy.units import Quantity
import numpy as np
import scipy.constants

from ..datamodels import hispec_config
from ..primitives.utils.phoenix import get_phoenix_spectrum


# Template flux density unit.
_FLUX_UNIT = u.erg / u.s / u.cm**2 / u.AA

# The sources a simulated fiber can hold: the star and the sky come through the telescope, the
# etalon, the LFC and the hollow cathode lamp (HCL) from the calibration unit.
FIBER_SOURCES = ("star", "sky", "etalon", "lfc", "hcl")

# Wavelength range the template is kept over while it is scaled to a 2MASS magnitude (J, H and K).
_TEMPLATE_WL_MIN = 0.8 * u.micron
_TEMPLATE_WL_MAX = 3.0 * u.micron


def _get_telescope_primary_diameter() -> Quantity:
    """Returns the telescope primary diameter from the HISPEC config."""
    return hispec_config.HISPECConfig.telescope_primary_diameter


DEFAULT_MJD_START = 60577.0


def _resolve_simulation_mjd_start(mjd_start: float | None) -> float:
    """Return the MJD of the first ramp read (fixed default when ``mjd_start`` is unset)."""
    if mjd_start is not None:
        return float(mjd_start)
    return float(DEFAULT_MJD_START)


def _make_sim_meta(spectrograph: str, meta: dict | None) -> dict:
    """
    Returns the metadata of a simulated exposure of the given spectrograph, with the user's
    ``meta`` on top.

    The basics are the spectrograph, instrument, exposure type, order range of the spectrograph
    and a fixed default ``mjd_start``. Any key of ``meta`` replaces them. When ``meta`` has a
    ``target_gaia_id``, the Gaia and 2MASS target fields (``target_*``) are filled from the
    catalogs, as a model does when it is created, and only those fields are copied back.
    """
    from .. import datamodels

    all_orders = hispec_config.HISPECConfig.get_order_list(spectrograph)
    out = {
        "spectrograph": spectrograph,
        "instrument_name": "HISPEC",
        "exposure_type": "SPEC",
        "order_start": all_orders[0],
        "order_end": all_orders[-1],
        "mjd_start": float(DEFAULT_MJD_START),
    }
    if meta is not None:
        out.update(meta)
    if out.get("target_gaia_id") is not None:
        meta_model = datamodels.L0Model(meta=out)
        for field in meta_model.meta.fields:
            if field.startswith("target_") and meta_model.meta[field] is not None:
                out[field] = meta_model.meta[field]
    return out


def _get_sim_berv(meta: dict, mjd_mid: float) -> float:
    """
    Returns the barycentric velocity (BERV) of a simulated exposure in m/s.

    It is ``meta['target_barycentric_velocity']`` when that is set. Otherwise, for a target with
    Gaia coordinates (``target_gaia_ra`` and ``target_gaia_dec``), it is the barycorrpy BERV at
    ``mjd_mid`` from the telescope in ``meta['telescope']`` (Keck-II by default), computed the same
    way as the barycenter correction primitive does. Otherwise it is 0.
    """
    from ..primitives.barycenter_correction.barycenter_corr import (
        BarycorrpyStarData,
        calc_barycenter_corrections,
    )

    if meta.get("target_barycentric_velocity") is not None:
        return float(meta["target_barycentric_velocity"])
    if meta.get("target_gaia_ra") is None or meta.get("target_gaia_dec") is None:
        return 0.0
    # The same defaults as get_barycorrpy_star_data.
    star = BarycorrpyStarData(
        ra=meta["target_gaia_ra"],
        dec=meta["target_gaia_dec"],
        epoch=meta.get("target_gaia_epoch") or 2016.5,
        pm_ra=meta.get("target_gaia_rapm") or 0.0,
        pm_dec=meta.get("target_gaia_decpm") or 0.0,
        px=meta.get("target_gaia_px") or 0.0,
        rvsys=(meta.get("target_gaia_rvsys") or 0.0) * 1000,
    )
    _, berv = calc_barycenter_corrections(
        mjd_mid,
        star,
        observatory=meta.get("telescope", "Keck-II"),
    )
    return float(np.ravel(berv)[0])


def _load_template(template) -> tuple[Quantity, Quantity]:
    """
    Loads the stellar template and returns its wavelength and flux density, sorted by wavelength.

    The template can be a dict of PHOENIX parameters or a ``(wave, flux)`` tuple of Quantities. The
    wavelength is returned in microns and the flux in erg/s/cm²/Å, over 0.8 to 3 microns.
    """
    if isinstance(template, dict):
        wave, flux = get_phoenix_spectrum(template)
    elif isinstance(template, tuple) and len(template) == 2:
        wave, flux = template
        if not isinstance(wave, Quantity) or not isinstance(flux, Quantity):
            raise TypeError("A (wave, flux) template must be two astropy Quantities.")
    else:
        raise TypeError(
            f"Unsupported template {type(template).__name__}; expected a PHOENIX dict or (wave, flux).",
        )
    wave = wave.to(u.micron)
    flux = flux.to(_FLUX_UNIT, equivalencies=u.spectral_density(wave))
    order = np.argsort(wave)
    wave, flux = wave[order], flux[order]
    keep = (wave >= _TEMPLATE_WL_MIN) & (wave <= _TEMPLATE_WL_MAX)
    return wave[keep], flux[keep]


def _get_fiber_sources(fibers: dict | None) -> dict[int, list[str]]:
    """
    Returns the sources of each simulated fiber as a list, keyed by fiber number.

    ``fibers`` maps a fiber number to one source or a list of sources, each one of
    :data:`FIBER_SOURCES`. None means the star alone in fiber 1.
    """
    if fibers is None:
        fibers = {1: "star"}
    if len(fibers) == 0:
        raise ValueError("Give at least one fiber and its sources in fibers.")
    fiber_sources = {}
    for fiber, sources in fibers.items():
        if fiber not in range(1, hispec_config.HISPECConfig.num_fibers + 1):
            raise ValueError(
                f"Fiber {fiber} is not a HISPEC fiber (1 to {hispec_config.HISPECConfig.num_fibers}).",
            )
        if isinstance(sources, str):
            sources = [sources]
        unknown = sorted(set(sources) - set(FIBER_SOURCES))
        if unknown:
            raise ValueError(
                f"Unknown sources {unknown} for fiber {fiber}; the sources are {list(FIBER_SOURCES)}.",
            )
        fiber_sources[fiber] = list(sources)
    return fiber_sources


def _get_object_fiber_labels(
    fiber_sources: dict[int, list[str]],
    spectrograph: str,
) -> dict[int, str]:
    """
    Returns the ``object_fiber`` label of every HISPEC fiber, keyed by fiber number.

    A fiber that holds the star is 'SCIENCE'. Any other fiber takes the label of its first source:
    'SKY', 'ETALON-B' or 'ETALON-R', 'LFC-B' or 'LFC-R', or 'HCL'. A fiber with no source is
    'BLOCKED'.
    """
    labels = {
        "sky": "SKY",
        "etalon": f"ETALON-{spectrograph[0]}",
        "lfc": f"LFC-{spectrograph[0]}",
        "hcl": "HCL",
    }
    object_fibers = {}
    for fiber in range(1, hispec_config.HISPECConfig.num_fibers + 1):
        sources = fiber_sources.get(fiber, [])
        if len(sources) == 0:
            object_fibers[fiber] = "BLOCKED"
        elif "star" in sources:
            object_fibers[fiber] = "SCIENCE"
        else:
            object_fibers[fiber] = labels[sources[0]]
    return object_fibers


def _get_line_list(
    source: str,
    spectrograph: str,
    wave_min: float,
    wave_max: float,
) -> tuple[Quantity, Quantity]:
    """
    Returns the line wavelengths in microns and the rate of each line of the LFC or the HCL,
    from ``wave_min`` to ``wave_max`` in microns.

    The LFC modes come from :func:`~hispecdrp.primitives.line_fitting.fit_lfc_lines_primitive.gen_lfc_modes`
    with the spectrograph's ``HISPECConfig.lfc_params``, at 1 erg/s per mode. The HCL lines are the
    vacuum wavelengths of ``HCL_lines_nir.txt`` with their relative photon fluxes in ph/s. These
    are the lines and rates of :func:`~hispecdrp.simulations.simulate_cals.make_lfc_L0` and
    :func:`~hispecdrp.simulations.simulate_cals.make_hcl_L0`.
    """
    from ..primitives.line_fitting.fit_hcl_lines_primitive import (
        HCL_LINELIST_FILENAME,
        _read_linelist,
    )
    from ..primitives.line_fitting.fit_lfc_lines_primitive import gen_lfc_modes
    from ..utils.resources import get_resource_path

    if source == "lfc":
        lfc_params = hispec_config.HISPECConfig.lfc_params[f"LFC-{spectrograph[0]}"]
        wave, _, _ = gen_lfc_modes(
            nu0=lfc_params["nu0"],
            delta_nu=lfc_params["delta_nu"],
            wave_min=wave_min,
            wave_max=wave_max,
        )
        wave = np.sort(wave)
        return wave * u.micron, np.ones(wave.size) * u.erg / u.s
    if source == "hcl":
        linelist_path = get_resource_path(HCL_LINELIST_FILENAME)
        wave, flux = _read_linelist(linelist_path)
        keep = (wave >= wave_min) & (wave <= wave_max)
        order = np.argsort(wave[keep])
        return wave[keep][order] * u.micron, flux[keep][order] * u.ph / u.s
    raise ValueError(f"{source!r} is not a line source; the line sources are 'lfc' and 'hcl'.")


def _get_etalon_params(spectrograph: str) -> tuple[float, float]:
    """
    Returns the free spectral range in GHz and the finesse of the spectrograph's etalon.

    The FSR is c / (2 L), with the cavity length L from ``HISPECConfig.etalon_params``.
    """
    params = hispec_config.HISPECConfig.etalon_params[spectrograph]
    fsr = scipy.constants.c / (2 * params["cavity_length"]) / 1e9
    return fsr, params["finesse"]
