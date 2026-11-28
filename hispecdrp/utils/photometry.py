"""
2MASS photometry: magnitude systems, filter bandpasses, and scaling spectra to a magnitude.

Notes
-----
- **2MASS filter curves** prefer bundled Cohen/IPAC RSR files under
  ``hispecdrp/data/filters/``; SVO (``SVO_FILTER_URL``) is only tried if those are missing.
- **2MASS magnitudes** are Vega in the catalog; template normalization uses AB, converted
  with the fixed offsets in :data:`TWOMASS_VEGA_TO_AB`.

References
----------
* SVO Filter Profile Service: https://svo2.cab.inta-csic.es/theory/fps3/
"""
from __future__ import annotations

import logging
import os
import urllib.request

import numpy as np

logger = logging.getLogger(__name__)

# SVO Filter Profile Service (https://svo2.cab.inta-csic.es/theory/fps3/)
SVO_FILTER_URL = "https://svo2.cab.inta-csic.es/theory/fps3/getdata.php?format=ascii&id=2MASS/2MASS.{band}"

# Bundled Cohen/IPAC 2MASS RSR curves (same source SVO cites); used offline first.
_DEFAULT_FILTER_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "data", "filters"
)

__all__ = [
    "TWOMASS_VEGA_TO_AB",
    "fetch_svo_2mass_filter",
    "normalize_2mass_band",
    "resolve_twomass_mag_ab",
    "scale_to_2mass_mag",
    "twomass_ab_to_vega",
    "twomass_vega_to_ab",
]

# 2MASS catalog magnitudes are Vega; template normalization uses AB.
# m_AB = m_Vega + offset (Blanton & Roweis 2007).
TWOMASS_VEGA_TO_AB = {"J": 0.910, "H": 1.390, "K": 1.850, "KS": 1.850}


def normalize_2mass_band(band: str) -> str:
    """Return canonical 2MASS band ``'J'``, ``'H'``, or ``'K'`` (``'Ks'`` → ``'K'``)."""
    b = str(band).strip().upper()
    if b == "KS":
        return "K"
    if b not in ("J", "H", "K"):
        raise ValueError("band must be one of 'J', 'H', 'K', or 'Ks'")
    return b


def twomass_vega_to_ab(mag_vega: float, band: str) -> float:
    """Convert a 2MASS Vega magnitude to AB using a fixed per-band offset."""
    b = normalize_2mass_band(band)
    return float(mag_vega) + float(TWOMASS_VEGA_TO_AB[b])


def twomass_ab_to_vega(mag_ab: float, band: str) -> float:
    """Convert a 2MASS AB magnitude to Vega using a fixed per-band offset."""
    b = normalize_2mass_band(band)
    return float(mag_ab) - float(TWOMASS_VEGA_TO_AB[b])


def resolve_twomass_mag_ab(
    *,
    mag_ab: float | None = None,
    mag_vega: float | None = None,
    filter_band: str | None = None,
) -> tuple[float | None, str | None]:
    """
    Resolve optional AB/Vega magnitudes to ``(mag_ab, band)`` for template scaling.

    ``mag_vega`` overrides ``mag_ab`` when both are set. A magnitude requires
    ``filter_band`` (2MASS ``J`` / ``H`` / ``K`` / ``Ks``).
    """
    if mag_vega is not None:
        if filter_band is None:
            raise ValueError("filter_band is required when mag_vega is set")
        band = normalize_2mass_band(filter_band)
        return twomass_vega_to_ab(float(mag_vega), band), band
    if mag_ab is not None:
        if filter_band is None:
            raise ValueError("filter_band is required when mag_ab is set")
        band = normalize_2mass_band(filter_band)
        return float(mag_ab), band
    if filter_band is not None:
        raise ValueError(
            "filter_band was set without mag_ab or mag_vega; "
            "provide a magnitude or set filter_band=None"
        )
    return None, None


def _load_2mass_filter_table(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a 2-column wavelength_Angstrom, transmission table from ``path``."""
    data = np.loadtxt(path, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Unexpected 2MASS filter data shape in {path}")
    return data[:, 0], data[:, 1]


def fetch_svo_2mass_filter(band: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Return a 2MASS filter bandpass (wavelength Å, transmission).

    Prefers the bundled Cohen/IPAC RSR file under ``hispecdrp/data/filters/``.
    If that file is missing, falls back to downloading from the SVO Filter
    Profile Service (:data:`SVO_FILTER_URL`).

    Parameters
    ----------
    band : str
        One of ``'J'``, ``'H'``, or ``'K'`` (case-insensitive).

    Returns
    -------
    wavelength_angstrom : np.ndarray
        Wavelength sample points in Angstrom.
    transmission : np.ndarray
        Dimensionless transmission, same length as ``wavelength_angstrom``.

    Raises
    ------
    ValueError
        If ``band`` is not one of J, H, K, or if the table is not 2-column.
    urllib.error.URLError
        On network failure or timeout (30 s) when the bundled file is absent.

    References
    ----------
    * Cohen et al. 2003, AJ 126, 1090 (2MASS absolute calibration / RSR).
    * Spanish Virtual Observatory Filter Profile Service (FPS3):
      https://svo2.cab.inta-csic.es/theory/fps3/
    """
    band = normalize_2mass_band(band)
    bundled = os.path.join(_DEFAULT_FILTER_DATA_DIR, f"2MASS.{band}.dat")
    if os.path.isfile(bundled):
        return _load_2mass_filter_table(bundled)

    url = SVO_FILTER_URL.format(band=band)
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = np.loadtxt(resp, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Unexpected SVO filter data shape for 2MASS.{band}")
    return data[:, 0], data[:, 1]


def _ab_mag_through_filter(
    wavelength_um: np.ndarray,
    flux_erg_scm2_angstrom: np.ndarray,
    filter_wl_angstrom: np.ndarray,
    filter_transmission: np.ndarray,
) -> float:
    """
    Bandpass AB magnitude from :math:`f_\\nu`-weighted integration.

    Converts :math:`F_\\lambda` to :math:`f_\\nu \\propto \\lambda^2 F_\\lambda`,
    applies the filter transmission via linear interpolation onto the spectrum grid,
    and evaluates :math:`m_\\mathrm{AB} = -2.5\\log_{10}\\langle f_\\nu\\rangle - 48.60`
    (``f_nu`` in erg s\\ :sup:`−1` cm\\ :sup:`−2` Hz\\ :sup:`−1`).

    Parameters
    ----------
    wavelength_um : np.ndarray
        Spectrum wavelength in **micron** (vacuum if the spectrum came from
        :func:`~hispecdrp.utils.spectral_template_utils.load_btsettl_spectrum` with default
        air handling).
    flux_erg_scm2_angstrom : np.ndarray
        :math:`F_\\lambda` in erg s\\ :sup:`−1` cm\\ :sup:`−2` Å\\ :sup:`−1`.
    filter_wl_angstrom : np.ndarray
        Filter wavelength in Angstrom.
    filter_transmission : np.ndarray
        Filter transmission in [0, 1].

    Returns
    -------
    float
        In-band AB magnitude.

    Raises
    ------
    ValueError
        If spectrum and filter do not overlap in wavelength, or if the transmission
        integral is non-positive.

    Notes
    -----
    Private helper for :func:`scale_to_2mass_mag`.
    """
    wl_A = np.asarray(wavelength_um, dtype=np.float64) * 1.0e4
    flux = np.asarray(flux_erg_scm2_angstrom, dtype=np.float64)
    trans = np.interp(wl_A, filter_wl_angstrom, filter_transmission)
    valid = trans > 1.0e-6
    if not np.any(valid):
        raise ValueError("Spectrum and filter wavelength ranges do not overlap")
    wl = wl_A[valid]
    fl = flux[valid]
    tr = trans[valid]
    c_angstrom_per_s = 2.99792458e18
    f_nu = fl * (wl**2) / c_angstrom_per_s
    num = np.trapezoid(f_nu * tr, wl)
    den = np.trapezoid(tr, wl)
    if den <= 0:
        raise ValueError("Filter transmission integral is non-positive")
    f_nu_band = num / den
    return float(-2.5 * np.log10(f_nu_band) - 48.60)


def scale_to_2mass_mag(wavelength, flux, mag_ab: float, filter_band: str):
    """
    Scale a spectrum so its AB magnitude in a 2MASS band equals ``mag_ab``.

    Parameters
    ----------
    wavelength : astropy.units.Quantity
        Spectrum wavelengths (vacuum).
    flux : astropy.units.Quantity
        Flux density, convertible to erg/s/cm^2/Angstrom.
    mag_ab : float
        Target AB magnitude.
    filter_band : str
        2MASS band: 'J', 'H', 'K' or 'Ks'.

    Returns
    -------
    astropy.units.Quantity
        ``flux`` times the scale factor, in the units of ``flux``.
    """
    import astropy.units as u

    filter_wl_A, filter_trans = fetch_svo_2mass_filter(filter_band)
    wl_um = wavelength.to(u.micron).value
    flux_val = flux.to(u.erg / u.cm**2 / u.s / u.Angstrom).value
    m_current = _ab_mag_through_filter(wl_um, flux_val, filter_wl_A, filter_trans)
    scale = 10.0 ** (-0.4 * (mag_ab - m_current))
    logger.info(
        "Normalized spectrum to %s=%.2f (AB mag); scale=%.4e (was %.2f mag)",
        filter_band,
        mag_ab,
        scale,
        m_current,
    )
    return flux * scale
