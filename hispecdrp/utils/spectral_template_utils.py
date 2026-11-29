"""
Spectral template files: paths and loading.

Resolves template paths, loads **BT-Settl**-style HDF5 spectra (``lte*.h5``) on a
vacuum wavelength grid, and builds :math:`(\\ln\\lambda, \\mathrm{flux})` grids for
:class:`~hispecdrp.primitives.stellar_rv.stellar_rv_primitive.StellarRVCCFPrimitive`.
Also generates etalon line lists. Scaling to 2MASS magnitudes lives in
:mod:`hispecdrp.utils.photometry`, and sky background spectra live in
:mod:`hispecdrp.primitives.utils.sky`.

Submodules and data
-------------------
Bundled templates and format notes live under ``hispecdrp/data/templates/`` (see that
directory's ``README.md`` for BT-Settl CIFIST, air wavelengths, and HDF5 layout).

Notes
-----
- **BT-Settl** model grids: cite Allard et al. / BT-Settl papers for the atmosphere
  data, not HISPEC DRP.
- Wavelength convention for loaded templates matches vacuum L2 axes when
  ``from_air=True`` in :func:`load_btsettl_spectrum`. The air → vacuum
  conversion is :func:`~hispecdrp.primitives.utils.spectral_utils.air_wavelength_nm_to_vacuum_nm`.

References
----------
* BT-Settl spectral grid (project home / papers; cite per your file version):
  http://perso.ens-lyon.fr/france.allard/
* spirou-ccf (spectral order / CCF context): https://github.com/edermartioli/spirou-ccf/blob/main/spiroulib.py
"""
from __future__ import annotations

import logging
import os

import h5py
import numpy as np

from ..primitives.utils.spectral_utils import air_wavelength_nm_to_vacuum_nm
from .photometry import scale_to_2mass_mag

logger = logging.getLogger(__name__)

# Default directory for bundled spectrum templates (BT-Settl .h5 under hispecdrp/data/templates)
_DEFAULT_SPECTRUM_DATA_DIR = os.path.join(
    os.path.dirname(__file__), "..", "data", "templates"
)

# Broad wavelength span when loading from disk before per-order/fiber clipping in CCF.
_DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MIN_UM = 0.95
_DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MAX_UM = 2.5

__all__ = [
    "get_spectral_template_path",
    "load_btsettl_spectrum",
    "load_template_from_path",
    "resolve_stellar_template_to_log_micron",
]


def _coalesce_existing_spectrum_path(resolved: str) -> str:
    """Prefer ``resolved`` if it exists; else a Dropbox conflicted-copy sibling."""
    if os.path.isfile(resolved):
        return resolved
    parent = os.path.dirname(resolved)
    name = os.path.basename(resolved)
    stem, ext = os.path.splitext(name)
    if not os.path.isdir(parent) or ext.lower() != ".h5":
        return resolved
    candidates = [
        os.path.join(parent, fn)
        for fn in os.listdir(parent)
        if fn != name and fn.startswith(stem) and fn.lower().endswith(".h5")
    ]
    if not candidates:
        return resolved
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def get_spectral_template_path(path: str, base_dir: str | None = None) -> str:
    """
    Resolve a spectral template file path, optionally relative to a package data directory.

    Parameters
    ----------
    path : str
        Absolute path, or a filename / relative path joined to ``base_dir``.
    base_dir : str or None, optional
        Root directory for relative ``path``. If ``None``, uses
        ``hispecdrp/data/templates/`` (see :data:`_DEFAULT_SPECTRUM_DATA_DIR`).

    Returns
    -------
    str
        Absolute filesystem path (``os.path.join(base_dir, path)`` when ``path`` is
        relative). If that file is missing, a same-stem ``*.h5`` sibling is used
        when present (Dropbox ``conflicted copy`` names).

    See Also
    --------
    load_btsettl_spectrum : Open resolved BT-Settl HDF5 files.
    """
    if os.path.isabs(path):
        return _coalesce_existing_spectrum_path(path)
    if base_dir is None:
        base_dir = _DEFAULT_SPECTRUM_DATA_DIR
    return _coalesce_existing_spectrum_path(os.path.join(base_dir, path))


def load_btsettl_spectrum(
    filepath: str,
    wl_min_um: float = 0.8,
    wl_max_um: float = 3.0,
    mag_ab: float | None = None,
    filter_band: str | None = None,
    *,
    from_air: bool = True,
):
    """
    Load a BT-Settl spectrum from an HDF5 file.

    The file must contain ``wavelength`` (Å) and ``flux`` (10⁻²³ erg/cm²/s/Å)
    datasets. SVO BT-Settl (CIFIST) files also store model parameters as root
    attributes: ``temperature``, ``surface_gravity``, and ``metallicity``.

    Wavelengths are assumed to be in air by default and converted to vacuum
    microns. Set ``wavelengths_are_air=False`` for vacuum wavelength grids.
    Wavelength limits are applied after conversion and are always in vacuum microns.

    Optionally, normalize the spectrum to an AB magnitude in a 2MASS J, H, or K
    band using the corresponding filter profile from the SVO Filter Profile Service.

    Parameters
    ----------
    filepath : str
        Path to the HDF5 spectrum file.
    wl_min_um, wl_max_um : float, optional
        Wavelength limits in vacuum microns. Defaults to 0.8 and 3.0.
    mag_ab : float, optional
        Target AB magnitude. Requires ``filter_band``.
    filter_band : {'J', 'H', 'K'}, optional
        2MASS filter used for magnitude normalization.
    wavelengths_are_air : bool, optional
        If True (default), convert air wavelengths to vacuum.

    Returns
    -------
    wavelength : astropy.units.Quantity
        Wavelength array in vacuum microns.
    flux : astropy.units.Quantity
        Flux density in erg/s/cm²/Å.

    Raises
    ------
    ImportError
        If ``h5py`` is not installed.

    References
    ----------
    BT-Settl atmosphere models. Cite the appropriate grid publication.

    See Also
    --------
    load_template_from_path
        Load the same data as plain NumPy arrays.
    hispecdrp.primitives.utils.spectral_utils.vacuum_wavelength_nm_to_air_nm
        Convert vacuum wavelengths to air wavelengths.
    """
    if h5py is None:
        raise ImportError(
            "h5py is required to load BT-Settl spectrum; install with pip install h5py"
        )
    import astropy.units as u

    logger.debug(
        "Loading BT-Settl spectrum from %s (wl=%.2f--%.2f um)",
        filepath,
        wl_min_um,
        wl_max_um,
    )
    with h5py.File(filepath, "r") as f:
        wl_air_angstrom = np.asarray(f["wavelength"][:], dtype=np.float64)
        flux_file = np.asarray(f["flux"][:], dtype=np.float64)

    # Crop to 0.5-2.6 µm first. The Edlén air-to-vacuum formula is invalid far outside that range
    # and maps the file's X-ray wavelengths into the near-IR.
    crop = (wl_air_angstrom > 5.0e3) & (wl_air_angstrom < 2.6e4)
    wl_air_angstrom = wl_air_angstrom[crop]
    flux = flux_file[crop] * 1.0e-23 * (u.erg / u.cm**2 / u.s / u.Angstrom)
    if from_air:
        wavelength = air_wavelength_nm_to_vacuum_nm(wl_air_angstrom / 10.0) * 1.0e-3 * u.micron
    else:
        wavelength = wl_air_angstrom * 1.0e-4 * u.micron

    mask = np.isfinite(wavelength.value) & (wavelength >= wl_min_um * u.micron) & (
        wavelength <= wl_max_um * u.micron
    )
    wavelength = wavelength[mask]
    flux = flux[mask]
    logger.debug("Loaded %d wavelength points from %s", len(wavelength), filepath)

    if mag_ab is not None and filter_band is not None:
        flux = scale_to_2mass_mag(wavelength, flux, mag_ab=mag_ab, filter_band=filter_band)

    return wavelength, flux


def load_template_from_path(
    filepath: str,
    wl_min_um: float = _DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MIN_UM,
    wl_max_um: float = _DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MAX_UM,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load wavelength and flux as plain numpy arrays from a stellar template file.

    Currently supports BT-Settl-style HDF5 (e.g. ``lte*.BT-Settl.spec.*.h5``) via
    :func:`load_btsettl_spectrum`.

    Parameters
    ----------
    filepath : str
        Path to the template spectrum file.
    wl_min_um, wl_max_um : float
        Wavelength clip in **vacuum** microns (defaults match
        :data:`_DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MIN_UM` /
        :data:`_DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MAX_UM`).

    Returns
    -------
    wave_um : np.ndarray
        Wavelength in **vacuum** microns (same convention as ``load_btsettl_spectrum``).
    flux : np.ndarray
        Flux density in erg/s/cm²/Å (numeric values from the loaded quantity).

    Notes
    -----
    Equivalent to :func:`load_btsettl_spectrum` with default ``from_air=True``
    and astropy quantities stripped to ``float64``.

    See Also
    --------
    load_btsettl_spectrum : Full interface with units and optional photometric norm.
    resolve_stellar_template_to_log_micron : Natural log wavelength for CCF.
    """
    wq, fq = load_btsettl_spectrum(filepath, wl_min_um=wl_min_um, wl_max_um=wl_max_um)
    return np.asarray(wq.to_value("micron"), dtype=np.float64), np.asarray(
        fq.value, dtype=np.float64
    )


def resolve_stellar_template_to_log_micron(
    template_path: str | None,
    template_wavelength,
    template_flux,
    wl_min_um: float = _DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MIN_UM,
    wl_max_um: float = _DEFAULT_STELLAR_TEMPLATE_LOAD_WL_MAX_UM,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Resolve a stellar template to ``(ln λ, flux)`` with λ in microns, for CCF.

    If ``template_path`` is set and either wavelength or flux array is missing, loads
    from disk using :func:`load_template_from_path` over ``[wl_min_um, wl_max_um]``
    (a broad range; finer clipping may be done per fiber/order downstream).

    If both ``template_wavelength`` and ``template_flux`` are provided (and not
    overridden by a path-only load), they are validated, sorted in wavelength, and
    converted to natural log wavelength.

    Parameters
    ----------
    template_path : str or None
        Path to BT-Settl (or supported) file.
    template_wavelength, template_flux
        Optional wavelength (microns, linear) and flux arrays.

    Returns
    -------
    template_ln : np.ndarray or None
        :math:`\\ln(\\lambda)` with :math:`\\lambda` in microns, or ``None``.
    template_flux : np.ndarray or None
        Flux aligned with ``template_ln``, or ``None``.

    Notes
    -----
    On load failure from ``template_path``, logs an exception and returns
    ``(None, None)`` without re-raising.

    See Also
    --------
    load_template_from_path : Disk load used when arrays are missing.
    """
    tw = template_wavelength
    tf = template_flux
    if template_path is not None and (tw is None or tf is None):
        try:
            tw, tf = load_template_from_path(
                str(template_path), wl_min_um=wl_min_um, wl_max_um=wl_max_um
            )
        except Exception:
            logger.exception("Failed to load template from %s", template_path)
            return None, None
    if tw is None or tf is None:
        return None, None
    tw = np.asarray(tw, dtype=np.float64)
    tf = np.asarray(tf, dtype=np.float64)
    ok = np.isfinite(tw) & np.isfinite(tf) & (tw > 0)
    if not np.any(ok):
        return None, None
    tw = tw[ok]
    tf = tf[ok]
    idx = np.argsort(tw)
    tw = tw[idx]
    tf = tf[idx]
    ln_lam = np.log(tw)
    return ln_lam, tf
