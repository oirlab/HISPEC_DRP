import numpy as np

from ...utils.resources import get_resource_path


__all__ = ["get_telluric_transmission"]


def get_telluric_transmission(
    airmass: float,
    filename: str = "mktrans_zm_10_10.dat",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns the telluric transmission of Maunakea at the given airmass.

    The default file is the Gemini Observatory Maunakea zenith transmission (Lord 1992) for
    airmass 1 and 1 mm of precipitable water vapor (``mktrans_zm_10_10.dat``), which is
    downloaded from Google Drive into the resource cache by
    `~hispecdrp.utils.resources.get_resource_path`. Its transmission is raised to the
    power ``airmass``.

    Parameters
    ----------
    airmass : float
        The airmass.
    filename : str, optional
        The name of the transmission file in the resource cache. Its columns are the wavelength in
        microns and the transmission at airmass 1. Default is ``'mktrans_zm_10_10.dat'``.

    Returns
    -------
    wave : np.ndarray
        The wavelengths in microns, increasing.
    transmission : np.ndarray
        The transmission at ``airmass``.
    """
    path = get_resource_path(filename)
    data = np.loadtxt(path)
    wave = data[:, 0]
    transmission = data[:, 1] ** airmass
    return wave, transmission
