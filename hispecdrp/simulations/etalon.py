r"""
An ideal Fabry-Pérot etalon with a constant free spectral range (FSR) and finesse.

The etalon transmits lines at integer multiples of the FSR in frequency,

.. math::

    \nu_m = m \, \Delta\nu_{\mathrm{FSR}}, \qquad \lambda_m = \frac{c}{\nu_m},

where :math:`m` is the integer order of the line. :func:`make_etalon_line_list` returns these
lines and :func:`make_etalon_transmission` returns the Airy transmission, whose peaks fall on them.
"""

import numpy as np
import scipy.constants


__all__ = ["make_etalon_line_list", "make_etalon_transmission"]


def make_etalon_line_list(fsr: float, wavelength_range: tuple[float, float]) -> np.ndarray:
    r"""
    Returns the wavelengths of the etalon lines within a wavelength range.

    The lines sit at integer multiples of the FSR in frequency,

    .. math::

        \lambda_m = \frac{c}{m \, \Delta\nu_{\mathrm{FSR}}},

    for every integer :math:`m` with :math:`\lambda_m` inside ``wavelength_range``.

    Parameters
    ----------
    fsr : float
        The free spectral range (line spacing) in GHz.
    wavelength_range : tuple of float
        The shortest and longest wavelengths to include, in microns.

    Returns
    -------
    np.ndarray
        The line wavelengths in microns, in increasing order.
    """
    fsr_hz = fsr * 1e9
    nu_min = scipy.constants.c / (wavelength_range[1] * 1e-6)
    nu_max = scipy.constants.c / (wavelength_range[0] * 1e-6)
    m = np.arange(np.ceil(nu_min / fsr_hz), np.floor(nu_max / fsr_hz) + 1)[::-1]
    return scipy.constants.c / (m * fsr_hz) * 1e6


def make_etalon_transmission(wavelength: np.ndarray, fsr: float, finesse: float) -> np.ndarray:
    r"""
    Returns the etalon's Airy transmission at the given wavelengths, scaled to a peak of 1.

    The transmission at frequency :math:`\nu = c / \lambda` is

    .. math::

        T(\nu) = \frac{1}{1 + F \sin^2\!\left(\pi \nu / \Delta\nu_{\mathrm{FSR}}\right)},
        \qquad F = \left(\frac{2 \mathcal{F}}{\pi}\right)^2,

    where :math:`\mathcal{F}` is the finesse. It peaks at 1 on the lines of
    :func:`make_etalon_line_list`, where :math:`\nu = m \, \Delta\nu_{\mathrm{FSR}}`, and each line
    has a FWHM of about :math:`\Delta\nu_{\mathrm{FSR}} / \mathcal{F}` in frequency.

    Parameters
    ----------
    wavelength : np.ndarray
        The wavelengths to evaluate the transmission at, in microns.
    fsr : float
        The free spectral range (line spacing) in GHz.
    finesse : float
        The finesse of the etalon.

    Returns
    -------
    np.ndarray
        The transmission at each wavelength, between 1 / (1 + F) and 1.
    """
    nu = scipy.constants.c / (np.asarray(wavelength) * 1e-6)
    coefficient = (2 * finesse / np.pi) ** 2
    return 1.0 / (1.0 + coefficient * np.sin(np.pi * nu / (fsr * 1e9)) ** 2)
