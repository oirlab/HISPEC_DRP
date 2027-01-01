"""
This module renders spectra onto the HISPEC detector with the Zemax HDF model of each spectrograph.

:class:`SimulateRateMap` takes a spectrum for each fiber, and
:meth:`SimulateRateMap.create_native_rate_map` returns its rate map in photons/s per pixel, without
adding noise. :meth:`SimulateRateMap.create_pyechelle_rate_map` does the same with pyechelle, if it
is installed, which adds photon noise. The module also reads the HDF model
(:func:`get_zemax_hdf_data`) and gives its wavelength at each detector column
(:func:`get_zemax_wavelength_solution`) and its trace row at each column
(:func:`get_zemax_trace_positions`).
"""

from hispecdrp import datamodels
from hispecdrp.datamodels import HISPECConfig
from hispecdrp.utils import download_gdrive_file, get_cache_dir


try:
    from pyechelle.simulator import Simulator
    from pyechelle.sources import CSVSource
    from pyechelle.spectrograph import ZEMAX
    from pyechelle.telescope import Telescope
except ImportError:
    Simulator = None  # type: ignore[misc, assignment]
    Telescope = None
    CSVSource = None
    ZEMAX = None

import logging
import os

import astropy.constants as const
from astropy.io import fits
import astropy.units as u
from astropy.units import Quantity
import h5py
from numba import njit, prange
import numpy as np

from hispecdrp.primitives.utils.cubic_spline import (
    cubic_spline_build,
    cubic_spline_eval,
    cubic_spline_eval_unsorted,
)
from hispecdrp.primitives.utils.linear_interp import linear_interp2d_eval_cell
from hispecdrp.primitives.wavesol.wavesol_cheb2d_primitive import (
    _build_wavesol_poly2d_unstructured,
    fit_wavesol_chebyshev2d,
    wavesol_norm_bounds,
)

from .throughput import blaze_efficiency_sinc


logger = logging.getLogger(__name__)


# Zemax HDF models, downloaded from Google Drive by name (see hispecdrp/utils/resources.py)
_BSPEC_HDF_FILENAME = "HISPEC_yJ_20231006A-1_all_traces.hdf"
_RSPEC_HDF_FILENAME = "HISPEC_HK_20231006B-1_all_traces.hdf"

__all__ = [
    "SimulateRateMap",
    "get_zemax_hdf_data",
]

_ZEMAX_DETECTOR_SIZE = (4096, 4096)
_CHANNEL_WIDTH = 64

# Zemax PSF stamps identified as bad, as {fiber: {order: [indices]}}, where the indices count the
# order's PSFs sorted by wavelength. All the listed orders are RSPEC orders.
_BAD_ZEMAX_PSFS = {
    1: {
        64: [14],
        65: [13],
        66: [12],
        67: [11],
        68: [9, 10],
        69: [8],
        70: [6],
        71: [3, 4],
        72: [2],
    },
    2: {
        63: [14],
        64: [13],
        65: [12],
        66: [11],
        67: [9, 10],
        68: [8],
        69: [6],
        70: [3, 4],
        71: [2],
    },
    3: {
        62: [14],
        63: [13],
        64: [12],
        65: [11],
        66: [9, 10],
        67: [8],
        68: [6],
        69: [4],
        70: [2],
    },
}


class SimulateRateMap:
    """Class for simulating rate maps using pyechelle fiber spectra.

    Spectra are set onto fibers with `set_fiber_spectrum`, and the rate map
    can then be simulated either with pyechelle or with a native interpolation/convolution function.
    All HDF model files are in a format usable by pyechelle. pyechelle contains photon noise,
    and takes increased time to run for bright sources. The runtime for the native method is only dependent on the
    number of wavelength bins simulated. Note that the native method does not include photon noise.
    pyechelle does not interpolate the psfs, which can result in abrupt jumps in the resulting extracted
    spectra which may or may not be acceptable depending on the use case. The native method
    (prf_convolution) interpolates the psfs in wavelength.


    Attributes
    ----------
    spectrograph : str
        'BSPEC' for Blue (yJ) spectrograph, 'RSPEC' for Red (HK) spectrograph.
    fibers : dict
        Dictionary storing fiber spectra information set by `set_fiber_spectrum`.

    """

    def __init__(self, spectrograph: str = "BSPEC") -> None:
        self.spectrograph = _validate_spectrograph(spectrograph)
        self.telescope_primary_area = HISPECConfig.telescope_primary_area
        self.zemax_data = get_zemax_hdf_data(self.spectrograph)
        self.fibers = {}

    def _get_orders(self) -> np.ndarray:
        return HISPECConfig.get_order_list(self.spectrograph)

    @property
    def fiber_range(self):
        return range(1, HISPECConfig.num_fibers + 1)

    def set_fiber_spectrum(
        self,
        wave: Quantity,
        flux: Quantity,
        fiber: int = 1,
        continuous: bool = True,
    ) -> None:
        """
        Assign input spectrum to fiber number ``fiber``.

        If ``continuous=True``, flux is assumed to be a flux density per unit of
        wavelength (e.g. erg/s/cm^2/micron), sampled at wavelengths ``wave``.

        If ``continuous=False``, ``wave`` is treated as a list of discrete line
        centers and ``flux`` must instead be a RATE per line (NOT a density),
        given as either a photon count rate (e.g. u.ph / u.s) or an energy/radiant-power
        rate (e.g. u.erg / u.s, u.W). Energy-rate line fluxes are converted to a photon
        count rate downstream using each line's wavelength (E_photon = h*c/wavelength).
        No telescope-area conversion is applied to line fluxes downstream.

        Parameters
        ----------
        wave : Quantity
            Wavelengths of the input spectrum. Must be strictly increasing.
        flux : Quantity
            Flux of the input spectrum. If ``continuous=True``, must be a flux density
            (e.g. erg/s/cm^2/micron). If ``continuous=False``, must be a photon count rate
            (e.g. ph/s) or an energy/radiant-power rate (e.g. erg/s, W) per line.
        """

        # Validate fiber
        if fiber not in self.fiber_range:
            raise ValueError("Fiber must be 1, 2, or 3!")

        # Validate spectrum units
        if continuous and flux.unit.is_equivalent(u.ph / u.s):
            logger.warning(
                "Spectrum is specified as continuous, but units match those expected from a line list. "
                "Continuing assuming spectrum is a non-continuous line list.",
            )
            continuous = False
        elif not continuous and flux.unit.is_equivalent(u.erg / u.s / u.cm**2 / u.AA):
            logger.warning(
                "Spectrum is specified as NOT continuous, but units are a spectral density. "
                "Continuing assuming spectrum is a continuous spectrum.",
            )
            continuous = True

        self.fibers[fiber] = {
            "wavelength": wave,
            "flux": flux,
            "continuous": continuous,
        }

    def _get_zemax_wavelength_solution(self) -> dict[int, dict[int, dict[str, np.ndarray]]]:
        """
        Returns the wavelength at each detector column of each order and fiber in the loaded Zemax HDF
        model, as {fiber: {order: {'pixel': columns, 'wavelength': wavelengths}}}.

        See `get_zemax_wavelength_solution`.
        """
        return _make_zemax_wavelength_solution(self.zemax_data, self.spectrograph)

    def create_pyechelle_rate_map(
        self,
        output_dir: str,
        exposure_time: Quantity = 300 * u.s,
        save: bool = True,
    ) -> np.ndarray[np.float64]:
        """Run pyechelle simulator to generate pixel-space rate map.

        Parameters
        ----------
        output_dir : str
            The directory for the CSV spectra, the pyechelle output ``pyechelle_<spectrograph>.fits``
            and the saved rate map ``rate_map_<spectrograph>.fits``. It is created if it does not
            exist.
        exposure_time : Quantity
            Exposure time of the observation. Default is 300 seconds. Necessary for pyechelle simulation. Increase to improve SNR.
        save : bool
            If True, saves the resulting rate map to output_dir and keeps the CSV spectra and the
            pyechelle output. If False, deletes them. Default is True.
        Returns
        -------
        rate_map : ndarray[float64]
            Simulated rate map in units of photons/s/pixel.

        Temporary CSV files are created during this process to feed pyechelle custom spectra.
        A sinc^2 blaze efficiency is applied internally by pyechelle, it cannot be turned off."""

        if Simulator is None:
            raise ImportError(
                "pyechelle is not installed. Install the HISPEC fork "
                "(see docs/source/installation.rst) or use "
                "SimulateRateMap.create_native_rate_map instead.",
            )

        spectrograph = self.spectrograph

        model_path = _get_zemax_hdf_model_path(spectrograph)
        if model_path is None:
            raise FileNotFoundError(f"Could not download the {spectrograph} Zemax HDF model.")

        os.makedirs(output_dir, exist_ok=True)

        logger.info(
            "Running pyechelle simulation (spectrograph=%s, exposure_time=%s).",
            spectrograph,
            exposure_time,
        )
        sim = Simulator(ZEMAX(path=model_path))
        sim.set_ccd(1)
        sim.set_bias(0)
        sim.set_read_noise(0)
        # pyechelle takes a diameter, so give it the diameter of a circle with the collecting area.
        effective_diameter = 2 * np.sqrt(self.telescope_primary_area / np.pi)
        sim.set_telescope(Telescope(effective_diameter.to_value(u.m), 0))
        sim.set_exposure_time(exposure_time.to(u.s).value)
        sim.set_fibers(list(self.fibers))
        sim.set_orders(self._get_orders())

        fiber_sources = []
        csv_paths = []
        for fiber in self.fibers:
            csv_path = self.write_fiber_spectrum_to_pyechelle_csv(fiber, output_dir)
            csv_paths.append(csv_path)
            fiber_sources.append(
                CSVSource(
                    file_path=csv_path,
                    list_like=not self.fibers[fiber]["continuous"],
                    wavelength_units="micron",
                    flux_units=("ph/s/micron" if self.fibers[fiber]["continuous"] else "ph/s"),
                ),
            )
        sim.set_sources(fiber_sources)

        output_path = os.path.join(output_dir, f"pyechelle_{spectrograph}.fits")

        sim.set_output(output_path, overwrite=True)
        sim.run()

        rate_map = fits.getdata(output_path) / exposure_time.to(u.s).value

        # correct orientation from hdf file
        rate_map = _flip_rate_map_horizontal(rate_map)
        rate_map = _rotate_rate_map_vertical(rate_map)
        rate_map = _add_channel_rate_map(rate_map, where="right")

        if save:
            save_path = os.path.join(output_dir, f"rate_map_{spectrograph}.fits")
            logger.info("Saving pyechelle rate map to %s", save_path)
            fits.writeto(save_path, data=rate_map, overwrite=True)
        else:
            for csv_path in csv_paths:
                os.remove(csv_path)
            os.remove(output_path)

        return rate_map

    def create_native_rate_map(
        self,
        apply_blaze: bool = True,
        samples_per_pixel: float | None = 4,
        wavesol: datamodels.CalibrationModel | str | None = None,
        orders: list[int] | None = None,
        bad_psf_indices: dict[int, dict[int, list[int]]] = _BAD_ZEMAX_PSFS,
    ) -> np.ndarray[np.float64]:
        """
        Create rate map using native model interpolation/convolution.

        Parameters
        ----------
        apply_blaze : bool
            If True, applies a sinc^2 blaze efficiency to the fiber flux to each order before simulation. Default is True.
        samples_per_pixel : float or None
            The number of input-spectrum samples per detector pixel along each order's trace.
            A continuous input spectrum is resampled onto this grid with a cubic spline, whether it is over- or
            undersampled. If None, the input samples are used as is. Ignored for line lists. Default is 4.
        wavesol : CalibrationModel or str or None
            The wavelength solution for each detector pixel.
            Default is the Zemax wavelength solution. See ``get_zemax_wavelength_solution``.
            The trace rows always come from the Zemax trace positions (see ``get_zemax_trace_positions``).
        orders : list of int or None
            The echelle orders to render. The other orders are left dark. If None, every order of
            the spectrograph is rendered.
        bad_psf_indices : dict
            The Zemax PSF stamps to leave out, as {fiber: {order: [indices]}}, where the indices
            count the order's PSFs sorted by wavelength. Default is ``_BAD_ZEMAX_PSFS``. With {},
            every PSF is used.
        Returns
        -------
        rate_map : ndarray[float64]
            Simulated rate map in units of photons/s/pixel."""

        logger.info(
            f"Creating native rate map for spectrograph={self.spectrograph}, using PRF convolution.",
        )

        # Echelle orders to render
        if orders is None:
            orders = self._get_orders()

        detector_shape = (self.zemax_data["Ncols"], self.zemax_data["Nrows"])
        pixel_size = self.zemax_data["pixel_size"]
        blaze_angle = self.zemax_data["blaze_angle"] * u.deg
        groove_spacing = self.zemax_data["groove_spacing"] / u.mm

        # Create an empty array to store the rate maps for each fiber
        rate_map_fibers = np.empty(
            shape=(
                len(self.fibers),
                detector_shape[1],
                detector_shape[0],
            ),
            dtype=np.float64,
        )
        for i, fiber in enumerate(self.fibers):
            # Which wavelength solution to use
            if isinstance(wavesol, str | datamodels.CalibrationModel):
                wavesol = datamodels.open(wavesol)
                wave_fib = {
                    1: wavesol.wave_fib1,
                    2: wavesol.wave_fib2,
                    3: wavesol.wave_fib3,
                }[fiber]

            # Each order's trace with one sample per detector column, in a new dict so the loaded
            # Zemax data is not changed
            trace_geom = {}
            for order in orders:
                order_data = self.zemax_data[fiber][order]
                x = np.arange(detector_shape[0], dtype=np.float64)
                if wavesol is not None:
                    wavelengths = np.asarray(wave_fib[wavesol.order_index(order)], dtype=np.float64)
                else:
                    wavelengths = _get_order_wavelengths(
                        self.zemax_data,
                        self.spectrograph,
                        fiber,
                        order,
                        x,
                    )
                trace_geom[order] = {
                    "x": x,
                    "y": _get_order_trace_rows(order_data, x),
                    "xy_wavelengths": wavelengths,
                    "psf_wavelengths": order_data["psf_wavelengths"],
                    "psf_stamps": order_data["psf_stamps"],
                    "psf_data_spacing": order_data["psf_data_spacing"],
                }

            # Wavelength grid and whether it is a continuous spectrum or a line list
            wavelength = self.fibers[fiber]["wavelength"].to(u.micron)
            continuous = self.fibers[fiber]["continuous"]

            if continuous:
                tmp_flux = self.fibers[fiber]["flux"] * self.telescope_primary_area
                flux = tmp_flux.to(
                    u.ph / u.s / u.micron,
                    equivalencies=u.spectral_density(wavelength),
                )
            else:
                # Line lists are already a photon count RATE (or energy RATE),
                # not a density, so no telescope-area collecting-area scaling
                # or spectral-density (per-wavelength) conversion is applied.
                # Energy-rate fluxes are converted to a photon rate per line
                # using each line's wavelength.
                flux = _line_flux_to_photon_rate(
                    self.fibers[fiber]["flux"],
                    wavelength,
                )

            rate_map_fiber = psf_prf_convolution_rate_map(
                wavelength,
                flux,
                trace_geom,
                pixel_size=pixel_size,
                apply_blaze=apply_blaze,
                blaze_angle=blaze_angle,
                groove_spacing=groove_spacing,
                continuous=continuous,
                samples_per_pixel=samples_per_pixel,
                bad_psf_indices=bad_psf_indices.get(fiber),
            )

            rate_map_fibers[i, :, :] = rate_map_fiber

        # Sum over fibers to get total rate map
        rate_map = np.sum(rate_map_fibers, axis=0)

        # correct orientation from hdf file
        rate_map = _flip_rate_map_horizontal(rate_map)
        rate_map = _rotate_rate_map_vertical(rate_map)
        rate_map = _add_channel_rate_map(rate_map, where="right")

        return rate_map

    def write_fiber_spectrum_to_pyechelle_csv(
        self,
        fiber: int,
        output_dir: str,
    ) -> str:
        """Write fiber's wavelength + flux into a CSV formatted for pyechelle.

        CSV spectra are in units of photons/s/micron for continuous spectra,
        or photons/s per line for line lists (continuous=False). Line-list
        flux may be supplied as a photon count rate or an energy rate; it is
        converted to a photon count rate before being written out. The CSV is
        ``fiber_<fiber>.csv`` in ``output_dir``, and its path is returned."""

        wavelength = self.fibers[fiber]["wavelength"].to(u.micron)

        if self.fibers[fiber]["continuous"]:
            tmp_flux = self.fibers[fiber]["flux"] * self.telescope_primary_area
            flux = tmp_flux.to(
                u.ph / u.s / u.micron,
                equivalencies=u.spectral_density(wavelength),
            )
        else:
            # Line lists are already a photon count RATE (or energy RATE),
            # not a flux density, so no telescope-area or spectral-density
            # conversion is applied. Energy-rate fluxes are converted to a
            # photon rate per line using each line's wavelength.
            flux = _line_flux_to_photon_rate(
                self.fibers[fiber]["flux"],
                wavelength,
            )

        arr = np.column_stack(
            [wavelength.value, flux.value],
        )
        fname = f"fiber_{fiber}.csv"
        out_path = os.path.join(output_dir, fname)

        np.savetxt(out_path, arr, delimiter=",")
        return os.path.abspath(out_path)


#################################
#### Orientation corrections ####
#################################


def _add_channel_rate_map(rate_map: np.ndarray, where: str = "right") -> np.ndarray:
    """Add extra channel to rate map at left or right."""
    new_channel = np.zeros((4096, _CHANNEL_WIDTH))
    if where == "left":
        return np.hstack((new_channel, rate_map))
    elif where == "right":
        return np.hstack((rate_map, new_channel))
    else:
        raise ValueError("where must be 'left' or 'right'!")


def _flip_rate_map_horizontal(rate_map: np.ndarray) -> np.ndarray:
    """Flip the rate map vertically to correct for backwards hdf file"""
    return np.flip(rate_map, axis=1)


def _rotate_rate_map_vertical(rate_map: np.ndarray) -> np.ndarray:
    """Rotate the rate map so orders are vertical"""
    return np.rot90(rate_map, 3)


def psf_prf_convolution_rate_map(
    wave: Quantity,
    flux: Quantity,
    trace_geom: dict[int, dict],
    pixel_size: float = 10.0,
    apply_blaze: bool = True,
    blaze_angle: Quantity = None,
    groove_spacing: Quantity = None,
    continuous: bool = True,
    samples_per_pixel: float | None = 4,
    bad_psf_indices: dict[int, list[int]] | None = None,
) -> np.ndarray[np.float64]:
    """
    Generate a detector rate map by convolving oversampled PSFs with the pixel response function (PRF),
    and interpolating them for many trace positions across each order.

    - Trace positions x(lambda), y(lambda) use a cubic spline through the order's trace samples in
      trace_geom. `SimulateRateMap.create_native_rate_map` gives one sample per detector column, with
      rows from the degree-6 polynomials of `_get_order_trace_rows` and (by default) wavelengths from
      the 2D Chebyshev of `_get_order_wavelengths`; the splines through those samples match the
      polynomials to ~1e-10 pixel.
    - The Zemax PSFs are cropped to an odd size (`_crop_psfs_to_odd`) and summed over a detector pixel
      centred on each sample (`create_zemax_epsfs`), so the effective PSFs are odd-sized and centred
      on a sample.
    - The PSF stamps in ``bad_psf_indices`` are left out. `create_epsf_stamps` linearly interpolates the
      effective PSFs in wavelength between the two bracketing (kept) PSFs, extrapolating from the end
      pair beyond the end PSFs, and shifts each stamp to its sample's pixel phase by bilinear
      interpolation. The stamps are built (in parallel) and deposited in Numba.
    - By default a continuous spectrum is resampled with a cubic spline onto samples_per_pixel samples
      per detector pixel along each order's trace (see samples_per_pixel).
    - Each stamp holds the whole effective PSF, padded with one sample of zeros, at every pixel
      phase, so the stamps don't change shape where the trace crosses a pixel. Clipping the PSF's far
      tails by an amount that depends on the pixel phase would move the stamp's centroid along the
      dispersion direction (by up to ~1e-3 pixel for the tilted tails of the Zemax PSFs).

    Parameters
    ----------
    wave : Quantity
        Input wavelength samples.
    flux : Quantity
        Flux samples. If continuous=True, expressed as a photon rate density
        (photons/s/unit wavelength) and integrated over each wavelength bin.
        If continuous=False, expressed as a photon count RATE (photons/s) per
        discrete line and used directly, with no bin-width integration.
    trace_geom : dict
        Nested dictionary containing trace coordinates and PSF stamps.
        Top level keys are order numbers (int).
    pixel_size : float, optional
        Pixel size in microns, used to determine oversampling.
    apply_blaze : bool, optional
        If True, applies a sinc^2 blaze efficiency to the flux for each order.
    blaze_angle : Quantity, optional
        Blaze angle of the echelle grating. Required if apply_blaze is True.
    groove_spacing : Quantity, optional
        Groove spacing of the echelle grating. Required if apply_blaze is True.
    continuous : bool, optional
        If True (default), flux is treated as a wavelength density and multiplied
        by the local wavelength bin width to get photons/s. If False, flux is
        treated as an already-integrated photon rate (photons/s) per discrete line,
        e.g. for injecting unresolved emission lines. Default is True.
    samples_per_pixel : float or None, optional
        Number of samples per detector pixel along each order's trace. If given and ``continuous=True``,
        the input spectrum is resampled with a cubic spline onto a grid uniform in
        detector x along the trace (wavelengths from the trace's lambda(x) cubic spline), whether
        the input is over- or undersampled. If None, the input samples are used as is. Default is 4.
    bad_psf_indices : dict or None, optional
        The PSF stamps of one fiber to leave out, as {order: [indices]}, where the indices count the
        order's PSFs sorted by wavelength. If None, every PSF is used.

    Returns
    -------
    det : ndarray[float64]
        Detector photon rate map in photons/s/pixel.
    """
    det = np.zeros(_ZEMAX_DETECTOR_SIZE, dtype=np.float64)
    for order in trace_geom:
        logger.debug("Simulating order %s", order)

        ow = np.asarray(trace_geom[order]["xy_wavelengths"], dtype=np.float64)
        ox = np.asarray(trace_geom[order]["x"], dtype=np.float64)
        oy = np.asarray(trace_geom[order]["y"], dtype=np.float64)

        oversample = pixel_size / trace_geom[order]["psf_data_spacing"]
        if not float(oversample).is_integer():
            raise ValueError("Oversample factor must be an integer")
        oversample = int(oversample)

        if continuous and samples_per_pixel is not None:
            order_wave, order_flux = resample_order_spectrum(
                wave,
                flux,
                ow,
                ox,
                samples_per_pixel,
            )
        else:
            order_wave_min = ow.min() * u.micron
            order_wave_max = ow.max() * u.micron
            in_order = (wave >= order_wave_min) & (wave <= order_wave_max)
            order_wave = wave[in_order]
            order_flux = flux[in_order]

        if len(order_wave) == 0:
            continue

        # Apply blaze efficiency if requested
        if apply_blaze and blaze_angle is not None and groove_spacing is not None:
            if blaze_angle.value < 0:
                blaze_angle *= -1
            blaze_eff = blaze_efficiency_sinc(
                blaze_angle,
                order,
                1.0 / groove_spacing,
                order_wave,
            )
            order_flux *= blaze_eff

        # Continuous vs emission line spectra
        if continuous:
            # order_flux is a photon rate DENSITY (photons/s/micron); integrate
            # over each local wavelength bin to get a photon rate (photons/s).
            photons_per_s = (order_flux * np.gradient(order_wave)).to_value(u.ph / u.s)
        else:
            # order_flux is already a photon RATE (photons/s) per discrete line;
            # use it directly, with no bin-width integration.
            photons_per_s = order_flux.to_value(u.ph / u.s)

        # Trace positions
        lam = order_wave.to_value(u.micron)
        xc_arr = cubic_spline_eval_unsorted(cubic_spline_build(ow, ox), lam)
        yc_arr = cubic_spline_eval_unsorted(cubic_spline_build(ow, oy), lam)

        # Get all Zemax PSFs for this order, sorted by wavelength
        psfw_all = np.asarray(trace_geom[order]["psf_wavelengths"], dtype=np.float64)

        # Drop known bad PSFs for this order
        if bad_psf_indices is not None:
            psf_sort = np.delete(
                np.argsort(psfw_all),
                bad_psf_indices.get(order, []),
            )
        else:
            psf_sort = np.argsort(psfw_all)

        # Crop Zemax PSFs to odd shape
        psfs = _crop_psfs_to_odd(
            np.asarray(trace_geom[order]["psf_stamps"], dtype=np.float64)[psf_sort],
        )

        # Create ePSFs for each Zemax PSF stamp
        psf_eff = create_zemax_epsfs(psfs, oversample)

        # Create all ePSF stamps for this order at detector sampling, shifted to each sample's pixel phase
        psf_stamps, xc_int_arr, yc_int_arr = create_epsf_stamps(
            psf_eff,
            psfw_all[psf_sort],
            oversample,
            lam,
            xc_arr,
            yc_arr,
        )

        # Deposit each stamp onto the detector at integer pixel locations
        _deposit_stamps_numba(
            det,
            psf_stamps,
            xc_int_arr,
            yc_int_arr,
            photons_per_s,
        )

    return det


def resample_order_spectrum(
    wave: Quantity,
    flux: Quantity,
    ow: np.ndarray,
    ox: np.ndarray,
    samples_per_pixel: float,
) -> tuple[Quantity, Quantity]:
    """
    Resample a continuous spectrum onto detector pixels, with ``samples_per_pixel`` samples along one order.

    The grid is uniform in detector x over the trace samples (ow, ox), converted to wavelength with
    the trace's cubic spline lambda(x), and kept within the input wavelength range. The
    flux is a cubic spline through the input samples covering the order (plus one on
    each side). wave must be strictly increasing. Returns empty arrays if the input does not
    overlap the order.
    """
    w = np.asarray(wave.to_value(u.micron), dtype=np.float64)
    f = np.asarray(flux.value, dtype=np.float64)
    s = np.argsort(ox)
    x = np.arange(ox.min(), ox.max(), 1.0 / samples_per_pixel)
    lam = np.sort(cubic_spline_eval(cubic_spline_build(ox[s], ow[s]), x))
    lam = lam[(lam >= max(ow.min(), w[0])) & (lam <= min(ow.max(), w[-1]))]
    i0 = max(int(np.searchsorted(w, lam[0])) - 1, 0) if lam.size else 0
    i1 = min(int(np.searchsorted(w, lam[-1])) + 2, w.size) if lam.size else 0
    if i1 - i0 < 3:
        return lam[:0] * u.micron, f[:0] * flux.unit
    fl = cubic_spline_eval(cubic_spline_build(w[i0:i1], f[i0:i1]), lam)
    return lam * u.micron, fl * flux.unit


###########################################
#### Wavelength solution and trace rows ####
###########################################

# Degree of the polynomial of y vs. x fitted to each order's Zemax trace samples. The HDF stores the
# samples as float32, which rounds the rows by up to 0.07 millipixels rms, so the samples don't lie on
# a smooth curve. For BSPEC (orders 110, 120, 129, 138 and 148, all 3 fibers), degree 6 is the lowest
# degree that leaves only that rounding in the residuals (2026-12-11).
_ZEMAX_TRACE_POLY_DEG = 6

# Degrees (within an order, across orders) of the 2D Chebyshev of m * wavelength vs. x and order fitted
# to the Zemax trace samples of all the orders of a fiber. The float32 samples are rounded by about
# 8.7 m/s rms (a float32 step near 1.2 microns is about 30 m/s). Separate fits to each order follow
# that rounding differently in each order, so the orders were not smooth with each other at the m/s
# level, and no 2D LFC wavelength solution could follow them. For BSPEC fiber 1, every degree from
# (6, 6) to (9, 9) leaves 8.73-8.85 m/s rms, the rounding, so (6, 6) is used (2026-12-23).
_ZEMAX_WAVE_DEG_INTRA_ORDER = 6
_ZEMAX_WAVE_DEG_INTER_ORDER = 6


def get_zemax_wavelength_solution(
    spectrograph: str = "BSPEC",
) -> dict[int, dict[int, dict[str, np.ndarray]]]:
    """
    Returns the wavelength at each detector column of each order and fiber in the Zemax HDF model.

    The wavelength at each column comes from a 2D Chebyshev fitted to the HDF trace samples of all
    the orders of the fiber (see `_get_order_wavelengths`). The orders are those of
    ``HISPECConfig.get_order_list``, and the columns are in the HDF's x direction, not reversed.

    Parameters
    ----------
    spectrograph : str
        'BSPEC' for Blue (yJ) spectrograph, 'RSPEC' for Red (HK) spectrograph.
        Default is 'BSPEC'.

    Returns
    -------
    dict
        The wavelength solution, as {fiber: {order: {'pixel': columns, 'wavelength': wavelengths}}},
        with integer fibers 1, 2 and 3, and wavelengths in microns.
    """
    spectrograph = _validate_spectrograph(spectrograph)
    return _make_zemax_wavelength_solution(get_zemax_hdf_data(spectrograph), spectrograph)


def _make_zemax_wavelength_solution(
    zemax_data: dict,
    spectrograph: str,
) -> dict[int, dict[int, dict[str, np.ndarray]]]:
    """
    Returns the wavelength at each detector column of each order of the spectrograph
    (``HISPECConfig.get_order_list``), for every fiber in the loaded Zemax HDF data, as
    {fiber: {order: {'pixel': columns, 'wavelength': wavelengths}}}.

    Parameters
    ----------
    zemax_data : dict
        The Zemax HDF data of the spectrograph, as returned by `get_zemax_hdf_data`.
    spectrograph : str
        'BSPEC' or 'RSPEC'.

    Returns
    -------
    dict
        The wavelength solution, with wavelengths in microns (see `_get_order_wavelengths`).
    """
    pixels = np.arange(zemax_data["Ncols"])
    wavelength_solution = {}
    for fiber in range(1, HISPECConfig.num_fibers + 1):
        wavelength_solution[fiber] = {}
        for order in HISPECConfig.get_order_list(spectrograph):
            wavelength = _get_order_wavelengths(zemax_data, spectrograph, fiber, order, pixels)
            wavelength_solution[fiber][order] = {"pixel": pixels, "wavelength": wavelength}
    return wavelength_solution


def get_zemax_trace_positions(
    spectrograph: str = "BSPEC",
) -> dict[int, dict[int, dict[str, np.ndarray]]]:
    """
    Returns the trace row at each detector column of each order and fiber in the Zemax HDF model.

    The row at each column comes from a degree-6 polynomial of y vs. x fitted to the order's HDF
    trace samples (see `_get_order_trace_rows`). The orders are those of
    ``HISPECConfig.get_order_list``, and the columns and rows are in the HDF's x and y directions,
    before the rate map is flipped and rotated.

    Parameters
    ----------
    spectrograph : str
        'BSPEC' for Blue (yJ) spectrograph, 'RSPEC' for Red (HK) spectrograph.
        Default is 'BSPEC'.

    Returns
    -------
    dict
        The trace positions, as {fiber: {order: {'x': columns, 'y': rows}}}, with integer fibers
        1, 2 and 3, and positions in pixels.
    """
    spectrograph = _validate_spectrograph(spectrograph)
    zemax_data = get_zemax_hdf_data(spectrograph)
    x = np.arange(zemax_data["Ncols"], dtype=np.float64)
    trace_positions = {}
    for fiber in range(1, HISPECConfig.num_fibers + 1):
        trace_positions[fiber] = {}
        for order in HISPECConfig.get_order_list(spectrograph):
            y = _get_order_trace_rows(zemax_data[fiber][order], x)
            trace_positions[fiber][order] = {"x": x, "y": y}
    return trace_positions


def _get_order_wavelengths(
    zemax_data: dict,
    spectrograph: str,
    fiber: int,
    order: int,
    pixels: np.ndarray,
) -> np.ndarray:
    """
    Returns the wavelength of one order of one fiber at each of the given detector columns, from a
    2D Chebyshev of m * wavelength vs. x and order fitted to the Zemax trace samples of every order
    of the spectrograph (``HISPECConfig.get_order_list``) in that fiber.

    The fit is the pipeline's `fit_wavesol_chebyshev2d`, with the degrees `_ZEMAX_WAVE_DEG_INTRA_ORDER`
    and `_ZEMAX_WAVE_DEG_INTER_ORDER`, the normalization of `wavesol_norm_bounds`, and no weights or
    clipping. It smooths out the float32 rounding of the samples, and the orders are smooth with
    each other, as a 2D wavelength solution fitted to the simulated data can be.

    Parameters
    ----------
    zemax_data : dict
        The Zemax HDF data of the spectrograph, as returned by `get_zemax_hdf_data`.
    spectrograph : str
        'BSPEC' or 'RSPEC'.
    fiber : int
        The fiber.
    order : int
        The echelle order.
    pixels : ndarray
        The detector columns.

    Returns
    -------
    ndarray
        The wavelength at each column, in microns.
    """
    fit_orders = HISPECConfig.get_order_list(spectrograph)
    sample_x = np.concatenate(
        [np.asarray(zemax_data[fiber][o]["x"], dtype=np.float64) for o in fit_orders],
    )
    sample_wave = np.concatenate(
        [np.asarray(zemax_data[fiber][o]["xy_wavelengths"], dtype=np.float64) for o in fit_orders],
    )
    sample_order = np.concatenate(
        [np.full(len(zemax_data[fiber][o]["x"]), o, dtype=np.float64) for o in fit_orders],
    )
    pixel_bounds, order_bounds = wavesol_norm_bounds(zemax_data["Ncols"], fit_orders)
    fit = fit_wavesol_chebyshev2d(
        sample_x,
        sample_order,
        sample_wave,
        deg_intra_order=_ZEMAX_WAVE_DEG_INTRA_ORDER,
        deg_inter_order=_ZEMAX_WAVE_DEG_INTER_ORDER,
        pixel_bounds=pixel_bounds,
        order_bounds=order_bounds,
        max_iters=1,
        sigma_cut=None,
        max_vel_cut=None,
        weights=None,
    )
    pixels = np.asarray(pixels, dtype=np.float64)
    return _build_wavesol_poly2d_unstructured(
        fit["coeffs"],
        pixels,
        np.full(pixels.shape, order, dtype=np.float64),
        fit["pixel_bounds"],
        fit["order_bounds"],
    )


def _get_order_trace_rows(order_data: dict, pixels: np.ndarray) -> np.ndarray:
    """
    Returns the trace row (y) of one order at each of the given detector columns, from a degree-6
    polynomial of y vs. x fitted to the order's Zemax trace samples.

    The fit smooths out the float32 rounding of the samples (see `_ZEMAX_TRACE_POLY_DEG`).

    Parameters
    ----------
    order_data : dict
        One order of one fiber in the Zemax HDF data, with its trace samples in "x" and "y".
    pixels : ndarray
        The detector columns.

    Returns
    -------
    ndarray
        The trace row at each column, in pixels.
    """
    ox = np.asarray(order_data["x"], dtype=np.float64)
    oy = np.asarray(order_data["y"], dtype=np.float64)
    poly = np.polynomial.Polynomial.fit(ox, oy, _ZEMAX_TRACE_POLY_DEG)
    return poly(np.asarray(pixels, dtype=np.float64))


##################################################
#### PSF fixes, interpolation, and depositing ####
##################################################


def _crop_psfs_to_odd(psfs: np.ndarray) -> np.ndarray:
    """
    Drops the first row and first column of each PSF stamp, so that even-sized stamps centred on
    sample (Nrows // 2, Ncols // 2) become odd-sized stamps centred on their middle sample.
    """
    return psfs[:, 1:, 1:]


@njit(parallel=True, cache=True)
def create_zemax_epsfs(psfs: np.ndarray, oversample: int) -> np.ndarray:
    """
    Returns the effective PSFs: each PSF stamp summed over a detector pixel centred on each sample,
    for every sample where the pixel overlaps the stamp.

    Parameters
    ----------
    psfs : ndarray
        The PSF stamps, with shape (Npsf, Nrows, Ncols), where Nrows and Ncols are odd and each PSF is
        centred on its middle sample.
    oversample : int
        The number of PSF samples per detector pixel.

    Returns
    -------
    ndarray
        The effective PSFs, with shape (Npsf, Nrows + Nw - 1, Ncols + Nw - 1), where Nw is oversample
        if oversample is odd and oversample + 1 if it is even. The shapes are odd and each effective
        PSF is centred on its middle sample.

    Notes
    -----
    Each sample stands for a cell one sample wide. A pixel centred on a sample covers oversample
    cells in full if oversample is odd. If oversample is even, it covers oversample - 1 cells in
    full and half of the cell at each end, so the end samples get a weight of 1/2. The sum is the
    full (not cropped) convolution with these weights, done along the columns and then along the
    rows.
    """
    if oversample % 2 == 0:
        weights = np.ones(oversample + 1)
        weights[0] = 0.5
        weights[-1] = 0.5
    else:
        weights = np.ones(oversample)
    Nw = weights.shape[0]
    Npsf, Nrows, Ncols = psfs.shape
    Nrows_out = Nrows + Nw - 1
    Ncols_out = Ncols + Nw - 1
    out = np.zeros((Npsf, Nrows_out, Ncols_out))
    for k in prange(Npsf):
        col_sum = np.zeros((Nrows, Ncols_out))
        for j in range(Nrows):
            for i in range(Ncols):
                for c in range(Nw):
                    col_sum[j, i + c] += weights[c] * psfs[k, j, i]
        for j in range(Nrows):
            for i in range(Ncols_out):
                for r in range(Nw):
                    out[k, j + r, i] += weights[r] * col_sum[j, i]
    return out


def create_epsf_stamps(
    psf_eff: np.ndarray,
    psf_wavelengths: np.ndarray,
    oversample: int,
    wavelengths: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns the effective PSF stamp, in detector pixels, of each spectrum sample of one order,
    shifted to the sample's pixel phase, and the detector pixel each stamp is centred on.

    At each sample's wavelength, every effective-PSF grid point is linearly interpolated in
    wavelength between the two effective PSFs that bracket it, and the result is shifted to the
    sample's pixel phase by bilinear interpolation (`_interp_prf_stamps_numba`). Beyond the first
    and last PSF wavelengths the interpolation extrapolates from the end pair.

    Parameters
    ----------
    psf_eff : ndarray
        The order's effective PSFs from `create_zemax_epsfs`, with shape (Npsf, Nrows, Ncols), on
        increasing wavelength. Nrows and Ncols are odd and each effective PSF is centred on its
        middle sample.
    psf_wavelengths : ndarray
        The wavelength of each effective PSF, in microns, increasing.
    oversample : int
        The number of PSF samples per detector pixel.
    wavelengths : ndarray
        The wavelength of each spectrum sample, in microns, with shape (Nsamples,).
    x : ndarray
        The detector column of the trace at each spectrum sample.
    y : ndarray
        The detector row of the trace at each spectrum sample.

    Returns
    -------
    stamps : ndarray
        The stamps, with shape (Nsamples, Nstamp_rows, Nstamp_cols). Each sums to 1.
    x_int : ndarray
        The detector column each stamp is centred on, which is x rounded to the nearest pixel.
    y_int : ndarray
        The detector row each stamp is centred on, which is y rounded to the nearest pixel.
    """
    # One sample of zeros on every side, so the bilinear interpolation falls to zero at the edge of
    # the effective PSF instead of cutting it off. The effective PSF is centred on its middle sample.
    psf_eff = np.pad(psf_eff, ((0, 0), (1, 1), (1, 1)))
    Nrows_eff, Ncols_eff = psf_eff.shape[1:]
    x_psf_eff = np.arange(Ncols_eff, dtype=np.float64) - Ncols_eff // 2
    y_psf_eff = np.arange(Nrows_eff, dtype=np.float64) - Nrows_eff // 2

    # Start value and slope of the linear interpolation in wavelength between each pair of
    # neighbouring effective PSFs, at every grid point
    psf_a, psf_b, psf_c, psf_d = _build_psf_wavelength_linear_numba(psf_wavelengths, psf_eff)

    # Detector-pixel centres within a stamp, in PSF samples from the stamp centre. The stamp reaches
    # one pixel past the effective PSF's half-width on each side, so it holds the whole effective PSF
    # at every pixel phase.
    Nstamp_cols = 2 * int(np.ceil((Ncols_eff // 2) / oversample)) + 1
    Nstamp_rows = 2 * int(np.ceil((Nrows_eff // 2) / oversample)) + 1
    pixel_xs = (np.arange(Nstamp_cols) - Nstamp_cols // 2) * float(oversample)
    pixel_ys = (np.arange(Nstamp_rows) - Nstamp_rows // 2) * float(oversample)

    # Each stamp is centred on the nearest pixel to the trace position; the pixel phase is the rest,
    # in PSF samples
    x_int = np.round(x).astype(np.int64)
    y_int = np.round(y).astype(np.int64)
    stamps = np.empty((wavelengths.size, Nstamp_rows, Nstamp_cols))
    _interp_prf_stamps_numba(
        x_psf_eff,
        y_psf_eff,
        psf_a,
        psf_b,
        psf_c,
        psf_d,
        psf_wavelengths,
        wavelengths,
        (x - x_int) * oversample,
        (y - y_int) * oversample,
        pixel_xs,
        pixel_ys,
        stamps,
    )
    return stamps, x_int, y_int


@njit(parallel=True, cache=True)
def _build_psf_wavelength_linear_numba(
    psfw: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Linear interpolation in wavelength between consecutive PSFs z (Npsf, Nrows, Ncols), as per-segment
    Horner coefficients (a, b, c, d), each (Npsf - 1, Nrows, Ncols), with c = d = 0: on segment k,
    z(lam) = a + t*(b + t*(c + t*d)) with t = lam - psfw[k].
    `_interp_prf_stamps_numba` uses the first/last segment beyond the end PSFs, so it extrapolates linearly there.
    """
    Npsf, Nrows, Ncols = z.shape
    a = np.empty((Npsf - 1, Nrows, Ncols))
    b = np.empty((Npsf - 1, Nrows, Ncols))
    c = np.zeros((Npsf - 1, Nrows, Ncols))
    d = np.zeros((Npsf - 1, Nrows, Ncols))
    for k in prange(Npsf - 1):
        h = psfw[k + 1] - psfw[k]
        for j in range(Nrows):
            for i in range(Ncols):
                a[k, j, i] = z[k, j, i]
                b[k, j, i] = (z[k + 1, j, i] - z[k, j, i]) / h
    return a, b, c, d


@njit(parallel=True, cache=True)
def _interp_prf_stamps_numba(
    xk: np.ndarray,
    yk: np.ndarray,
    za: np.ndarray,
    zb: np.ndarray,
    zc: np.ndarray,
    zd: np.ndarray,
    psfw: np.ndarray,
    lam: np.ndarray,
    shift_x: np.ndarray,
    shift_y: np.ndarray,
    pixel_xs: np.ndarray,
    pixel_ys: np.ndarray,
    stamps: np.ndarray,
) -> None:
    """
    Fill stamps (Nsamples, Ny, Nx) in place with unit-sum effective PSF stamps.

    A stamp is built in two steps:

    1. The chromatic effective PSF at wavelength lam[n], from the per-segment polynomials in wavelength
       through the PSFs (za, zb, zc, zd from `_build_psf_wavelength_linear_numba`; the end segments
       extrapolate), clamped at zero. It is evaluated only on the grid points that bracket each
       stamp pixel, a (2 Nys, 2 Nxs) block, not the whole PSF grid.
    2. The pixel-phase shift, by bilinear interpolation of that block (`linear_interp2d_eval_cell`)
       at x = pixel_xs - shift_x[n], y = pixel_ys - shift_y[n] in PSF samples.

    Stamp pixels whose point lies beyond the PSF grid are zero. The PSF grid xk, yk must be unit
    spaced, so the cell of each point is found directly instead of by a search.
    """
    Nseg, Nrows, Ncols = za.shape
    Nys = pixel_ys.shape[0]
    Nxs = pixel_xs.shape[0]
    for n in prange(lam.shape[0]):
        # Bracketing grid cell and fractional offset of every stamp row and column, and whether the
        # point is on the PSF grid (the cell is clamped so off-grid points still index safely)
        jj = np.empty(Nys, dtype=np.int64)
        tys = np.empty(Nys)
        on_y = np.empty(Nys, dtype=np.bool_)
        for a in range(Nys):
            y = pixel_ys[a] - shift_y[n] - yk[0]
            on_y[a] = 0.0 <= y <= Nrows - 1
            jj[a] = min(max(int(np.floor(y)), 0), Nrows - 2)
            tys[a] = y - jj[a]
        ii = np.empty(Nxs, dtype=np.int64)
        txs = np.empty(Nxs)
        on_x = np.empty(Nxs, dtype=np.bool_)
        for b in range(Nxs):
            x = pixel_xs[b] - shift_x[n] - xk[0]
            on_x[b] = 0.0 <= x <= Ncols - 1
            ii[b] = min(max(int(np.floor(x)), 0), Ncols - 2)
            txs[b] = x - ii[b]

        # 1. Chromatic PSF at lam[n] on those grid points: psf[2a + r, 2b + c] is grid point (jj[a] + r, ii[b] + c)
        k = min(max(np.searchsorted(psfw, lam[n]) - 1, 0), Nseg - 1)
        t = lam[n] - psfw[k]
        a0, b0, c0, d0 = za[k], zb[k], zc[k], zd[k]
        psf = np.empty((2 * Nys, 2 * Nxs))
        for a in range(Nys):
            for r in range(2):
                j = jj[a] + r
                for b in range(Nxs):
                    for c in range(2):
                        i = ii[b] + c
                        # Clamp at zero where the linear extrapolation beyond the end PSFs goes negative
                        psf[2 * a + r, 2 * b + c] = max(
                            a0[j, i] + t * (b0[j, i] + t * (c0[j, i] + t * d0[j, i])),
                            0.0,
                        )

        # 2. Pixel-phase shift by bilinear interpolation, zero off the PSF grid
        total = 0.0
        for a in range(Nys):
            for b in range(Nxs):
                v = (
                    linear_interp2d_eval_cell(psf, 2 * b, 2 * a, txs[b], tys[a])
                    if on_y[a] and on_x[b]
                    else 0.0
                )
                stamps[n, a, b] = v
                total += v
        for a in range(Nys):
            for b in range(Nxs):
                stamps[n, a, b] /= total


@njit(cache=True)
def _deposit_stamps_numba(
    det: np.ndarray,
    stamps: np.ndarray,
    x_int: np.ndarray,
    y_int: np.ndarray,
    photons_per_s: np.ndarray,
) -> None:
    """Add stamps[n] * photons_per_s[n] to det, centred on pixel (y_int[n], x_int[n]); off-chip pixels are dropped."""
    Nrows, Ncols = det.shape
    Nys, Nxs = stamps.shape[1], stamps.shape[2]
    for n in range(stamps.shape[0]):
        y0 = y_int[n] - Nys // 2
        x0 = x_int[n] - Nxs // 2
        w = photons_per_s[n]
        for a in range(Nys):
            yy = y0 + a
            if yy < 0 or yy >= Nrows:
                continue
            for b in range(Nxs):
                xx = x0 + b
                if 0 <= xx < Ncols:
                    det[yy, xx] += stamps[n, a, b] * w


######################################
#### Emission line spectral units ####
######################################


def _line_flux_to_photon_rate(flux: Quantity, wave: Quantity) -> Quantity:
    """Convert a per-line flux (already a RATE, not a density) to a photon
    count rate (photons/s).

    Used for ``continuous=False`` (line list) spectra, where each flux value is
    assumed to already be integrated over the (unresolved) line rather than
    a density that needs to be multiplied by a wavelength bin width.

    Accepts flux given either as:
      - a photon count rate, e.g. u.ph / u.s, or
      - an energy/radiant-power rate, e.g. u.erg / u.s, u.W.
    Energy-rate fluxes are converted to a photon rate using each line's
    photon energy, E_photon = h * c / wave, since photon energy is
    wavelength-dependent.

    Parameters
    ----------
    flux : Quantity
        Per-line flux, as a photon count rate or an energy rate.
    wave : Quantity
        Wavelength of each line (broadcastable against flux), used to
        convert energy-rate fluxes to a photon count rate.

    Returns
    -------
    Quantity
        Flux converted to a photon count rate (u.ph / u.s).
    """
    if flux.unit.is_equivalent(u.ph / u.s):
        return flux.to(u.ph / u.s)
    elif flux.unit.is_equivalent(u.erg / u.s):
        # Convert energy-rate flux to photon rate
        photon_energy = (const.h * const.c / wave).to(u.erg)
        return (flux.to(u.erg / u.s) / photon_energy).value * (u.ph / u.s)
    else:
        raise ValueError(
            f"Unsupported flux unit '{flux.unit}' for continuous=False. "
            "Line-list flux must be given as a photon count rate "
            "(e.g. ph/s) or an energy rate (e.g. erg/s, W).",
        )


#############################################
#### Reading in the Zemax HDF model data ####
#############################################


def _validate_spectrograph(spectrograph: str) -> str:
    """
    Validate the spectrograph name and return it in uppercase.
    """
    spectrograph = spectrograph.upper()
    if spectrograph not in ("BSPEC", "RSPEC"):
        raise ValueError(
            f"Unknown spectrograph '{spectrograph}'. Valid options are 'BSPEC' or 'RSPEC'.",
        )
    return spectrograph


def get_zemax_hdf_data(spectrograph: str = "BSPEC") -> dict:
    """
    Reads the Zemax HDF model for the given spectrograph, downloading it to the cache first if it is not there yet.

    Parameters
    ----------
    spectrograph : str, optional
        'BSPEC' or 'RSPEC'. Default is 'BSPEC'.

    Returns
    -------
    dict
        The Zemax model data, as returned by `_read_zemax_hdf`.
    """
    model_path = _get_zemax_hdf_model_path(spectrograph)
    return _read_zemax_hdf(model_path)


def _get_zemax_hdf_model_path(spectrograph: str = "BSPEC") -> str:
    """
    Returns the path to the Zemax HDF model file for the given spectrograph.
    The file lives in the ``zemax`` folder of the DRP cache.
    If the file does not exist yet, it is downloaded from Google Drive and cached.

    Parameters
    ----------
    spectrograph : str, optional
        'BSPEC' or 'RSPEC'. Default is 'BSPEC'.

    Returns
    -------
    str or None
        The path to the Zemax HDF model file in the cache, or None if the download fails.
    """
    spectrograph = _validate_spectrograph(spectrograph)
    filename = _BSPEC_HDF_FILENAME if spectrograph == "BSPEC" else _RSPEC_HDF_FILENAME
    return download_gdrive_file(filename, output_dir=os.path.join(get_cache_dir(), "zemax"))


def _read_zemax_hdf(hdf_model_path: str) -> dict:
    """
    Read Zemax HDF model into nested dictionary structure for native simulation methods.

    Parameters
    ----------
    hdf_model_path : str
        Path to the Zemax HDF model file.

    Returns
    -------
    dict
        Nested dictionary containing Zemax model data.
        Expected input HDF structure:
            CCD_1/Spectrograph with attributes: blaze, gpmm
            CCD_1/fiber_#/order# datasets and psf_order_# groups
            CCD_1 with attributes: Nx, Ny, pixelsize (microns)
            order# datasets: trace samples with fields translation_x, translation_y and wavelength (and rotation, scale_x, scale_y, shear, which are not read)
            psf_order_# groups: datasets named wavelength_# with 2D PSF stamps with dataSpacing attribute for sampling in microns
        Output dictionary structure:
        {
            "Ncols": int,
            "Nrows": int,
            "pixel_size": float,
            "blaze_angle": float,
            "groove_spacing": float,
            1: {
                59: {
                    "x": ndarray (col, from translation_x),
                    "y": ndarray (row, from translation_y),
                    "xy_wavelengths": ndarray (from wavelength),
                    "psf_wavelengths": ndarray,
                    "psf_stamps": ndarray,
                    "psf_data_spacing": float
                },
                ...
            },
            2: { ... },
            3: { ... }
        }
    """

    with h5py.File(hdf_model_path, "r") as hdf_data:
        ccd1_data = hdf_data["CCD_1"]

        zemax_data = {
            "Ncols": ccd1_data.attrs["Nx"],
            "Nrows": ccd1_data.attrs["Ny"],
            "pixel_size": ccd1_data.attrs["pixelsize"],
            "blaze_angle": ccd1_data["Spectrograph"].attrs["blaze"],
            "groove_spacing": ccd1_data["Spectrograph"].attrs["gpmm"],
        }

        for key in ccd1_data:
            if "fiber" in key:
                fiber = int(key.replace("fiber_", ""))
                zemax_data[fiber] = _read_fiber(ccd1_data[key])

        return zemax_data


def _read_fiber(fiber_group: h5py.Group) -> dict:
    """
    Read one fiber group into {order: trace and PSF data}, with integer orders.
    """

    fiber_dict = {}

    # Create order placeholders (non-PSF groups)
    for key in fiber_group:
        if "psf" not in key:
            order = int(key.replace("order", ""))
            fiber_dict[order] = {}

    # Fill in data for each entry
    for key in fiber_group:
        if "psf_order_" in key:
            _read_order_psfs(key, fiber_group[key], fiber_dict)
        else:
            _read_order_trace(key, fiber_group[key], fiber_dict)

    return fiber_dict


def _read_order_psfs(
    key: str,
    group: h5py.Group,
    fiber_dict: dict,
) -> None:
    """
    Read the PSF stamps of a group like 'psf_order_59' into fiber_dict[order].
    """
    order = int(key.replace("psf_order_", ""))
    wavelengths = np.array([float(k.replace("wavelength_", "")) for k in group])
    stamps = np.array([group[k][()] for k in group])
    fiber_dict[order]["psf_wavelengths"] = wavelengths
    fiber_dict[order]["psf_stamps"] = stamps
    fiber_dict[order]["psf_data_spacing"] = [group[k].attrs["dataSpacing"] for k in group][0]


def _read_order_trace(
    key: str,
    dataset: h5py.Dataset,
    fiber_dict: dict,
) -> None:
    """
    Read a trace dataset like 'order99' into fiber_dict[order], storing its translation_x, translation_y
    and wavelength fields as x (col), y (row) and xy_wavelengths.
    """
    order = int(key.replace("order", ""))
    fiber_dict[order]["xy_wavelengths"] = dataset["wavelength"]
    fiber_dict[order]["x"] = dataset["translation_x"]
    fiber_dict[order]["y"] = dataset["translation_y"]
