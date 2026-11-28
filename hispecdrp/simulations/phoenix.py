from ftplib import FTP
from pathlib import Path
import logging
import os

import astropy.units as u
from astropy.config import get_cache_dir_path
from astropy.io import fits
import numpy as np
import progressbar

__all__ = ["get_phoenix_spectrum"]


_PHOENIX_FTP_HOST = "phoenix.astro.physik.uni-goettingen.de"
_PHOENIX_FTP_ROOT = (
    "/v2.0/HiResFITS/PHOENIX-ACES-AGSS-COND-2011"
)
_PHOENIX_WAVELENGTH_FILENAME = (
    "WAVE_PHOENIX-ACES-AGSS-COND-2011.fits"
)

_FTP_TIMEOUT = 60
_FTP_BLOCKSIZE = 1024 * 1024

_DEFAULT_PARAMS = {
    "teff": 3000,
    "logg": 4.5,
    "metallicity": 0.0,
    "alpha": 0.0,
}

_PHOENIX_TEFF = np.concatenate([
    np.arange(2300, 7100, 100),
    np.arange(7000, 12200, 200),
])
_PHOENIX_LOGG = np.arange(0, 6.5, 0.5)
_PHOENIX_METALLICITY = np.concatenate([
    np.arange(-4, -1, 1),
    np.arange(-2, 1.5, 0.5),
])
_PHOENIX_ALPHA = np.arange(-0.2, 1.4, 0.2)


def _download_phoenix_file(
    remote_directory: str,
    filename: str,
    output_path: Path,
    use_cached: bool = True,
) -> Path:
    """Download a PHOENIX FITS file directly to its destination."""
    if use_cached and output_path.exists():
        logging.info("Using cached PHOENIX file: %s", output_path)
        return output_path

    temporary_path = output_path.with_name(output_path.name + ".part")

    widgets = [
        f"Downloading {filename}: ",
        progressbar.Percentage(),
        " ",
        progressbar.Bar(),
        " ",
        progressbar.DataSize(),
        " ",
        progressbar.AdaptiveTransferSpeed(),
        " ",
        progressbar.ETA(),
    ]

    logging.info("Connecting to PHOENIX FTP server for %s", filename)

    try:
        with FTP(_PHOENIX_FTP_HOST, timeout=_FTP_TIMEOUT) as ftp:
            ftp.login()
            ftp.set_pasv(True)
            ftp.cwd(remote_directory)
            ftp.voidcmd("TYPE I")

            file_size = ftp.size(filename)
            if file_size is None:
                raise RuntimeError(
                    f"Could not determine remote file size: {filename}"
                )

            bar = progressbar.ProgressBar(
                max_value=file_size,
                widgets=widgets,
            ).start()

            bytes_received = 0

            try:
                with temporary_path.open("wb") as output_file:

                    def write_block(block):
                        nonlocal bytes_received
                        output_file.write(block)
                        bytes_received += len(block)
                        bar.update(bytes_received)

                    ftp.retrbinary(
                        f"RETR {filename}",
                        write_block,
                        blocksize=_FTP_BLOCKSIZE,
                    )

                if bytes_received != file_size:
                    raise IOError(
                        f"Incomplete PHOENIX download: received "
                        f"{bytes_received:,} of {file_size:,} bytes."
                    )

                bar.finish()

            except Exception:
                # Do not finish the progress bar for a failed transfer.
                raise

        # Atomic rename; no second copy of the downloaded data.
        temporary_path.replace(output_path)

    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    logging.info("Downloaded PHOENIX file: %s", output_path)
    return output_path


def download_phoenix(
    params: dict = _DEFAULT_PARAMS,
    output_dir: str | Path | None = None,
    use_cached: bool = True,
) -> Path:
    """Download a PHOENIX-ACES spectrum and its shared wavelength grid.

    Parameters
    ----------
    params : dict, optional
        Model parameters:
        - teff : Effective temperature (K).
        - logg : Surface gravity (cgs).
        - metallicity : Metallicity [Fe/H].
        - alpha : Alpha enhancement [alpha/Fe].

    output_dir : path-like, optional
        Output directory. Defaults to HISPECDRP_PHOENIX_DIR, or to
        ``hispecdrp/phoenix`` in the astropy cache directory if that is unset.

    use_cached : bool, optional
        If True, reuse existing local files. Otherwise, download both
        the spectrum and wavelength grid again.

    Returns
    -------
    Path
        Path to the downloaded FITS spectrum.
    """
    params = {**_DEFAULT_PARAMS, **params}

    if output_dir is None:
        output_dir = os.environ.get("HISPECDRP_PHOENIX_DIR")

    if output_dir is None:
        output_dir = get_cache_dir_path() / "hispecdrp" / "phoenix"

    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Select the nearest available grid points.
    teff = float(
        _PHOENIX_TEFF[
            np.argmin(np.abs(_PHOENIX_TEFF - params["teff"]))
        ]
    )
    logg = float(
        _PHOENIX_LOGG[
            np.argmin(np.abs(_PHOENIX_LOGG - params["logg"]))
        ]
    )
    metallicity = float(
        _PHOENIX_METALLICITY[
            np.argmin(
                np.abs(_PHOENIX_METALLICITY - params["metallicity"])
            )
        ]
    )
    alpha = float(
        _PHOENIX_ALPHA[
            np.argmin(np.abs(_PHOENIX_ALPHA - params["alpha"]))
        ]
    )

    # Construct the native PHOENIX directory and filename.
    z_sign = "+" if metallicity > 0.25 else "-"
    alpha_sign = "+" if alpha > 0.1 else "-"

    directory_term = f"Z{z_sign}{abs(metallicity):1.1f}"
    metallicity_term = f"{z_sign}{abs(metallicity):1.1f}"

    if alpha != 0:
        alpha_term = f"Alpha={alpha_sign}{abs(alpha):1.2f}"
        directory_term += "." + alpha_term
        metallicity_term += "." + alpha_term + "."
    else:
        metallicity_term += "."

    filename = (
        f"lte{teff:05.0f}-{logg:1.2f}"
        f"{metallicity_term}"
        "PHOENIX-ACES-AGSS-COND-2011-HiRes.fits"
    )

    # Download the shared wavelength grid.
    wavelength_path = output_dir / _PHOENIX_WAVELENGTH_FILENAME
    _download_phoenix_file(
        "/v2.0/HiResFITS",
        _PHOENIX_WAVELENGTH_FILENAME,
        wavelength_path,
        use_cached=use_cached,
    )

    # Download the requested spectrum.
    output_path = output_dir / filename
    _download_phoenix_file(
        f"{_PHOENIX_FTP_ROOT}/{directory_term}",
        filename,
        output_path,
        use_cached=use_cached,
    )

    return output_path


def get_phoenix_spectrum(
    params: dict = _DEFAULT_PARAMS,
    output_dir: str | Path | None = None,
    use_cached: bool = True,
) -> tuple[u.Quantity, u.Quantity]:
    """
    Retrieve a PHOENIX spectrum with its wavelength grid.

    Returns
    -------
    tuple of astropy.units.Quantity
        Wavelength in microns and flux in the native PHOENIX units.

    Notes
    -----
    Future versions may consider rotational broadening with
        https://github.com/k-sriram/rotins
    """
    spectrum_path = download_phoenix(
        params=params,
        output_dir=output_dir,
        use_cached=use_cached,
    )

    wavelength_path = spectrum_path.parent / _PHOENIX_WAVELENGTH_FILENAME

    with fits.open(wavelength_path, memmap=False) as hdul:
        wavelength = np.asarray(hdul[0].data, dtype=float) * u.Angstrom

    with fits.open(spectrum_path, memmap=False) as hdul:
        flux = np.asarray(hdul[0].data, dtype=float)

    wavelength = wavelength.to(u.micron)

    # PHOENIX flux is stored per unit wavelength in erg/s/cm^3.
    flux = flux * (u.erg / (u.s * u.cm**3))

    return wavelength, flux