import logging
import os

import gdown
import requests

from .cache import get_cache_dir

__all__ = ['GDRIVE_FILE_IDS', 'download_gdrive_file', 'get_resource_cache_dir', 'get_resource_path']

logger = logging.getLogger(__name__)

# Google Drive file ID of each file that download_gdrive_file can fetch, keyed by the name the file is
# saved under. The Drive files must be shared as "Anyone with the link".
GDRIVE_FILE_IDS = {
    # Zemax HDF models of the spectrographs (traces and PSFs), read by simulations/simulate_rate_map.py
    'HISPEC_yJ_20231006A-1_all_traces.hdf': '1ShJPuYqRV6j70EgtcX9kY1eGQw2l14Ho',  # BSPEC
    'HISPEC_HK_20231006B-1_all_traces.hdf': '1Cb2V_4vpVbvnvPd5hd9g3QCLIAGtcNCT',  # RSPEC

    # The files below are in the HISPECDRP_Resources Drive folder and are fetched with get_resource_path.

    # 2MASS J, H and K relative spectral responses (Cohen et al. 2003, AJ 126, 1090); wavelength (Angstrom)
    # and transmission. Read by fetch_svo_2mass_filter in utils/photometry.py, which converts to microns.
    '2MASS.J.dat': '1c0KhRi_906T0LfDB_2wwI9xhz5pGiMVC',
    '2MASS.H.dat': '1Yk7JAeOMNE-gBDoLPYka-91QM0fivt-4',
    '2MASS.K.dat': '1Org3goJOQPE4sqkzHyvvWOkGQvUKPKi4',

    # HISPEC end-to-end throughput models (telescope and instrument, without the blaze) for NGS or LGS
    # adaptive optics. CSV columns are wavelength (nm, 900-2600) and transmission. Read by
    # simulations/throughput.py, which converts to microns; used only for simulations.
    'transmission_total_BSPEC_endTOend_LGS_woBlaze.txt': '1rLH2EY1DpI9x3pkkZjqCoY1r29eWQNBT',
    'transmission_total_BSPEC_endTOend_NGS_woBlaze.txt': '1McQgE7BX2QNaVb9U8rMmA0egB1jb7Oyq',
    'transmission_total_RSPEC_endTOend_LGS_woBlaze.txt': '1vJDagooeSwTBF0UzLIJTaRjq-ELHd8YZ',
    'transmission_total_RSPEC_endTOend_NGS_woBlaze.txt': '1boEyi6cpFAnTnZyj_LKIw9YVTnzo0z2v',

    # JPL FTS transmission spectra of the HISPEC gas cells (session B0215, the "a" scan of each cell and
    # the no-cell scan). Read by read_gascell_fts in primitives/wavesol/gascell_utils.py.
    'B0215.HISPEC.gascells.JPL-FTS.h5': '1UPRLrjdOoql5j-UT-nLTQqqw2imEnfpW',

    # Uranium hollow cathode lamp line list (Redman et al., ApJS), in CDS machine-readable format. Read by
    # _read_linelist in primitives/line_fitting/fit_hcl_lines_primitive.py.
    'HCL_lines_nir.txt': '1NcE0atvtfcVTJs4SQeleyql0OuhH2oTX',

    # Mauna Kea atmosphere models from Gemini Observatory
    # (https://www.gemini.edu/sciops/ObsProcess/obsConstraints/atm-models/); cite Lord (1992) and
    # acknowledge Gemini Observatory.
    # Zenith transmission; wavelength (microns) and transmission. The default telluric model in
    # primitives/telluric_correction/telluric_models.py.
    'mktrans_zm_10_10.dat': '1Tgn0msxaGUJejXp8UKtBSrm_jeH6ZMUL',
    # Sky background; wavelength (nm) and ph/s/m^2/arcsec^2/nm. Read by utils/sky.py for
    # simulations, which converts to microns.
    'mk_skybg_zm_1.0_1.0_ph.dat': '1NF1aF5grbJgqUnQdwa4UkJEFYm4TBgZa',
}


def get_resource_cache_dir() -> str:
    """
    Returns the directory that resource files from Google Drive are cached in.

    The directory is ``resources/`` under `~hispecdrp.utils.cache.get_cache_dir`.

    Returns
    -------
    str
        The resource cache directory. It is not created here.
    """
    return os.path.join(get_cache_dir(), 'resources')


def get_resource_path(filename: str) -> str | None:
    """
    Returns the path to a resource file in the cache, downloading it from Google Drive first if it is not there.

    Parameters
    ----------
    filename : str
        The name of the file, which must be a key of ``GDRIVE_FILE_IDS``.

    Returns
    -------
    str or None
        The path to the file in `get_resource_cache_dir`, or None if the download fails.
    """
    return download_gdrive_file(filename, output_dir=get_resource_cache_dir())


def download_gdrive_file(
    filename: str,
    output_dir: str,
    use_cached: bool = True
) -> str | None:
    """
    Downloads a file from Google Drive into a directory and returns its path.

    The file's Drive ID is looked up by its name in ``GDRIVE_FILE_IDS``, and the file is saved under
    that name. A copy that is already in the directory is returned without contacting Google Drive,
    so cached files need no internet connection.

    Parameters
    ----------
    filename : str
        The name of the file, which must be a key of ``GDRIVE_FILE_IDS``.
    output_dir : str
        The directory to save the file in. It is created if it does not exist.
    use_cached : bool, optional
        If True, an existing copy of the file is returned without downloading it again.

    Returns
    -------
    str or None
        The path to the file, or None if the download fails.
    """
    path = os.path.join(output_dir, filename)
    if use_cached and os.path.isfile(path):
        return path
    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_IDS[filename]}"
    os.makedirs(output_dir, exist_ok=True)
    try:
        return gdown.download(url, output=path, quiet=False)
    except (requests.RequestException, gdown.exceptions.DownloadError) as e:
        logger.warning("Could not download %s from %s to %s: %s", filename, url, output_dir, e)
        return None
