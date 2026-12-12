import logging
import os

import gdown
import requests

__all__ = ['GDRIVE_FILE_IDS', 'download_gdrive_file']

logger = logging.getLogger(__name__)

# Google Drive file ID of each file that download_gdrive_file can fetch, keyed by the name the file is
# saved under. The Drive files must be shared as "Anyone with the link".
GDRIVE_FILE_IDS = {
    # Zemax HDF models of the spectrographs (traces and PSFs), read by simulations/simulate_rate_map.py
    'HISPEC_yJ_20231006A-1_all_traces.hdf': '1ShJPuYqRV6j70EgtcX9kY1eGQw2l14Ho',  # BSPEC
    'HISPEC_HK_20231006B-1_all_traces.hdf': '1Cb2V_4vpVbvnvPd5hd9g3QCLIAGtcNCT',  # RSPEC
}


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
