import logging
import os

import gdown
import requests

__all__ = ['download_gdrive_file']

logger = logging.getLogger(__name__)


def download_gdrive_file(
    url: str,
    output_dir: str,
    use_cached: bool = True
) -> str | None:
    """
    Downloads a file from Google Drive to a directory. This needs an internet connection, even if the file is cached.

    Parameters
    ----------
    url : str
        The Google Drive URL of the file.
    output_dir : str
        The directory to save the file in.
    use_cached : bool, optional
        If True, an existing copy of the file is returned without downloading it again.

    Returns
    -------
    str or None
        The path to the file, or None if the download fails.
    """
    try:
        return gdown.download(
            url,
            output=os.path.join(output_dir, ''),
            resume=use_cached,
            quiet=False
        )
    except (requests.RequestException, gdown.exceptions.DownloadError) as e:
        logger.warning("Could not download %s to %s: %s", url, output_dir, e)
        return None
