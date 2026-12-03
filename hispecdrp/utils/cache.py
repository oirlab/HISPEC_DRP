import os
from pathlib import Path

from astropy.config import get_cache_dir_path

__all__ = ['get_cache_dir', 'get_calibration_cache_dir']


def get_cache_dir() -> Path:
    """
    Returns the root directory of the HISPEC DRP cache.

    The root is the ``HISPECDRP_CACHE`` environment variable when it is set, and
    ``<astropy cache>/hispecdrp`` otherwise. It holds the subdirectories
    ``calibrations/``, ``phoenix/``, ``test_data/``, ``test_cal_db/`` and ``logs/``.

    Returns
    -------
    Path
        The cache root directory. It is not created here.
    """
    path = os.environ.get('HISPECDRP_CACHE')
    if path:
        return Path(path).expanduser()
    return get_cache_dir_path() / 'hispecdrp'


def get_calibration_cache_dir() -> str:
    """
    Returns the directory of the local KOA calibration cache.

    The directory is the ``KOA_CALIBRATION_CACHE`` environment variable when it is
    set, and ``calibrations/`` under `get_cache_dir` otherwise.

    Returns
    -------
    str
        The calibration cache directory. It is not created here.
    """
    path = os.environ.get('KOA_CALIBRATION_CACHE')
    if path:
        return os.path.expanduser(path)
    return str(get_cache_dir() / 'calibrations')
