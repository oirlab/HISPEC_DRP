import os

from astropy.config import get_cache_dir_path


__all__ = ["get_cache_dir", "get_calibration_cache_dir"]


def get_cache_dir() -> str:
    """
    Returns the root directory of the HISPEC DRP cache.

    The root is the ``HISPECDRP_CACHE`` environment variable when it is set, and
    ``<astropy cache>/hispecdrp`` otherwise. It holds the subdirectories
    ``calibrations/``, ``line_masks/``, ``phoenix/``, ``resources/``, ``test_data/``, ``test_cal_db/`` and ``test_calibrations/``.

    Returns
    -------
    str
        The cache root directory. It is not created here.
    """
    path = os.environ.get("HISPECDRP_CACHE")
    if path:
        return os.path.expanduser(path)
    return os.path.join(get_cache_dir_path(), "hispecdrp")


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
    path = os.environ.get("KOA_CALIBRATION_CACHE")
    if path:
        return os.path.expanduser(path)
    return os.path.join(get_cache_dir(), "calibrations")


def get_phoenix_cache_dir() -> str:
    """
    Returns the directory of the local PHOENIX model cache.

    The directory is the ``PHOENIX_CACHE`` environment variable when it is
    set, and ``phoenix/`` under `get_cache_dir` otherwise.

    Returns
    -------
    str
        The PHOENIX cache directory. It is not created here.
    """
    path = os.environ.get("PHOENIX_CACHE")
    if path:
        return os.path.expanduser(path)
    return os.path.join(get_cache_dir(), "phoenix")


def get_test_cal_db_cache_dir() -> str:
    """
    Returns the directory of the local test calibration database cache.

    The default is ``<HISPECDRP_CACHE>/test_cal_db/`` under `get_cache_dir`.

    Returns
    -------
    str
        The calibration cache directory. It is not created here.
    """
    return os.path.join(get_cache_dir(), "test_cal_db")
