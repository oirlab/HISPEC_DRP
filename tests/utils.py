import json
import os
import shutil
from pathlib import Path

import numpy as np
import yaml
from hispecdrp import datamodels
from hispecdrp.simulations.utr import create_ramp
from hispecdrp.simulations.simulate_rate_map import SimulateRateMap
from hispecdrp.simulations.simulate_cals import make_hispec_cals


def repo_root() -> Path:
    """Repository root (parent of ``tests/``)."""
    return Path(__file__).resolve().parents[1]


# Fixed epoch for cal-db / sim metadata in tests: inside IERS leap-second tables
# so Astropy/ERFA does not emit "dubious year" warnings (unlike Time.now() in 2026+
# or packaged wavesol placeholder MJD 0 / 1858-11-17).
SAFE_TEST_MJD = 60000.0  # 2023-02-25 UTC


def save_config_yaml(config_dict : dict, config_path : str):
    with open(config_path, 'w') as f:
        yaml.dump(config_dict, f)


def make_ramp_model(
    source : np.array,
    meta : dict | None = None,
    **kwargs
) -> datamodels.RampModel:
    ramp_data = create_ramp(
        source=source,
        **kwargs,
    )
    ramp_model = datamodels.RampModel(
        data=ramp_data['data'],
        dq=np.zeros(ramp_data['data'].shape[1:], dtype=np.uint32),
        dq_raw=np.zeros(ramp_data['data'].shape, dtype=np.uint8),
        meta={**(meta or {}), **ramp_data['meta']},
    )
    return ramp_model


def fast_ccf_orders(spectrograph: str) -> list[int]:
    """Three mid-band echelle orders for fast RV-recovery unit tests."""
    from hispecdrp.datamodels import hispec_config

    orders = list(hispec_config.HISPECConfig.get_order_list(spectrograph))
    if len(orders) <= 3:
        return orders
    mid = len(orders) // 2
    return [orders[mid - 1], orders[mid], orders[mid + 1]]


########################################
#### Persistent simulated cal DB ####
########################################
# The cal DB shared across the pytest suite. ``pytest_sessionstart`` in ``tests/conftest.py``
# points the calibration store at it and builds it with `make_cal_db` for tests marked cal_db.
# The calibrations themselves come from `hispecdrp.simulations.simulate_cals.make_hispec_cals`.

CAL_DB_CACHE = 'KOA_CALIBRATION_CACHE'
CAL_DB_INPUTS = 'inputs'
CAL_DB_MANIFEST = 'manifest.json'


def _map_paths(paths, func):
    if isinstance(paths, dict):
        return {k: _map_paths(v, func) for k, v in paths.items()}
    if isinstance(paths, list):
        return [_map_paths(v, func) for v in paths]
    return func(paths)


def _all_paths(paths) -> list[str]:
    out = []
    _map_paths(paths, out.append)
    return out


def load_cal_db(root: str) -> dict | None:
    """Return the paths of a complete cal DB at root, or None if it is missing or incomplete."""
    manifest_path = os.path.join(root, CAL_DB_MANIFEST)
    if not os.path.isfile(manifest_path):
        return None
    with open(manifest_path) as f:
        paths = _map_paths(json.load(f), lambda p: os.path.join(root, p))
    if not all(os.path.isfile(p) for p in _all_paths(paths)):
        return None
    return paths


def get_cal_db_paths() -> dict | None:
    """Paths of the cal DB that KOA_CALIBRATION_CACHE points at (``{spectrograph: {name: path}}``), or None."""
    cache = os.getenv('KOA_CALIBRATION_CACHE')
    if not cache:
        return None
    return load_cal_db(os.path.dirname(os.path.normpath(cache)))


def make_cal_db(root: str) -> dict:
    """Build the cal DB at root, replacing any previous one there, and write its manifest last.

    Only the cache, inputs and manifest under root are removed, never anything else in root.
    Expects KOA_CALIBRATION_CACHE to point at ``<root>/KOA_CALIBRATION_CACHE``.
    """
    for name in (CAL_DB_MANIFEST, CAL_DB_CACHE, CAL_DB_INPUTS):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.isfile(path):
            os.remove(path)
    paths = make_hispec_cals(os.path.join(root, CAL_DB_INPUTS))
    with open(os.path.join(root, CAL_DB_MANIFEST), 'w') as f:
        json.dump(_map_paths(paths, lambda p: os.path.relpath(p, root)), f, indent=2)
    return paths