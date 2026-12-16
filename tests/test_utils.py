from pathlib import Path

import numpy as np
import yaml
from hispecdrp import datamodels
from hispecdrp.simulations.utr import create_ramp


def repo_root() -> Path:
    """Repository root (parent of ``tests/``)."""
    return Path(__file__).resolve().parents[1]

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
