from hispecdrp import datamodels
from hispecdrp.datamodels.meta_data import _merge_fiber_state
from hispecdrp.datamodels.utils import get_instrument_alias
import numpy as np

_DEFAULT_META = {
    'spectrograph' : 'BSPEC',
    'mjd_start' : 60577.0,
    'n_reads' : 2,
    'exposure_type' : 'SPEC',
}

def test_model_meta(tmp_path):

    model = datamodels.L1Model(meta=_DEFAULT_META)

    assert model.meta.instrument_name == 'HISPEC'
    assert model.meta.exposure_type == "SPEC"
    assert model.meta.spectrograph == _DEFAULT_META['spectrograph']
    assert model.meta.model_type == 'L1Model'
    assert model.meta.instrument_mode == 'YJHK'
    assert model.meta.n_reads == _DEFAULT_META['n_reads']

    model.meta.exposure_time = 10.0 # valid

    # Set invalid metadata
    try:
        model.meta.exposure_time = 'abc'
    except ValueError:
        pass
    else:
        raise RuntimeError("Invalid metadata was set.")

def test_primary_extensions(tmp_path):

    for model_class in datamodels.MODEL_REGISTER.values():
        
        if model_class in (
            datamodels.DataModel,
            datamodels.CalibrationModel
        ):
            continue

        model = model_class(meta=_DEFAULT_META)
        assert isinstance(model, model_class)
        pext = model.primary_extension_name
        if pext is not None and model.EXTENSIONS[pext].get('default') is not None:
            data = getattr(model, pext)
            assert data is not None, f"{model_class.__name__} primary extension {pext} is None."


def test_model_save_and_open(tmp_path):

    model1 = datamodels.L1Model(meta=_DEFAULT_META)

    filepath = model1.save(output_dir=tmp_path)
    assert model1._filepath == filepath

    model2 = datamodels.open(filepath)
    assert isinstance(model2, type(model1))
    assert model2.meta.mjd_start == _DEFAULT_META['mjd_start'] == model1.meta.mjd_start
    assert model2.meta.spectrograph == _DEFAULT_META['spectrograph'] == model1.meta.spectrograph


def test_merge_fiber_state_priority():
    assert _merge_fiber_state([]) == "NONE"
    assert _merge_fiber_state([None, None]) == "NONE"
    assert _merge_fiber_state(["NONE", "BLOCKED"]) == "BLOCKED"
    assert _merge_fiber_state(["BLOCKED", "SCIENCE", "NONE"]) == "SCIENCE"
    assert _merge_fiber_state(["SKY", "SCIENCE"]) == "SKY"


def test_get_instrument_alias():
    assert get_instrument_alias("HISPEC", spectrograph="BSPEC") == "HB"
    assert get_instrument_alias("HISPEC", spectrograph="rspec") == "HR"