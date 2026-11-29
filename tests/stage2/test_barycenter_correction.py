"""Tests for barycenter correction helpers and BERV plumbing.
"""
import pytest

from hispecdrp import datamodels
from hispecdrp.primitives import BarycenterCorrectionPrimitive
import numpy as np

from hispecdrp.primitives.utils import (
    get_stellar_data_gaia_from_source_id,
)

# HD 189733
source_params = {
    "source_id": '1827242816201846144',
    "ra": 300.1821218062407,  # degrees
    "dec": 22.709741105168273,  # degrees
    "pm_ra": -3.208,  # mas/yr
    "pm_dec": -250.323,  # mas/yr
    "epoch": 2000.0,
}

@pytest.mark.slow
def test_calc_barycorr(tmp_path, datadir):
    """Live Gaia lookup + barycorrpy (can stall when VizieR mirrors fail)."""
    mjd_utc = 49254.5
    star_data = get_stellar_data_gaia_from_source_id(source_id=source_params["source_id"])
    meta = {
        'target_name': 'HD189733',
        'target_gaia_id' : '1827242816201846144',
        'target_gaia_ra': star_data['ra'],
        'target_gaia_dec': star_data['dec'],
        'target_gaia_epoch': star_data["ref_epoch"],
        'target_gaia_rapm': star_data["pmra"],
        'target_gaia_decpm': star_data["pmdec"],
        'target_gaia_px': star_data["parallax"],
        'target_gaia_rvsys': star_data["radial_velocity"],
        'mjd_mid' : mjd_utc,
    }
    input_model = datamodels.L2Model(meta=meta)
    num_orders = len(input_model.make_order_vec())
    npix = 4096
    input_model.spec_fib1 = np.zeros((num_orders, npix), dtype=np.float64)
    input_model.spec_err_fib1 = np.ones((num_orders, npix), dtype=np.float64)
    input_model.spec_dq_fib1 = np.zeros((num_orders, npix), dtype=np.uint32)
    input_model.mid_time_fib1 = np.full((num_orders, npix), mjd_utc, dtype=np.float64)

    output_model = BarycenterCorrectionPrimitive.call(input_model)

    bc_table = output_model.barycorr_fib1
    assert bc_table is not None
    assert len(bc_table) == 1
    mjdutc_out = bc_table['MJDUTC'][0]
    mbjd_out = bc_table['MBJD'][0]
    berv_out = bc_table['BERV'][0]

    assert mjdutc_out == mjd_utc
    assert 0.001 < abs(mbjd_out - mjd_utc) < 0.01
    assert -30_000 < berv_out < 30_000


def test_force_berv_m_s_skips_barycorrpy():
    """Simulated exposures can stamp BERV exactly without calling barycorrpy, in the table and the metadata."""
    mjd_utc = 60577.0
    meta = {
        "target_name": "sim_rv0",
        "force_berv_m_s": 1244.0,
        "mjd_mid": mjd_utc,
    }
    input_model = datamodels.L2Model(meta=meta)
    num_orders = len(input_model.make_order_vec())
    npix = 64
    input_model.spec_fib1 = np.zeros((num_orders, npix), dtype=np.float64)
    input_model.spec_err_fib1 = np.ones((num_orders, npix), dtype=np.float64)
    input_model.spec_dq_fib1 = np.zeros((num_orders, npix), dtype=np.uint32)
    input_model.mid_time_fib1 = np.full((num_orders, npix), mjd_utc, dtype=np.float64)

    output_model = BarycenterCorrectionPrimitive.call(input_model)
    bc_table = output_model.barycorr_fib1
    assert bc_table is not None
    assert float(bc_table["BERV"][0]) == 1244.0
    assert float(bc_table["MJDUTC"][0]) == mjd_utc
    assert float(bc_table["MBJD"][0]) == mjd_utc
    assert output_model.meta.target_barycentric_velocity == 1244.0


def test_stellar_rv_reads_vel_bc_and_gaia_rv_from_meta():
    """The stellar RV primitive falls back to the metadata for vel_bc and ccf_input_velocity when they are unset."""
    from hispecdrp.primitives import StellarRVCCFPrimitive
    from hispecdrp.utils.physical_constants import C_M_S

    model = datamodels.L2Model(meta={"target_gaia_rvsys": -2.5, "target_barycentric_velocity": 1244.0})
    empty_model = datamodels.L2Model()

    prim = StellarRVCCFPrimitive(model, do_fibers=["1"])
    assert prim.get_vel_bc(model) == 1244.0
    assert prim.get_zb(model) == 1244.0 / C_M_S
    assert prim.get_ccf_input_velocity(model) == -2500.0
    assert prim.get_vel_bc(empty_model) == 0.0
    assert prim.get_ccf_input_velocity(empty_model) is None

    prim = StellarRVCCFPrimitive(model, do_fibers=["1"], vel_bc=0.0, ccf_input_velocity=0.0)
    assert prim.get_vel_bc(model) == 0.0
    assert prim.get_ccf_input_velocity(model) == 0.0


@pytest.mark.slow
def test_calc_solar_barycenter_corrections(tmp_path, datadir):
    """Live Gaia lookup for SOLAR target barycorr."""
    mjd_utc = 49254.5
    star_data = get_stellar_data_gaia_from_source_id(source_id=source_params["source_id"])
    meta = {
        'target_name': 'SOLAR',
        'target_gaia_id' : '1827242816201846144',
        'target_gaia_ra': star_data['ra'],
        'target_gaia_dec': star_data['dec'],
        'target_gaia_epoch': star_data["ref_epoch"],
        'target_gaia_rapm': star_data["pmra"],
        'target_gaia_decpm': star_data["pmdec"],
        'target_gaia_px': star_data["parallax"],
        'target_gaia_rvsys': star_data["radial_velocity"],
        'mjd_mid' : mjd_utc,
    }
    input_model = datamodels.L2Model(meta=meta)
    num_orders = len(input_model.make_order_vec())
    npix = 4096
    input_model.spec_fib1 = np.zeros((num_orders, npix), dtype=np.float64)
    input_model.spec_err_fib1 = np.ones((num_orders, npix), dtype=np.float64)
    input_model.spec_dq_fib1 = np.zeros((num_orders, npix), dtype=np.uint32)
    input_model.mid_time_fib1 = np.full((num_orders, npix), mjd_utc, dtype=np.float64)

    output_model = BarycenterCorrectionPrimitive.call(input_model)

    bc_table = output_model.barycorr_fib1
    assert bc_table is not None
    assert len(bc_table) == 1
    mjdutc_out = bc_table['MJDUTC'][0]
    mbjd_out = bc_table['MBJD'][0]
    berv_out = bc_table['BERV'][0]

    assert mjdutc_out == mjd_utc
    assert 0.001 < abs(mbjd_out - mjd_utc) < 0.01
    assert -1000 < berv_out < 1000


@pytest.mark.slow
def test_calc_barycorr_with_simulated_spec_dq(tmp_path, datadir):
    """Regression: spec_dq==0 marks good pixels (see dqflags.GOOD). Live Gaia."""
    mjd_utc = 61211.5
    star_data = get_stellar_data_gaia_from_source_id(source_id=source_params["source_id"])
    meta = {
        'target_name': 'HD189733',
        'target_gaia_id': '1827242816201846144',
        'target_gaia_ra': star_data['ra'],
        'target_gaia_dec': star_data['dec'],
        'target_gaia_epoch': star_data["ref_epoch"],
        'target_gaia_rapm': star_data["pmra"],
        'target_gaia_decpm': star_data["pmdec"],
        'target_gaia_px': star_data["parallax"],
        'target_gaia_rvsys': star_data["radial_velocity"],
        'mjd_mid': mjd_utc,
        'telescope': 'Keck-II',
    }
    input_model = datamodels.L2Model(meta=meta)
    num_orders = len(input_model.make_order_vec())
    npix = 4096
    rng = np.random.default_rng(0)
    input_model.spec_fib1 = rng.normal(size=(num_orders, npix))
    input_model.spec_err_fib1 = rng.uniform(0.5, 2.0, size=(num_orders, npix))
    input_model.spec_err_fib1[0, :10] = np.nan
    input_model.spec_dq_fib1 = np.zeros((num_orders, npix), dtype=np.uint32)
    input_model.spec_dq_fib1[0, 100:200] = datamodels.DQ_FLAGS["DO_NOT_USE"]
    input_model.mid_time_fib1 = np.linspace(
        mjd_utc - 0.001, mjd_utc + 0.001, num=num_orders * npix
    ).reshape(num_orders, npix)

    output_model = BarycenterCorrectionPrimitive.call(input_model)
    bc_table = output_model.barycorr_fib1
    assert bc_table is not None
    assert np.isfinite(bc_table['MJDUTC'][0])
    assert abs(bc_table['MJDUTC'][0] - mjd_utc) < 0.01