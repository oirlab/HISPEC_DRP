"""Tests for the barycenter correction primitive."""

from hispecdrp import datamodels
from hispecdrp.primitives import BarycenterCorrectionPrimitive
from hispecdrp.primitives.barycenter_correction.barycenter_corr import (
    BarycorrpyStarData,
    calc_barycenter_corrections,
    calc_solar_barycenter_corrections,
)
from hispecdrp.primitives.utils import get_stellar_data_gaia_from_source_id


# Gaia DR3 source ID of GJ 699 (Barnard's star)
GJ699_GAIA_ID = "4472832130942575872"


def _test_barycorr_star():
    """Checks that the BERV of GJ 699 is barycorrpy's BERV for its Gaia astrometry at the exposure mid-point."""
    mjd_mid = 60577.0

    # One Gaia query. The model is made without target_gaia_id, so it looks nothing up itself.
    gaia = get_stellar_data_gaia_from_source_id(GJ699_GAIA_ID)
    model = datamodels.L1Model(
        meta={
            "target_name": "GJ699",
            "mjd_mid": mjd_mid,
            "target_gaia_ra": gaia["ra"],
            "target_gaia_dec": gaia["dec"],
            "target_gaia_epoch": gaia["ref_epoch"],
            "target_gaia_rapm": gaia["pmra"],
            "target_gaia_decpm": gaia["pmdec"],
            "target_gaia_px": gaia["parallax"],
            "target_gaia_rvsys": gaia["radial_velocity"],
        },
    )

    output_model = BarycenterCorrectionPrimitive.call(model, save_result=False)

    # Gaia RVs are in km/s and barycorrpy takes m/s.
    star_data = BarycorrpyStarData(
        ra=gaia["ra"],
        dec=gaia["dec"],
        epoch=gaia["ref_epoch"],
        pm_ra=gaia["pmra"],
        pm_dec=gaia["pmdec"],
        px=gaia["parallax"],
        rvsys=gaia["radial_velocity"] * 1000,
    )
    mbjd, vel_bc = calc_barycenter_corrections(mjd_mid, star_data, observatory="Keck-II")

    assert output_model.meta.target_barycentric_velocity == vel_bc[0]
    for fiber in range(1, model.num_fibers + 1):
        bc_table = getattr(output_model, f"barycorr_fib{fiber}")
        assert bc_table["MJDUTC"][0] == mjd_mid
        assert bc_table["MBJD"][0] == mbjd[0]
        assert bc_table["BERV"][0] == vel_bc[0]


def test_barycorr_solar():
    """Checks that a target named Sun gets barycorrpy's solar BERV at the exposure mid-point."""
    mjd_mid = 60577.0
    model = datamodels.L1Model(
        meta={"target_name": "Sun", "mjd_mid": mjd_mid, "object_fiber1": "SCIENCE"},
    )

    output_model = BarycenterCorrectionPrimitive.call(model, save_result=False)

    mbjd, vel_bc = calc_solar_barycenter_corrections(mjd_mid, observatory="Keck-II")
    assert output_model.meta.target_barycentric_velocity == vel_bc[0]
    assert output_model.barycorr_fib1["MBJD"][0] == mbjd[0]
    assert output_model.barycorr_fib1["BERV"][0] == vel_bc[0]


def test_barycorr_preset_berv():
    """Checks that a BERV already in the metadata is kept and not replaced by barycorrpy's."""
    mjd_mid = 60577.0
    model = datamodels.L1Model(
        meta={
            "target_name": "GJ699",
            "mjd_mid": mjd_mid,
            "target_barycentric_velocity": 1244.0,
            "object_fiber1": "SCIENCE",
        },
    )

    output_model = BarycenterCorrectionPrimitive.call(model, save_result=False)

    assert output_model.meta.target_barycentric_velocity == 1244.0
    assert output_model.barycorr_fib1["BERV"][0] == 1244.0


def test_stellar_rv_reads_vel_bc_and_gaia_rv_from_meta():
    """The stellar RV primitive falls back to the metadata for vel_bc and ccf_input_velocity when they are unset."""
    from hispecdrp.primitives import StellarRVCCFPrimitive

    model = datamodels.L2Model(
        meta={"target_gaia_rvsys": -2.5, "target_barycentric_velocity": 1244.0},
    )
    empty_model = datamodels.L2Model()

    prim = StellarRVCCFPrimitive(model, do_fibers=["1"])
    assert prim.get_barycentric_velocity(model) == 1244.0
    assert prim.get_initial_velocity(model) == -2500.0
    assert prim.get_barycentric_velocity(empty_model) == 0.0
    assert prim.get_initial_velocity(empty_model) == 0.0

    prim = StellarRVCCFPrimitive(model, do_fibers=["1"], vel_bc=0.0, ccf_input_velocity=0.0)
    assert prim.get_barycentric_velocity(model) == 0.0
    assert prim.get_initial_velocity(model) == 0.0
