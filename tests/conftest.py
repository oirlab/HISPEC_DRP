import glob
import os

import pytest


# Stray pipeline products that some tests write into the process cwd (often the repo root).
_REPO_ROOT_STRAY_GLOBS = (
    "HB.*.fits",
    "HR.*.fits",
    "simulated_ramp.fits",
    "rate_map.fits",
)


def pytest_addoption(parser):
    parser.addoption(
        "--remake-test-cals",
        action="store_true",
        default=False,
        help=(
            "Rebuild the simulated calibrations in test_calibrations/BSPEC/ and test_calibrations/RSPEC/ "
            "of the HISPEC DRP cache (the zemax_cals fixture) even if they are all there."
        ),
    )


def pytest_sessionfinish(session, exitstatus):
    # Always scrub repo-root litter, including interrupted / failed sessions.
    _cleanup_repo_root_stray_fits()


def _cleanup_repo_root_stray_fits() -> None:
    """Remove known test-generated FITS left in the repository root."""
    # conftest lives in tests/; repo root is one level up
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for pattern in _REPO_ROOT_STRAY_GLOBS:
        for path in glob.glob(os.path.join(root, pattern)):
            try:
                os.remove(path)
            except OSError:
                pass


@pytest.fixture(scope="session")
def zemax_cals(pytestconfig):
    """Returns the file paths of the simulated calibrations of `get_zemax_sim_cal_paths` for BSPEC
    and RSPEC, keyed by spectrograph and then by name (``'tracepos'``, ``'traceprof'``,
    ``'fiberflat'``, ``'zemax_wavesol'``, ``'lfc_wavesol_L0'``, ``'lsf'`` and the stage 0 cals), as in ``zemax_cals['BSPEC']['tracepos']``.

    They are built and saved in ``test_calibrations/<spectrograph>/`` of the HISPEC DRP cache the
    first time, and reused in later sessions unless one is missing or --remake-test-cals is given.
    """
    from hispecdrp.simulations.simulate_cals import get_zemax_sim_cal_paths

    remake = pytestconfig.getoption("--remake-test-cals")
    return {
        "BSPEC": get_zemax_sim_cal_paths("BSPEC", remake=remake),
        "RSPEC": get_zemax_sim_cal_paths("RSPEC", remake=remake),
    }
