# E2E simulation refactor (proposal, 2026-12-01)

Status: proposal only. Nothing has been changed yet. The open decisions are listed at the end.

## Summary

Replace the old end-to-end (E2E) simulation code with one short function built on `simulate_ramp`, `simulate_L0` and `simulate_L1`, using the simulated calibration DB (`simulate_cals.make_hispec_cals`) as the only source of calibrations. This removes about 12,600 lines, but four gaps have to be closed first.

## Current state

The Desktop script `~/Desktop/HISPEC_END2END_SIMS/rv_recovery_stage0.py` already runs the whole E2E chain in about 10 lines: `simulate_ramp` → `Stage0Pipeline` → `Stage1Pipeline` (with `lfc_wavesol`) → `BlazeCorrectionPrimitive` → stellar RV, with the calibrations taken from the cal DB that `KOA_CALIBRATION_CACHE` points at.

The old stack does the same job in about 12,600 lines:

| Module | Lines |
|---|---|
| `e2e_pipeline.py` | 4,759 |
| `simulate_up_the_ramp.py` | 3,089 |
| `e2e_support.py` | 1,153 |
| `rv_step_diagnostics.py` | 904 |
| `e2e_calibrations.py` | 733 |
| `ideal_spectrum_rv.py` | 617 |
| `simulate_spectra.py` | 613 |
| `e2e_gaia.py` | 324 |
| `sim_hdf_wavesol_packaging.py` | 245 |
| `run_e2e_sim.py` | 207 |

Most of that code chooses between calibration sources and simulation methods that the new code replaces:

- **Where calibrations come from:** a chain of KOA, then a user config, then simulated cals. With the cal DB, the source is chosen by pointing `KOA_CALIBRATION_CACHE` at it.
- **Where traces come from:** `E2EConfig.stage1_trace_source` picks pipeline, KOA or sim_hdf.
- **Which wavelength solution:** `E2EConfig.wavesol_source` picks packaged line-ZP, runtime line-ZP or HDF.
- **LFC simulation:** its own LFC painting and 2D Gaussian spot fitting, which `make_lfc_L0` plus `ProcessLFCPipeline` replace.
- **Fiberflat simulation:** its own fiberflat simulation, which `make_fiberflat_L0` replaces.

## Gaps to close before the old code can go

1. **BERV in L0s and ramps.** `simulate_L1` writes `meta.force_berv_m_s`, but `simulate_L0` and `simulate_ramp` don't (see `_make_meta` in `simulate_level0.py` and the metadata block in `simulate_ramp.py`). A Stage 2 run with `vel_bc ≠ 0` from an L0 or a ramp would then not get the injected BERV. Writing it the same way `simulate_L1` does closes this gap. It also settles the old E2E Doppler TODO (velocities added instead of composed), because the new simulators already use `doppler_shift_wave(vel_star, vel_bc)`.
2. **HDF helpers live in `e2e_pipeline.py`.** Production code imports `_load_hdf_model_data`, `_order_list` and `get_sim_hdf_trace_grids` from it:
   - `hispecdrp/primitives/spectral_extraction/iso_lambda_shear.py`
   - `hispecdrp/primitives/spectral_extraction/extract_spectroperfectionism.py`
   - `hispecdrp/simulations/simulate_level1.py` (`_get_blaze_parameters`)
   - `hispecdrp/simulations/lsf.py`

   They should move into `simulate_rate_map.py`, which already has `read_pyechelle_hdf`.
3. **A wavesol helper lives in `simulate_up_the_ramp.py`.** `hispecdrp/primitives/wavesol/gascell_wavesol_primitive.py` imports `stack_wavelength_solution_rows` from it. It needs a new home, or the primitive could build its rows the way `simulate_cals.make_zemax_wavesol` does.
4. **The docs still use the old path.** `docs/source/simulations/basic_usage.rst` and `docs/source/quickstart/create_simulations.rst` use `run_e2e_simulation` and `run_pipeline_example`, which rely on sim_hdf traces and the packaged line-ZP wavesol.

## Proposed shape

- **One small module,** for example `hispecdrp/simulations/e2e.py`. It would hold one function, `run_e2e(spectrograph, template, mag…, vel_star, vel_bc, max_snr, start="ramp"|"L0"|"L1", mask, …)`, that simulates, runs the stages that apply, and returns the models and the RV. There would be no config dataclass. It would replace `measure_rv`, which is repeated in each Desktop `rv_recovery*.py` script, and those scripts would call it.
- **One `cal_db` test** of that function on BSPEC, measured against `lfc_wavesol`.
- **Infinite-SNR closure** becomes `simulate_L0(max_snr=None)`. Ramps stay always noisy, as already decided.
- **Then delete:**
  - The ten modules in the table above.
  - Their tests: `test_e2e_*`, `test_run_e2e_sim_cli`, `test_lfc_2d_gaussian_fits`, `test_lfc_sed_dedupe`, `test_sim_stage1_cache`, `test_sim_hdf_wavesol_packaging`, `test_ideal_spectrum_rv`, `test_rv_step_diagnostics` and `test_spectra*`.
  - Their plotting modules in `hispecdrp/simulations/plotting/`.
  - The line-ZP wavesol scripts in `hispecdrp/data/wavesol/` (`regenerate_sim_hdf_line_zp_wavesol.py`, `bake_pipeline_example_wavesol.py`) and the packaged line-ZP wavesols, once nothing reads them.
  - `docs/source/simulations/e2e_calibrations.example.yaml`.

## Order of work

1. Close gaps 1–3.
2. Add `run_e2e` and its test.
3. Move the docs (gap 4) to the new path.
4. Delete the old modules, tests, plotting code and data.

## Also noticed

The Desktop `rv_recovery*.py` scripts still pass `mask_path=` and `ccf_zb=` to the stellar RV primitive. Those parameters are now `mask` and `vel_bc`.

## Open decisions

- **Gaia target lookup:** keep a slim version of `e2e_gaia.py` that turns a source ID into `vel_star`, `vel_bc`, a magnitude and target metadata for the simulators, or drop it entirely. Without a Gaia Teff, every simulation has to pass `mask` explicitly.
- **Notebooks built on the old E2E:** about 12 in `hispecdrp/simulations/notebooks/` and `docs/source/_static/notebooks/` use it, and several already fail (see the future tasks in `CLAUDE.md`). The proposal is to delete them rather than port them, which would also clear most of the notebook items in those future tasks.
- **Extras from the old run:** the HTML preview report (`plotting/e2e_preview.py`), the calibration provenance manifest, the RV performance summary logs and the pyechelle-raytraced fiberflats. The proposal is to drop all of them unless one is still used.
