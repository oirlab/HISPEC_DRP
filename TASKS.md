# Stellar RV line-mask flow (one fiber, CCFs only)

The template CCF is out of scope for now.

## Primitive (`stellar_rv_primitive.py`)

- [x] 1. `get_do_traces` takes `do_fibers`, which supersedes `meta.object_fiber<N>`; only one fiber.
- [x] 2. `get_fiber_spectrum(model, fiber, orders)` returns `{order: {wave, spec, err, dq}}`.
- [x] 3. `get_line_width()` turns `mask_line_width` into m/s (0 for `"delta"`); use it in `get_line_mask` and `run_algorithm_line_mask`.
- [x] 4. Rewrite the runner call in `run_algorithm_line_mask` to the new signature. Errors are passed as they are (zeros for noiseless spectra); the CCF code downstream handles them.
- [x] 5. `run_algorithm_line_mask` returns the runner's `RVCCF_FIB*` table; `_perform` stores it as `rvccf_fib{fiber}` on the output model. Combining code removed from the method.
- [x] 6. Deleted the overlay-debug block and the `show_overlay_debug` / `save_overlay_debug` parameters.
- [x] 7. Noiseless spectra give RV_ERR = 0 in both interp paths (2026-12-14). Each chunk gets one unweighted Gaussian fit, and RV_ERR comes from `_calc_rverr_from_ccf` with the oversampling correction. Zero-error pixels and lines are no longer dropped.

## Runner (`run_ccf_line_mask_for_fiber` in `ccf_utils.py`)

- [x] 8–13. Rewritten (2026-12-13): new signature, only `dq == 0` pixels, no `filter_lines`, `vel_grid` as given, `zb` inside, `interp` dispatch, dead and preview code deleted.
- [x] 14. Returns the `RVCCF_FIB*` table with RV, RV_ERR, WEIGHT, ORDER, WAVELENGTH, BIS, BIS_ERR, INLIER (1), CHUNK_ID, N_GOOD, V_MIN, V_MAX, V_STEP, N_VEL and CCF. MBJDW, BERVW, RESOLUTION, TELL_ABS, RV_ABS and RV_ABS_ERR are not filled yet.
- [x] 14b. Deleted `build_rvccf_chunk_supplement`, `assemble_rvccf_fib_table`, `_write_rv_tables` and the old `_combine_*` methods (2026-12-14).
- [x] 14d. Merged `ccf_line_mask_spline.py` into `rv_per_chunks_line_mask`, which takes `interp`; only the CCF step differs between spline and Lanczos/linear. The pixel width for RV_ERR is the median over each chunk's pixels (2026-12-14).
- [x] 14c. Deleted `line_mask_n_chunks_for_order_line_by_line` and `estimate_ccf_uncertainty_highpass_residual`. CCF errors come only from photon statistics with the oversampling correction.

## After

- [x] 7b. Both line-mask paths (spline, Lanczos/linear) fit each chunk's CCF once with `calc_ccf_metrics`: an unweighted Gaussian started at the seed velocity, the photon-statistics RV_ERR and the Queloz BIS (2026-12-14). Removed the spline peak finding and alias recentering, the Lanczos Numba fitter call, the discrete-peak seed, the NEID absolute-bisector RV in `calc_ccf_metrics`, and the obsolete spline preview/order-mean functions.
- [x] 7c. Deleted the template CCF code and its fitters (2026-12-14). From `ccf_utils.py`: the astropy Gaussian fitter `fit_ccf_rv`, `CCFFitConfig`, `_ccf_rv_from_ccf`, and the template CCF paths (`process_orders_rvs_numba_parallel`, `process_all_orders_rvs_numba`, `masked_ccf_rv`, `rv_per_chunks`, `process_one_order_rvs`, `flat_chunk_echelle_orders`, `continuum_normalize`, `delta_vel_per_pixel`). Also deleted: `ccf_gauss_fit_numba.py` (`fit_ccf_rv_rows_numba`); the preview chain (`build_ccf_preview_dict`, `finalize_ccf_preview_dict`); and `_refine_ccf_rv_bisector_after_gaussian_fit`. `StellarRVCCFPrimitive(method="template")` still raises `NotImplementedError`; the user will reimplement the template CCF later. The line-mask path fits with `calc_ccf_metrics` (`fit_line_gauss`). Also deleted `fit_ccf_rv_bisector`, `CCFBisectorConfig` and their helpers from `ccf_bisector.py`: a bisector is not an RV measurement, so `ccf_bisector.py` now only computes the line bisector and BIS (`calc_bisector_inverse_slope`).
- [x] 15. Rewrote `stellar_rv_preview.py`, now `stellar_rv/stellar_rv_preview.py` (2026-12-14). `create_stellar_rv_preview` builds one page, `*_preview.html`, from `rvccf_fib{fiber}`: the RV − ⟨RV⟩ of each chunk vs λ, and for the chunk a slider picks, its CCF with the Gaussian fit and residuals, its spectrum in the star's rest frame with the mask lines, and its bisector. The spectrum takes each chunk's pixel range from the `RVCCF_FIB*` columns WL_LO and WL_HI, which `run_ccf_line_mask_for_fiber` fills. Removed `_ccf_preview_by_fiber`, `_mask_overlay_by_fiber`, the overlay-debug flags and writers, the template overlay and the Plotly CCF/residual figure. Tests and docs are not touched until the user says so.
- [x] 16. `combine_chunk_rvs(output_model, fiber)` reads `rvccf_fib{fiber}`, sets INLIER, and writes `rvccfavg_fib{fiber}`: the WEIGHT-weighted mean RV, with error max(propagated, MAD/√N) (2026-12-14). MBJDW, BERVW, RESOLUTION, TELL_ABS, RV_ABS and RV_ABS_ERR are NaN until computed.
- [x] 17. `stellar_rv/__init__.py` imports only `StellarRVCCFPrimitive`, so the package imports.
