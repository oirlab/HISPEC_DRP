"""Validation / diagnostic plots for HISPEC simulation notebooks and scripts."""

from .barnards_star_prv import plot_injected_vs_recovered_rv
from .ccfopt_bias_cull import (
    analyze_line_bias_and_plot,
    compute_line_bias_table,
    write_bias_cull_histograms,
)
from .comb_wavesol_geometry import (
    write_comb_wavesol_order_residual_png,
    write_comb_wavesol_per_fiber_summary_png,
    write_comb_wavesol_per_order_summary_png,
)
from .rv_order_scan import write_per_order_rv_scan_report
from .rv_recovery import calc_line_bias, get_match, plot_line_bias, plot_rv_residuals
from .stage1_extraction_noise import (
    collect_fiber_extraction_pulls,
    continuum_rate_from_spectral_smooth,
    order_extraction_residuals,
    order_zoom_slice,
    plot_extraction_pull_histogram,
    plot_order_extraction_zoom_triptych,
    project_rate_onto_separable_model,
)
from .stage0_rate_noise import (
    DEFAULT_STAGE0_PULL_DQ_EXCLUDE,
    DEFAULT_STAGE0_PULL_MIN_TRUTH,
    diagnose_stage0_rate_noise,
    plot_stage0_rate_pull_histogram,
    robust_gaussian_params,
    stage0_rate_pulls,
    stage0_truth_scaled_rate_err,
    summarize_stage0_rate_residuals,
)

__all__ = [
    "DEFAULT_STAGE0_PULL_DQ_EXCLUDE",
    "DEFAULT_STAGE0_PULL_MIN_TRUTH",
    "analyze_line_bias_and_plot",
    "collect_fiber_extraction_pulls",
    "compute_line_bias_table",
    "continuum_rate_from_spectral_smooth",
    "diagnose_stage0_rate_noise",
    "order_extraction_residuals",
    "order_zoom_slice",
    "plot_extraction_pull_histogram",
    "plot_injected_vs_recovered_rv",
    "plot_order_extraction_zoom_triptych",
    "plot_stage0_rate_pull_histogram",
    "project_rate_onto_separable_model",
    "robust_gaussian_params",
    "stage0_rate_pulls",
    "stage0_truth_scaled_rate_err",
    "summarize_stage0_rate_residuals",
    "write_bias_cull_histograms",
    "write_comb_wavesol_order_residual_png",
    "write_comb_wavesol_per_fiber_summary_png",
    "write_comb_wavesol_per_order_summary_png",
    "write_per_order_rv_scan_report",
    "calc_line_bias",
    "get_match",
    "plot_line_bias",
    "plot_rv_residuals",
]
