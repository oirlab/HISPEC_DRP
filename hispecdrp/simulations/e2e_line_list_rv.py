"""Six ideal-spectrum RV paths: native L2, rate map, and UTR, each with two masks.

The original mask is the packaged depth-weighted delta list. The bias-corrected
mask is the packaged ccfopt delta list. Rate-map and UTR reductions use an LFC
wavelength solution derived from the simulator and the simulated fiber flat, so
blaze correction comes from that flat.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..utils.line_mask_utils import paired_line_mask_path_for_template
from .ideal_spectrum_rv import (
    FIBERFLAT_SIM_HDF,
    build_template_rate_map,
    extract_and_blaze_l2,
    prepare_stage1_cals,
    rate_map_to_l0,
)
from .rv_step_diagnostics import (
    NO_LINE_REJECTION_SIGMA,
    STEP_BULK_RV_KM_S,
    derive_lfc_wavesol,
)
from .spectra import build_l2, quiet_pipeline_logging, recover_stellar_rv

TEMPLATE = "lte040.0-4.5-0.0a+0.0.BT-Settl.spec.7.h5"
FIBER = 1
SPECTROGRAPH = "BSPEC"
EXTRACTION_APERTURE = 8.0
N_READS = 10
MASKS = {
    "original": "delta",
    "ccfopt": "ccfopt.delta",
}

# Bryson's LFC-wavecal spline-CCF summary (cm/s), for the first four tests.
BRYSON_CM_S = {
    "l2_original": {"mean": -206.0, "std": 12.40},
    "l2_ccfopt": {"mean": -0.53, "std": 2.51},
    "rate_map_original": {"mean": -227.3, "std": 30.03},
    "rate_map_ccfopt": {"mean": -10.34, "std": 9.40},
}


def mask_paths() -> dict[str, str]:
    """Packaged original and ccfopt masks for the lte040 template."""
    return {
        name: paired_line_mask_path_for_template(TEMPLATE, mask_style=style)
        for name, style in MASKS.items()
    }


def _recover_both(l2, rv_km_s: float, masks: dict[str, str]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for name, path in masks.items():
        inj, rec, err = recover_stellar_rv(
            l2,
            float(rv_km_s),
            template=TEMPLATE,
            mask_path=path,
            spectrograph=SPECTROGRAPH,
            fiber=FIBER,
            quiet=True,
            outlier_sigma=NO_LINE_REJECTION_SIGMA,
        )
        out[name] = {
            "injected_m_s": float(inj),
            "recovered_m_s": float(rec),
            "rv_err_m_s": float(err),
        }
    return out


def recover_l2_grid(
    injected_km_s: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Paint each injected RV onto a native L2 and fit both line lists."""
    grid = np.asarray(
        STEP_BULK_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    masks = mask_paths()
    rows = {name: [] for name in masks}
    for rv in grid:
        print(f"L2 {rv:.1f} km/s", flush=True)
        with quiet_pipeline_logging():
            l2 = build_l2(
                float(rv),
                spectrograph=SPECTROGRAPH,
                template=TEMPLATE,
                fiber=FIBER,
            )
            both = _recover_both(l2, float(rv), masks)
        for name, rec in both.items():
            rows[name].append(rec)
            bias_cm = (rec["recovered_m_s"] - rec["injected_m_s"]) * 100.0
            print(f"  {name}: bias {bias_cm:.3f} cm/s", flush=True)
    return {name: _stack(rows[name], grid) for name in masks}


def prepare_lfc_wavesol(output_dir: str | Path):
    """Derive an LFC wavelength solution from a simulated comb on fiber 1."""
    print("deriving LFC wavesol", flush=True)
    wavesol, info = derive_lfc_wavesol(
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        output_dir=output_dir,
        derive_lsf=False,
    )
    wave = np.asarray(getattr(wavesol, f"wave_fib{FIBER}"), dtype=np.float64)
    print(
        f"LFC WAVE shape={wave.shape} "
        f"order0 {wave[0, 0]:.6f} -> {wave[0, -1]:.6f} um "
        f"n_modes={info['n_modes']}",
        flush=True,
    )
    return wavesol


def _stage1_cals(output_dir: Path, rate: np.ndarray, wavesol):
    return prepare_stage1_cals(
        output_dir,
        rate,
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        extraction_aperture=EXTRACTION_APERTURE,
        wavesol=wavesol,
        fiberflat_mode=FIBERFLAT_SIM_HDF,
    )


def recover_rate_map_grid(
    output_dir: str | Path,
    wavesol,
    injected_km_s: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Native rate map, simulated fiber flat, LFC WAVE, blaze, both line lists."""
    grid = np.asarray(
        STEP_BULK_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    masks = mask_paths()
    rows = {name: [] for name in masks}
    stage1 = None
    for rv in grid:
        print(f"rate map {rv:.1f} km/s", flush=True)
        run_dir = parent / f"rate_map_{float(rv):+.1f}kms".replace("+", "p").replace("-", "m")
        with quiet_pipeline_logging():
            rate = build_template_rate_map(
                float(rv),
                template=TEMPLATE,
                fiber=FIBER,
                spectrograph=SPECTROGRAPH,
                output_dir=run_dir,
            )
            if stage1 is None:
                stage1 = _stage1_cals(parent, rate, wavesol)
            l0 = rate_map_to_l0(rate, spectrograph=SPECTROGRAPH)
            l2 = extract_and_blaze_l2(
                l0,
                output_dir=run_dir,
                fiber=FIBER,
                extraction_aperture=EXTRACTION_APERTURE,
                stage1_cals=stage1,
                save_result=False,
            )
            both = _recover_both(l2, float(rv), masks)
        for name, rec in both.items():
            rows[name].append(rec)
            bias_cm = (rec["recovered_m_s"] - rec["injected_m_s"]) * 100.0
            print(f"  {name}: bias {bias_cm:.3f} cm/s", flush=True)
    return {name: _stack(rows[name], grid) for name in masks}


def recover_utr_grid(
    output_dir: str | Path,
    wavesol,
    injected_km_s: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Noiseless UTR through Stages 0-2, then both line lists."""
    from .ideal_spectrum_rv import _remove_run_dir
    from .simulate_up_the_ramp import create_ramp_from_spectrum, run_stage0_simulation

    grid = np.asarray(
        STEP_BULK_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    masks = mask_paths()
    rows = {name: [] for name in masks}
    stage1 = None
    for rv in grid:
        print(f"UTR {rv:.1f} km/s", flush=True)
        run_dir = parent / f"ramp_{float(rv):+.1f}kms".replace("+", "p").replace("-", "m")
        try:
            with quiet_pipeline_logging():
                _ramp, cals, rate = create_ramp_from_spectrum(
                    str(run_dir),
                    spectrograph=SPECTROGRAPH,
                    fibers=[FIBER],
                    template_filename=TEMPLATE,
                    mag_ab=3.05,
                    filter_band="J",
                    radial_velocity_km_s=float(rv),
                    n_reads=N_READS,
                    seed=0,
                    poisson_noise=False,
                    use_master_calibrations=False,
                    register_stage1_sims=False,
                    register_wavesol=False,
                    save_ramp=False,
                    extraction_aperture=float(EXTRACTION_APERTURE),
                )
                if stage1 is None:
                    stage1 = _stage1_cals(parent, np.asarray(rate), wavesol)
                l0 = run_stage0_simulation(_ramp, cals, str(run_dir))
                l2 = extract_and_blaze_l2(
                    l0,
                    output_dir=run_dir,
                    fiber=FIBER,
                    extraction_aperture=EXTRACTION_APERTURE,
                    stage1_cals=stage1,
                    save_result=False,
                )
                both = _recover_both(l2, float(rv), masks)
        finally:
            _remove_run_dir(run_dir)
        for name, rec in both.items():
            rows[name].append(rec)
            bias_cm = (rec["recovered_m_s"] - rec["injected_m_s"]) * 100.0
            print(f"  {name}: bias {bias_cm:.3f} cm/s", flush=True)
    return {name: _stack(rows[name], grid) for name in masks}


def _stack(rows: list[dict[str, float]], grid: np.ndarray) -> dict[str, np.ndarray]:
    inj = np.array([r["injected_m_s"] for r in rows], dtype=np.float64)
    rec = np.array([r["recovered_m_s"] for r in rows], dtype=np.float64)
    err = np.array([r["rv_err_m_s"] for r in rows], dtype=np.float64)
    if inj.size != grid.size:
        raise RuntimeError(f"expected {grid.size} recoveries, got {inj.size}")
    return {"injected_m_s": inj, "recovered_m_s": rec, "rv_err_m_s": err}


def series_stats(series: dict[str, np.ndarray]) -> dict[str, float]:
    """Mean bias and the scatter of Delta. Delta subtracts the RV = 0 bias."""
    inj = series["injected_m_s"]
    bias = series["recovered_m_s"] - inj
    at0 = np.where(np.isclose(inj, 0.0))[0]
    if at0.size != 1:
        raise ValueError("Delta requires an injected RV of exactly 0")
    delta = bias - bias[int(at0[0])]
    return {
        "mean_bias_cm_s": float(np.mean(bias) * 100.0),
        "std_bias_cm_s": float(np.std(bias) * 100.0),
        "std_delta_cm_s": float(np.std(delta) * 100.0),
        "rms_delta_cm_s": float(np.sqrt(np.mean(delta**2)) * 100.0),
        "bias_at_0_cm_s": float(bias[int(at0[0])] * 100.0),
    }


def plot_two_masks(
    results: dict[str, dict[str, np.ndarray]],
    out_path: str | Path,
    *,
    title: str,
) -> None:
    """Residual versus injected RV for the original and ccfopt line lists."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    ax.axhline(0.0, color="k", ls="--", lw=1)
    peak = 0.0
    for name in ("original", "ccfopt"):
        bias_cm = (results[name]["recovered_m_s"] - results[name]["injected_m_s"]) * 100.0
        peak = max(peak, float(np.max(np.abs(bias_cm))))
    use_m_s = peak > 500.0
    scale = 0.01 if use_m_s else 1.0
    unit = "m/s" if use_m_s else "cm/s"
    for name, color in (("original", "C0"), ("ccfopt", "C1")):
        series = results[name]
        inj_km = series["injected_m_s"] / 1000.0
        bias_cm = (series["recovered_m_s"] - series["injected_m_s"]) * 100.0
        stats = series_stats(series)
        mean = stats["mean_bias_cm_s"] * scale
        std = stats["std_delta_cm_s"] * scale
        ax.plot(
            inj_km,
            bias_cm * scale,
            "o-",
            ms=5,
            lw=1.2,
            color=color,
            label=f"{name}: mean {mean:.2f} {unit}, std Delta {std:.2f} {unit}",
        )
    ax.set_xlabel("Injected RV (km/s)")
    ax.set_ylabel(f"Recovered - injected ({unit})")
    ax.set_title(title)
    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=1,
    )
    fig.tight_layout()
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def summary_payload(path_name: str, results: dict[str, dict[str, np.ndarray]]) -> dict:
    """JSON-ready stats for one reduction path and both masks."""
    payload = {"path": path_name, "masks": {}}
    for name, series in results.items():
        stats = series_stats(series)
        payload["masks"][name] = {
            **stats,
            "injected_rv_km_s": [float(x) / 1000.0 for x in series["injected_m_s"]],
            "bias_cm_s": [
                float((r - i) * 100.0)
                for i, r in zip(series["injected_m_s"], series["recovered_m_s"])
            ],
        }
    return payload


def write_summary(payload: dict, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
