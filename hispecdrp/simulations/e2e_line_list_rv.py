"""Six ideal-spectrum RV paths: native L2, rate map, and UTR, each with two masks.

The original mask is the packaged depth-weighted delta list. Each path has
its own ccfopt list: each seed line is shifted by its own RV at inject = 0
until that line's CCF is at zero. The native L2 list is measured on
``build_l2``. The rate-map list is measured on the flux-calibrated box sum.
The UTR list is measured on the Stage 0-2 spectrum of the noiseless ramp.
Both extracted paths use the LFC wavelength solution from
``ProcessLFCPipeline``. That solution is derived once and attached to every
rate-map and UTR spectrum. The rate-map fiber flat is unity. After the box
sum, the rate-map spectrum is converted from photons per pixel back to the
template flux density painted by ``build_l2``. The UTR path still divides by
a fiber flat extracted with the same traces and aperture as the science image.
The UTR ramp is closed: identity detector flat, zero dark, identity
nonlinearity, and the Stage 0 steps that invert those maps.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..utils.line_mask_utils import MaskLines, paired_line_mask_path_for_template
from ..utils.physical_constants import C_M_S
from .ideal_spectrum_rv import (
    FIBERFLAT_IDENTITY,
    build_identity_fiberflat,
    build_template_rate_map,
    aperture_enclosed_fraction,
    calibrate_extracted_to_template_flux,
    extract_and_blaze_l2,
    geometric_hdf_wavesol,
    prepare_stage1_cals,
    rate_map_to_l0,
    template_ab_scale,
)
from .rv_step_diagnostics import (
    NO_LINE_REJECTION_SIGMA,
    derive_lfc_wavesol,
)
from .spectra import build_l2, quiet_pipeline_logging, recover_stellar_rv

TEMPLATE = "lte040.0-4.5-0.0a+0.0.BT-Settl.spec.7.h5"
FIBER = 1
SPECTROGRAPH = "BSPEC"
N_FINE = 512
# Overview default: -20 to +20 km/s in steps of 1 km/s.
INJECTED_RV_KM_S = np.linspace(-20.0, 20.0, 41)
EXTRACTION_APERTURE = 8.0
N_READS = 10
# The noiseless ramp is float, not uint16. The default saturation reference
# is still the 16-bit full well, and this spectrum crosses it on the second
# read. 2^24 counts sits above the peak of the ramp and is exact in float32.
UTR_SATURATION_DN = float(2**24)
MASKS = {
    "original": "delta",
    "ccfopt": "ccfopt.delta",
}
# Per-order constant (degree 0) of the RV=0 line RVs. A slope fit to the
# line-to-line scatter does not track a Doppler shift, so it is not used.
# Lines that miss the constant by more than the gate are blends.
SMOOTH_POLY_DEG = 0
SMOOTH_CLIP_SIGMA = 4.0
SMOOTH_RESIDUAL_GATE_M_S = 500.0
SMOOTH_MATCH_HALF_M_S = 5000.0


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
            mask_ccf_resample=True,
        )
        out[name] = {
            "injected_m_s": float(inj),
            "recovered_m_s": float(rec),
            "rv_err_m_s": float(err),
        }
    return out


def recover_l2_grid(
    injected_km_s: np.ndarray | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Paint each injected RV onto a native L2 and fit both line lists."""
    grid = np.asarray(
        INJECTED_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    out = Path(output_dir or "test_data/e2e_line_list_rv/l2_mask")
    masks = mask_paths()
    masks["ccfopt"] = native_ccfopt_mask(out)
    rows = {name: [] for name in masks}
    for rv in grid:
        print(f"L2 {rv:.1f} km/s", flush=True)
        with quiet_pipeline_logging():
            l2 = build_l2(
                float(rv),
                spectrograph=SPECTROGRAPH,
                template=TEMPLATE,
                fiber=FIBER,
                n_fine=N_FINE,
            )
            both = _recover_both(l2, float(rv), masks)
        for name, rec in both.items():
            rows[name].append(rec)
            bias_cm = (rec["recovered_m_s"] - rec["injected_m_s"]) * 100.0
            print(f"  {name}: bias {bias_cm:.3f} cm/s", flush=True)
    return {name: _stack(rows[name], grid) for name in masks}


def prepare_lfc_wavesol(output_dir: str | Path):
    """Derive the LFC wavelength solution and Gaussian LSF on fiber 1.

    The comb is extracted with the same spectral-axis flip as the science
    image, and the initial WAVE is the flipped geometric solution, so mode
    identification lands on the line that was painted. The LSF is the
    Gaussian width fit on those comb lines. An existing pair of FITS files
    is loaded instead of refit.
    """
    from ..datamodels.gausslsf import GaussianLSFModel
    from ..datamodels.lfcwavesol import LFCWavesolModel

    out = Path(output_dir)
    wave_path = out / "lfc_wavesol.fits"
    lsf_path = out / "lfc_lsf.fits"
    if wave_path.is_file() and lsf_path.is_file():
        print(f"loading LFC WAVE and LSF from {out}", flush=True)
        wavesol = LFCWavesolModel(str(wave_path))
        lsf = GaussianLSFModel(str(lsf_path))
    else:
        print("deriving LFC wavesol and LSF", flush=True)
        wavesol, info = derive_lfc_wavesol(
            spectrograph=SPECTROGRAPH,
            fiber=FIBER,
            output_dir=out,
            derive_lsf=True,
        )
        lsf = info["lsf"]
        if lsf is None:
            raise RuntimeError("LFC derivation did not return an LSF model")
    wave = np.asarray(getattr(wavesol, f"wave_fib{FIBER}"), dtype=np.float64)
    print(
        f"LFC WAVE shape={wave.shape} "
        f"order0 {wave[0, 0]:.6f} -> {wave[0, -1]:.6f} um",
        flush=True,
    )
    return wavesol, lsf


def _matched_continuum_fiberflat(output_dir: Path, stage1: dict):
    """Blackbody flat extracted with the science traces and aperture.

    The Stage-1 sim-HDF master is extracted on fitted traces and a different
    aperture, so dividing by it moves line centroids by kilometers per second.
    Painting a smooth continuum with the same PRF and blaze, then extracting
    it like the science image, leaves the stellar spectrum.
    """
    import astropy.units as u
    from astropy.modeling.models import BlackBody

    from .simulate_rate_map import SimulateRateMap

    wl = np.linspace(0.8, 3.0, 20000) * u.micron
    bb = BlackBody(
        temperature=1000.0 * u.K,
        scale=1.0 * u.erg / (u.cm**2 * u.s * u.AA * u.sr),
    )
    flux = (2.0e-14 * np.asarray(bb(wl.to(u.AA)).value, dtype=np.float64) * 1.0e4) * (
        u.erg / u.s / u.cm**2 / u.micron
    )
    flat_dir = Path(output_dir) / "continuum_flat"
    srm = SimulateRateMap()
    srm.output_directory = str(flat_dir)
    srm.set_fiber_spectrum(FIBER, wl, flux, continuous=True)
    rate = np.asarray(
        srm.create_native_rate_map(
            spectrograph=SPECTROGRAPH,
            method="prf_convolution",
            apply_blaze=True,
            save=False,
        ),
        dtype=np.float64,
    )
    ident = build_identity_fiberflat(
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        wavesol=stage1["wavesol"],
    )
    saved = stage1["fiberflat"]
    stage1["fiberflat"] = ident
    try:
        extracted = extract_and_blaze_l2(
            rate_map_to_l0(rate, spectrograph=SPECTROGRAPH),
            output_dir=flat_dir,
            fiber=FIBER,
            extraction_aperture=EXTRACTION_APERTURE,
            stage1_cals=stage1,
            save_result=False,
        )
    finally:
        stage1["fiberflat"] = saved
    spec = np.asarray(getattr(extracted, f"spec_fib{FIBER}"), dtype=np.float64)
    for i in range(spec.shape[0]):
        peak = np.nanmax(spec[i])
        if np.isfinite(peak) and peak > 0:
            spec[i] = np.clip(spec[i], 1.0e-4 * peak, None)
    flat = build_identity_fiberflat(
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        wavesol=stage1["wavesol"],
    )
    setattr(flat, f"spec_fib{FIBER}", spec.astype(np.float32))
    return flat


def _stage1_cals(output_dir: Path, rate: np.ndarray, wavesol):
    bundle = prepare_stage1_cals(
        output_dir,
        rate,
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        extraction_aperture=EXTRACTION_APERTURE,
        wavesol=wavesol,
        fiberflat_mode=FIBERFLAT_IDENTITY,
    )
    print("extracting matched continuum fiber flat", flush=True)
    bundle["fiberflat"] = _matched_continuum_fiberflat(output_dir, bundle)
    bundle["fiberflat_source"] = "same_extraction_blackbody"
    return bundle


def _smooth_model(
    wavelength_um: np.ndarray,
    rv_m_s: np.ndarray,
    rv_err_m_s: np.ndarray | None = None,
):
    """Inverse-variance line of RV versus wavelength, or a median.

    Wavelength is centered. Lines are weighted equally after the clip: a
    formal ``1/σ²`` weight lets a few overconfident chunks set the line.
    """
    x = np.asarray(wavelength_um, dtype=np.float64)
    y = np.asarray(rv_m_s, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if rv_err_m_s is None:
        err = np.ones(x.shape, dtype=np.float64)
    else:
        err = np.asarray(rv_err_m_s, dtype=np.float64)
        ok &= np.isfinite(err) & (err > 0.0)
    x, y, err = x[ok], y[ok], err[ok]
    if x.size == 0:
        return None
    if x.size < SMOOTH_POLY_DEG + 2:
        return ("median", float(np.median(y)))
    med = float(np.median(y))
    keep = np.abs(y - med) <= SMOOTH_RESIDUAL_GATE_M_S
    if int(keep.sum()) < max(SMOOTH_POLY_DEG + 2, 1):
        keep = np.ones(x.size, dtype=bool)
    if SMOOTH_POLY_DEG == 0:
        for _ in range(5):
            med = float(np.median(y[keep]))
            scale = float(np.std(y[keep] - med))
            if not np.isfinite(scale) or scale <= 0.0:
                break
            updated = np.abs(y - med) <= SMOOTH_CLIP_SIGMA * max(scale, 1.0)
            if int(updated.sum()) < 1 or np.array_equal(updated, keep):
                keep = updated
                break
            keep = updated
        return ("median", float(np.median(y[keep])))
    x0 = float(np.median(x[keep]))
    coef = None
    for _ in range(5):
        if int(keep.sum()) < SMOOTH_POLY_DEG + 2:
            break
        coef = np.polyfit(x[keep] - x0, y[keep], SMOOTH_POLY_DEG)
        resid = y - np.polyval(coef, x - x0)
        scale = float(np.std(resid[keep]))
        if not np.isfinite(scale) or scale <= 0.0:
            break
        updated = np.abs(resid) <= SMOOTH_CLIP_SIGMA * max(scale, 1.0)
        if int(updated.sum()) < SMOOTH_POLY_DEG + 2 or np.array_equal(updated, keep):
            keep = updated
            break
        keep = updated
    if coef is None:
        return ("median", med)
    return ("poly", x0, coef)


def _eval_smooth(model, wavelength_um: float) -> float:
    kind = model[0]
    if kind == "median":
        return float(model[1])
    _kind, x0, coef = model
    return float(np.polyval(coef, float(wavelength_um) - float(x0)))


def _lsf_fwhm_um(lsf_model, wave_2d: np.ndarray) -> np.ndarray:
    """Gaussian LSF FWHM in microns on the extracted wavelength grid."""
    from .lsf import _fwhm_wave_from_lsf_params

    fwhm = _fwhm_wave_from_lsf_params(getattr(lsf_model, f"lsf_params_fib{FIBER}"))
    wave_2d = np.asarray(wave_2d, dtype=np.float64)
    if fwhm.shape != wave_2d.shape:
        raise ValueError(
            f"LSF FWHM shape {fwhm.shape} does not match WAVE {wave_2d.shape}"
        )
    return np.asarray(fwhm, dtype=np.float64)


def _fwhm_at(fwhm_um: np.ndarray, wave_row: np.ndarray, lam_um: float) -> float:
    wave_row = np.asarray(wave_row, dtype=np.float64)
    width = np.asarray(fwhm_um, dtype=np.float64)
    good = np.isfinite(wave_row) & np.isfinite(width) & (width > 0.0)
    if int(good.sum()) < 2:
        return float("nan")
    x = wave_row[good]
    y = width[good]
    order = np.argsort(x)
    return float(np.interp(float(lam_um), x[order], y[order]))


def _rvccf_table(l2, seed_mask_path: str):
    """Line-by-line RVs of the seed mask on one spectrum."""
    from hispecdrp.primitives import StellarRVPrimitive
    from hispecdrp.utils.line_mask_utils import CCFOPT_SINGLE_LINE_STELLAR_RV_KW

    kw = CCFOPT_SINGLE_LINE_STELLAR_RV_KW
    ost = int(getattr(l2.meta, "order_start", 0))
    oen = int(getattr(l2.meta, "order_end", ost))
    out = StellarRVPrimitive.call(
        l2,
        algorithm="ccf_line_mask",
        mask_path=str(seed_mask_path),
        ccf_input_velocity=0.0,
        do_fibers=[str(FIBER)],
        do_orders=list(range(ost, oen + 1)),
        window_line_by_line=bool(kw["window_line_by_line"]),
        window_size_um=float(kw["window_size_um"]),
        v_half_window=float(kw["v_half_window_m_s"]),
        v_step_coarse=float(kw["v_step_m_s"]),
        mask_ccf_pixel_interp_order=int(kw["mask_ccf_pixel_interp_order"]),
        mask_ccf_resample=True,
        ccf_zb=0.0,
        outlier_sigma=float(NO_LINE_REJECTION_SIGMA),
        save_result=False,
        save_preview=False,
        show_preview=False,
    )
    table = getattr(out, f"rvccf_fib{FIBER}", None)
    if table is None or len(table) == 0:
        raise ValueError("line-by-line StellarRV produced an empty RVCCF table")
    return table


def _order_row_for_line(wave: np.ndarray, lam_um: float) -> int | None:
    """Row whose wavelength range contains ``lam_um``, nearest the row median."""
    best = None
    best_dist = np.inf
    for row in range(wave.shape[0]):
        row_wave = wave[row]
        finite = row_wave[np.isfinite(row_wave)]
        if finite.size < 2:
            continue
        lo = float(np.min(finite))
        hi = float(np.max(finite))
        if lam_um < lo or lam_um > hi:
            continue
        dist = abs(float(lam_um) - float(np.median(finite)))
        if dist < best_dist:
            best = row
            best_dist = dist
    return best


def _profile_mask_path(l2, output_dir: Path, lsf_model) -> tuple[str, bool]:
    """Seed list with LSF tophat widths, still at the unshifted wavelengths.

    The line RVs have to be measured on this profile. A shift measured with
    delta lines does not zero a tophat CCF.
    """
    if lsf_model is None:
        return mask_paths()["original"], False
    seed = MaskLines.load(mask_paths()["original"])
    lam = np.asarray(seed.line_lambda_um, dtype=np.float64).ravel()
    weight = np.asarray(seed.weight, dtype=np.float64).ravel()
    wave = np.asarray(getattr(l2, f"wave_fib{FIBER}"), dtype=np.float64)
    fwhm = _lsf_fwhm_um(lsf_model, wave)
    centers: list[float] = []
    weights: list[float] = []
    widths: list[float] = []
    for lam_i, w_i in zip(lam, weight):
        if not (np.isfinite(lam_i) and lam_i > 0.0 and np.isfinite(w_i) and w_i > 0.0):
            continue
        row = _order_row_for_line(wave, float(lam_i))
        if row is None:
            continue
        width = _fwhm_at(fwhm[row], wave[row], float(lam_i))
        if not (np.isfinite(width) and width > 0.0):
            continue
        centers.append(float(lam_i))
        weights.append(float(w_i))
        widths.append(float(width))
    if not centers:
        raise RuntimeError("LSF profile mask kept no seed lines")
    center = np.asarray(centers, dtype=np.float64)
    wt = np.asarray(weights, dtype=np.float64)
    wt /= np.sum(wt)
    half = 0.5 * np.asarray(widths, dtype=np.float64)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{Path(TEMPLATE).stem}.lsf_profile.tophat.mas"
    mask = MaskLines.from_tophat_segment_edges_um(
        center - half,
        center + half,
        wt,
        metadata={"builder": "lsf_fwhm_tophat", "lsf_tophat": True},
    )
    written = mask.save(output_path=str(path))
    print(f"LSF profile mask: {center.size} lines -> {written}", flush=True)
    return str(written), True


def _smooth_ccfopt_mask(l2, output_dir: Path, lsf_model=None) -> str:
    """ccfopt list: smooth per-order shift of the profile used at runtime.

    Line RVs are measured on the LSF tophat when that is the recovery mask,
    and on the delta seed otherwise. The shift is the per-order polynomial
    of those RVs, not each line's own RV.
    """
    output_dir = Path(output_dir)
    profile_path, use_tophat = _profile_mask_path(l2, output_dir, lsf_model)
    profile = MaskLines.load(profile_path)
    lam0 = np.asarray(profile.line_lambda_um, dtype=np.float64).ravel()
    weight0 = np.asarray(profile.weight, dtype=np.float64).ravel()
    if use_tophat:
        width0 = np.asarray(profile.line_width.to_value("um"), dtype=np.float64).ravel()
    else:
        width0 = np.zeros(lam0.shape, dtype=np.float64)
    table = _rvccf_table(l2, profile_path)
    chunk_wl = np.asarray(table["WAVELENGTH"], dtype=np.float64).ravel()
    chunk_rv = np.asarray(table["RV"], dtype=np.float64).ravel()
    chunk_err = np.asarray(table["RV_ERR"], dtype=np.float64).ravel()
    chunk_order = np.asarray(table["ORDER"], dtype=np.int64).ravel()
    used = np.zeros(chunk_wl.size, dtype=bool)
    matched_order = np.full(lam0.size, -1, dtype=np.int64)
    matched_rv = np.full(lam0.size, np.nan, dtype=np.float64)
    matched_err = np.full(lam0.size, np.nan, dtype=np.float64)
    for i, lam in enumerate(lam0):
        dv = C_M_S * (chunk_wl - float(lam)) / float(lam)
        ok = (
            np.isfinite(dv)
            & np.isfinite(chunk_rv)
            & (np.abs(dv) <= SMOOTH_MATCH_HALF_M_S)
            & (~used)
        )
        if not np.any(ok):
            continue
        j = int(np.flatnonzero(ok)[np.argmin(np.abs(dv[ok]))])
        used[j] = True
        matched_order[i] = int(chunk_order[j])
        matched_rv[i] = float(chunk_rv[j])
        matched_err[i] = float(chunk_err[j])
    models: dict[int, tuple] = {}
    for order in np.unique(matched_order):
        if int(order) < 0:
            continue
        sel = matched_order == int(order)
        model = _smooth_model(lam0[sel], matched_rv[sel], matched_err[sel])
        if model is not None:
            models[int(order)] = model
    centers: list[float] = []
    weights: list[float] = []
    widths: list[float] = []
    shifts: list[float] = []
    line_rvs: list[float] = []
    n_alias = 0
    for i, lam in enumerate(lam0):
        model = models.get(int(matched_order[i]))
        if model is None or not np.isfinite(matched_rv[i]):
            continue
        rv_smooth = _eval_smooth(model, float(lam))
        if abs(float(matched_rv[i]) - rv_smooth) > SMOOTH_RESIDUAL_GATE_M_S:
            n_alias += 1
            continue
        shifted = float(lam) * (1.0 + rv_smooth / C_M_S)
        if not np.isfinite(shifted) or shifted <= 0.0:
            continue
        centers.append(shifted)
        weights.append(float(weight0[i]))
        widths.append(float(width0[i]))
        shifts.append(float(rv_smooth))
        line_rvs.append(float(matched_rv[i]))
    if not centers:
        raise RuntimeError("smooth ccfopt mask kept no lines")
    center = np.asarray(centers, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    weight /= np.sum(weight)
    width = np.asarray(widths, dtype=np.float64)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "builder": "smooth_per_order_rv",
        "poly_deg": SMOOTH_POLY_DEG,
        "residual_gate_m_s": SMOOTH_RESIDUAL_GATE_M_S,
        "n_alias_dropped": int(n_alias),
        "lsf_tophat": bool(use_tophat),
    }
    def _write(centers_um: np.ndarray) -> str:
        if use_tophat:
            half = 0.5 * width
            built = MaskLines.from_tophat_segment_edges_um(
                centers_um - half, centers_um + half, weight, metadata=meta
            )
            dest = output_dir / f"{Path(TEMPLATE).stem}.lsf_smooth.ccfopt.tophat.mas"
        else:
            built = MaskLines.from_delta_centers_um(centers_um, weight, metadata=meta)
            dest = output_dir / f"{Path(TEMPLATE).stem}.smooth.ccfopt.delta.mas"
        return str(built.save(output_path=str(dest)))

    written = _write(center)
    _inj, rec_m_s, _err = recover_stellar_rv(
        l2,
        0.0,
        template=TEMPLATE,
        mask_path=written,
        spectrograph=SPECTROGRAPH,
        fiber=FIBER,
        quiet=True,
        outlier_sigma=NO_LINE_REJECTION_SIGMA,
        mask_ccf_resample=True,
    )
    # One constant for the whole mask. This is the fiber-average zero point
    # the per-order line did not remove. It is not a per-line phase lock.
    bulk_m_s = float(rec_m_s)
    if abs(bulk_m_s) > 1.0e-4:
        center = center * (1.0 + bulk_m_s / C_M_S)
        written = _write(center)
    shift = np.asarray(shifts, dtype=np.float64)
    line_rv = np.asarray(line_rvs, dtype=np.float64)
    print(
        f"smooth ccfopt: {center.size} lines, dropped {n_alias} aliases, "
        f"tophat={use_tophat}, median line RV {np.median(line_rv):.3f} m/s, "
        f"median shift {np.median(shift):.3f} m/s, "
        f"bulk rezero {bulk_m_s * 100.0:.3f} cm/s -> {written}",
        flush=True,
    )
    return str(written)


def _line_by_line_ccfopt_mask(
    l2,
    output_dir: Path,
    filename: str | None = None,
) -> str:
    """ccfopt list with each seed line shifted by its own RV at inject = 0.

    ``build_ccfopt_line_mask_from_l2_line_by_line_rv`` sets
    ``λ' = λ × (1 + RV/c)`` and iterates until every kept line's CCF is at the
    injected velocity. The fiber average of those lines then passes through
    zero at inject = 0.
    """
    from ..utils.line_mask_utils import build_ccfopt_line_mask_from_l2_line_by_line_rv

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    name = filename or f"{Path(TEMPLATE).stem}.line_by_line.ccfopt.delta.mas"
    dest = output_dir / name
    print("building line-by-line ccfopt on the RV=0 spectrum", flush=True)
    path, entries = build_ccfopt_line_mask_from_l2_line_by_line_rv(
        mask_paths()["original"],
        l2,
        fiber=FIBER,
        output_path=str(dest),
        masks_directory=str(output_dir),
        outlier_sigma=float(NO_LINE_REJECTION_SIGMA),
    )
    print(f"line-by-line ccfopt: {len(entries)} lines -> {path}", flush=True)
    return str(path)


def native_ccfopt_mask(output_dir: str | Path | None = None) -> str:
    """The native-L2 line-by-line ccfopt list, built once and reused.

    The rate-map and UTR paths use :func:`rate_map_ccfopt_mask` and
    :func:`utr_ccfopt_mask` instead.
    """
    out = Path(output_dir or "test_data/e2e_line_list_rv/l2_mask")
    dest = out / f"{Path(TEMPLATE).stem}.line_by_line.ccfopt.delta.mas"
    if dest.is_file():
        print(f"using native L2 ccfopt mask {dest}", flush=True)
        return str(dest)
    with quiet_pipeline_logging():
        l2_0 = build_l2(
            0.0,
            spectrograph=SPECTROGRAPH,
            template=TEMPLATE,
            fiber=FIBER,
            n_fine=N_FINE,
        )
    return _line_by_line_ccfopt_mask(l2_0, out)


def shared_masks() -> dict[str, str]:
    """Packaged original list and the native-L2 ccfopt list."""
    masks = mask_paths()
    masks["ccfopt"] = native_ccfopt_mask()
    return masks


def rate_map_ccfopt_mask(
    output_dir: str | Path,
    wavesol,
) -> str:
    """Line-by-line ccfopt list rezeroed on the rate-map spectrum at inject 0.

    The spectrum is the flux-calibrated box sum from
    :func:`recover_rate_map_grid`, with the pre-derived LFC wavelengths
    attached. Each kept seed line is shifted until its own CCF on that
    spectrum is at 0. The native L2 list is not modified.
    """
    from astropy.io import fits

    from ..datamodels.hispec_config import HISPECConfig

    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    filename = f"{Path(TEMPLATE).stem}.rate_map.line_by_line.ccfopt.delta.mas"
    dest = parent / filename
    if dest.is_file():
        print(f"using rate-map ccfopt mask {dest}", flush=True)
        return str(dest)

    rate_path = parent / "rate_map_p0.0kms" / "rate_map.fits"
    with quiet_pipeline_logging():
        if rate_path.is_file():
            print(f"loading RV=0 rate map {rate_path}", flush=True)
            rate0 = np.asarray(fits.getdata(rate_path), dtype=np.float64)
        else:
            rate0 = build_template_rate_map(
                0.0,
                template=TEMPLATE,
                fiber=FIBER,
                spectrograph=SPECTROGRAPH,
                output_dir=parent / "rate_map_p0.0kms",
            )
        stage1 = prepare_stage1_cals(
            parent,
            rate0,
            spectrograph=SPECTROGRAPH,
            fiber=FIBER,
            extraction_aperture=EXTRACTION_APERTURE,
            wavesol=wavesol,
            fiberflat_mode=FIBERFLAT_IDENTITY,
        )
        mag_scale = template_ab_scale(TEMPLATE, mag_ab=3.05, filter_band="J")
        deposit_wave = np.asarray(
            getattr(geometric_hdf_wavesol(SPECTROGRAPH), f"wave_fib{FIBER}"),
            dtype=np.float64,
        )
        throughput = aperture_enclosed_fraction(
            deposit_wave,
            fiber=FIBER,
            spectrograph=SPECTROGRAPH,
            extraction_aperture=EXTRACTION_APERTURE,
        )
        l2 = extract_and_blaze_l2(
            rate_map_to_l0(rate0, spectrograph=SPECTROGRAPH),
            output_dir=parent / "rate_map_p0.0kms",
            fiber=FIBER,
            extraction_aperture=EXTRACTION_APERTURE,
            stage1_cals=stage1,
            save_result=False,
        )
        l2 = calibrate_extracted_to_template_flux(
            l2,
            deposit_wave,
            fiber=FIBER,
            spectrograph=SPECTROGRAPH,
            mag_scale=mag_scale,
            extraction_aperture=EXTRACTION_APERTURE,
            throughput=throughput,
        )
    HISPECConfig.sync_echelle_orders_for_spectrograph(l2, SPECTROGRAPH)
    print(
        f"rate-map RV=0 spectrum orders "
        f"{l2.meta.order_start}-{l2.meta.order_end}",
        flush=True,
    )
    return _line_by_line_ccfopt_mask(l2, parent, filename=filename)


def utr_ccfopt_mask(output_dir: str | Path, l2=None) -> str:
    """Line-by-line ccfopt list rezeroed on the UTR spectrum at inject 0.

    The spectrum is the Stage 0-2 product of the noiseless ramp at inject 0,
    blaze-corrected with the extracted blackbody fiber flat. Each kept seed
    line is shifted until its own CCF on that spectrum is at 0. The native
    L2 list is not modified. Pass ``l2`` when the file does not exist yet.
    """
    from ..datamodels.hispec_config import HISPECConfig

    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    filename = f"{Path(TEMPLATE).stem}.utr.line_by_line.ccfopt.delta.mas"
    dest = parent / filename
    if dest.is_file():
        print(f"using UTR ccfopt mask {dest}", flush=True)
        return str(dest)
    if l2 is None:
        raise FileNotFoundError(
            f"UTR ccfopt mask {dest} does not exist and no RV=0 spectrum was given"
        )
    HISPECConfig.sync_echelle_orders_for_spectrograph(l2, SPECTROGRAPH)
    print(
        f"UTR RV=0 spectrum orders {l2.meta.order_start}-{l2.meta.order_end}",
        flush=True,
    )
    return _line_by_line_ccfopt_mask(l2, parent, filename=filename)


def recover_rate_map_grid(
    output_dir: str | Path,
    wavesol,
    injected_km_s: np.ndarray | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Native rate map, one pre-derived LFC WAVE, flux-calibrated box sum.

    ``wavesol`` is the LFC solution derived before any stellar spectrum is
    painted. The same model is attached to every injected RV. The fiber flat
    is unity, so the blaze step does not rescale the photon rate. The box
    sum is then converted to the template flux density ``build_l2`` writes:
    divide by the echelle blaze, the pixel width, the PSF fraction inside
    the aperture, and the photon-energy and telescope-area factors, and
    remove the AB-magnitude scale used to paint the rate map. The ccfopt
    list is the one rezeroed on the RV = 0 rate-map spectrum.
    """
    grid = np.asarray(
        INJECTED_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    masks = mask_paths()
    masks["ccfopt"] = rate_map_ccfopt_mask(parent, wavesol)
    with quiet_pipeline_logging():
        rate0 = build_template_rate_map(
            0.0,
            template=TEMPLATE,
            fiber=FIBER,
            spectrograph=SPECTROGRAPH,
            output_dir=parent / "rate_map_p0.0kms",
        )
        stage1 = prepare_stage1_cals(
            parent,
            rate0,
            spectrograph=SPECTROGRAPH,
            fiber=FIBER,
            extraction_aperture=EXTRACTION_APERTURE,
            wavesol=wavesol,
            fiberflat_mode=FIBERFLAT_IDENTITY,
        )
    rows = {name: [] for name in masks}
    mag_scale = template_ab_scale(TEMPLATE, mag_ab=3.05, filter_band="J")
    deposit_wave = np.asarray(
        getattr(geometric_hdf_wavesol(SPECTROGRAPH), f"wave_fib{FIBER}"),
        dtype=np.float64,
    )
    throughput = aperture_enclosed_fraction(
        deposit_wave,
        fiber=FIBER,
        spectrograph=SPECTROGRAPH,
        extraction_aperture=EXTRACTION_APERTURE,
    )
    print(
        f"template AB scale {mag_scale:.6e}; "
        f"aperture throughput median {np.median(throughput):.6f}",
        flush=True,
    )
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
            l0 = rate_map_to_l0(rate, spectrograph=SPECTROGRAPH)
            l2 = extract_and_blaze_l2(
                l0,
                output_dir=run_dir,
                fiber=FIBER,
                extraction_aperture=EXTRACTION_APERTURE,
                stage1_cals=stage1,
                save_result=False,
            )
            l2 = calibrate_extracted_to_template_flux(
                l2,
                deposit_wave,
                fiber=FIBER,
                spectrograph=SPECTROGRAPH,
                mag_scale=mag_scale,
                extraction_aperture=EXTRACTION_APERTURE,
                throughput=throughput,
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
    """Closed noiseless UTR through Stages 0-2, then both line lists.

    The ramp uses one identity detector flat, zero dark, and an identity
    nonlinearity for every injected RV. It is stored as float. The
    saturation threshold is :data:`UTR_SATURATION_DN`, above the 16-bit
    full well, so the PSF cores stay in the slope fit. The nonlinearity
    correction is left off: its reference ceiling is that same full well,
    and the forward ramp is already linear. The ccfopt list is the one
    rezeroed on the RV = 0 spectrum after the blackbody blaze correction.
    """
    from .e2e_support import IDENTITY_UTR_FORWARD_NONLIN_POLY
    from .ideal_spectrum_rv import _remove_run_dir
    from .simulate_up_the_ramp import (
        create_ramp_from_spectrum,
        get_default_stage0_primitives,
        run_stage0_simulation,
    )

    grid = np.asarray(
        INJECTED_RV_KM_S if injected_km_s is None else injected_km_s,
        dtype=np.float64,
    )
    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)

    shared: dict = {"cals": None}
    stage0 = get_default_stage0_primitives(
        run_bias_sub=False,
        run_nonlin_corr=False,
        run_jump_detec=False,
    )

    def _one_ramp(rv_km_s: float, run_dir: Path):
        kw = dict(
            spectrograph=SPECTROGRAPH,
            fibers=[FIBER],
            template_filename=TEMPLATE,
            mag_ab=3.05,
            filter_band="J",
            radial_velocity_km_s=float(rv_km_s),
            n_reads=N_READS,
            seed=0,
            poisson_noise=False,
            use_master_calibrations=False,
            register_stage1_sims=False,
            register_wavesol=False,
            save_ramp=False,
            extraction_aperture=float(EXTRACTION_APERTURE),
            # Identity forward model. kTC and read noise are zero so the
            # slope fit sees the painted rate. The ramp stays in float;
            # the saturation reference is raised with it so cores that
            # pass 65535 counts are still fit. The same calibration
            # models are reused for every trial.
            nonlin_coeffs=np.asarray(IDENTITY_UTR_FORWARD_NONLIN_POLY, dtype=np.float64),
            detflat_scale=0.0,
            dark_current=0.0,
            read_noise=0.0,
            kTC_noise=0.0,
            saturation_dn=UTR_SATURATION_DN,
            convert_to_uint16=False,
            clip_ramps=False,
        )
        if shared["cals"] is not None:
            kw["calibration_models"] = shared["cals"]
        _ramp, cals, rate = create_ramp_from_spectrum(str(run_dir), **kw)
        if shared["cals"] is None:
            shared["cals"] = cals
        l0 = run_stage0_simulation(_ramp, cals, str(run_dir), primitives=stage0)
        return np.asarray(rate), l0

    mask_name = f"{Path(TEMPLATE).stem}.utr.line_by_line.ccfopt.delta.mas"
    mask_missing = not (parent / mask_name).is_file()
    zero_dir = parent / "ramp_p0.0kms"
    l2_0 = None
    try:
        with quiet_pipeline_logging():
            rate0, l0_0 = _one_ramp(0.0, zero_dir)
            stage1 = _stage1_cals(parent, rate0, wavesol)
            if mask_missing:
                print(
                    "extracting UTR RV=0 spectrum for the ccfopt mask",
                    flush=True,
                )
                l2_0 = extract_and_blaze_l2(
                    l0_0,
                    output_dir=zero_dir,
                    fiber=FIBER,
                    extraction_aperture=EXTRACTION_APERTURE,
                    stage1_cals=stage1,
                    save_result=False,
                )
    finally:
        _remove_run_dir(zero_dir)
    masks = mask_paths()
    masks["ccfopt"] = utr_ccfopt_mask(parent, l2_0)
    rows = {name: [] for name in masks}
    for rv in grid:
        print(f"UTR {rv:.1f} km/s", flush=True)
        run_dir = parent / f"ramp_{float(rv):+.1f}kms".replace("+", "p").replace("-", "m")
        try:
            with quiet_pipeline_logging():
                _rate, l0 = _one_ramp(float(rv), run_dir)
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
    unit = "cm/s"
    for name, color in (("original", "C0"), ("ccfopt", "C1")):
        series = results[name]
        inj_km = series["injected_m_s"] / 1000.0
        bias_cm = (series["recovered_m_s"] - series["injected_m_s"]) * 100.0
        stats = series_stats(series)
        mean = stats["mean_bias_cm_s"]
        std = stats["std_delta_cm_s"]
        at0 = bias_cm[int(np.where(np.isclose(inj_km, 0.0))[0][0])]
        ax.plot(
            inj_km,
            bias_cm,
            "o-",
            ms=5,
            lw=1.2,
            color=color,
            label=(
                f"{name}: $\\mu$ = {mean:.2f} {unit}, "
                f"$\\sigma$ = {std:.2f} {unit}, "
                f"at 0 km/s {at0:.2f} {unit}"
            ),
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
