# CCF line masks (`.mask.fits`)

## File format

A line mask is a FITS file ending in `.mask.fits`, read and written with
:class:`hispecdrp.primitives.utils.line_masks.LineMask`:

- The primary HDU has no data. Its header holds `OPTIMIZED` (true or false) and the values
  that describe how the mask was made, such as the generator and its parameters.
- The `LINES` table holds `CENTER` (vacuum line center, microns) and `WEIGHT` (the line depth
  relative to a continuum of 1, in a relative sense).
- An optimized mask also has `RVBIAS` (m/s), `WAVEBIAS` (microns), `ORDER` (the echelle order the
  bias was measured in) and `FIBER` (1, 2 or 3). It has one row per line for each order and fiber
  the line was measured in. `CENTER` stays the original line center; the CCF puts the line at
  `CENTER + WAVEBIAS` in that order and fiber.

Masks store no line widths. The line-mask CCF of `StellarRVCCFPrimitive` gives every line the
width set by its `mask_line_width` parameter. It also rejects blended, shallow and asymmetric lines
itself, with its `mask_blend_separation`, `mask_max_blend_ratio`, `mask_min_depth` and
`mask_max_asymmetry` parameters, because whether a line is blended depends on how broad the lines
are in the observed spectrum.

The PHOENIX masks (intrinsic and rvbias-corrected) are built on demand next to the PHOENIX
download by :mod:`hispecdrp.primitives.utils.line_masks`; they are not packaged here. The
intrinsic mask keeps every line bottom, blended or not.

## Packaged BT-Settl masks

The `*.mask.fits` files here were converted from the older two-column `*.delta.mas` files
(vacuum nm, weight), which stay in this directory until they are deleted. The three-column
`*.tophat.mas` files had the same centers and weights as the delta files, so they have no
`.mask.fits` counterpart.

| File pattern | Role |
|--------------|------|
| `<template_stem>.mask.fits` | Depth-weighted mask from :func:`~hispecdrp.utils.line_mask_utils.build_line_mask_from_template` with :data:`~hispecdrp.utils.line_mask_utils.OPTIMAL_TEMPLATE_MASK_BUILD_KW` (continuum-normalized depth ≥ 10%; deblend + telluric gate + saturated-core floor). Regenerate with `python hispecdrp/data/ccf_masks/regenerate_template_masks.py`. |
| `<template_stem>.ccfopt.mask.fits` | CCF-contrast–optimized mask: a static rest-frame refinement of the seed mask so that line-by-line stellar RV is unbiased at injected RV = 0, with weights tracking CCF contrast. |
| `<template_stem>.lsf.ccfopt.mask.fits` | CCF-opt mask built on an LSF-matched ideal L2 (HDF PSF → 1-D LSF). The packaged lte040 file covers a smoke order range (110–111) only. |

:data:`~hispecdrp.utils.line_mask_utils.RELAXED_TEMPLATE_MASK_BUILD_KW` (no deblend /
telluric / floor) remains for **seed** masks in ccfopt bias-cull notebooks — do not
overwrite the packaged `*.mask.fits` with that path (BT-Settl stellar-RV tests expect the
optimal products).

### Regenerating the CCF-opt masks

The canonical regenerator reuses the order-scan product tree:

```text
hispecdrp/simulations/notebooks/ccfopt_bias_cull_from_order_scan.ipynb
```

That notebook re-zeros each seed line at inject = 0 (`λ' = λ × (1 + RV/c)`), sets weight ∝
`|Gaussian CCF contrast|`, runs line-by-line RV at several injected RVs and drops lines with
large inject bias. A shorter path that only rezeros on a single inj0 L2 remains in
`ccfopt_mask_from_sim.ipynb`. (The notebooks still use the old mask API.)

A faster **template-only** path (no ZEMAX / Stage 0–2) is:

```bash
python hispecdrp/data/ccf_masks/regenerate_ccfopt_masks.py
```

LSF-matched masks (slow; needs the HDF model):

```bash
python hispecdrp/data/ccf_masks/regenerate_lsf_ccfopt_masks.py \
  --template lte040.0-4.5-0.0a+0.0.BT-Settl.spec.7.h5 --fiber 2
```

Use LSF masks for ideal-spectrum / fidelity diagnostics; keep E2E `*.ccfopt.mask.fits`
(from blaze L2) as the on-sky-like science mask.

`StellarRVCCFPrimitive` no longer uses these masks by default: with `mask=None` it uses the
PHOENIX mask for the target's Gaia Teff and logg. The E2E simulations still pass the lte049
**ccfopt** mask explicitly, from
:func:`hispecdrp.utils.line_mask_utils.packaged_default_line_mask_path` (basename
:data:`hispecdrp.utils.line_mask_utils.DEFAULT_PACKAGED_LINE_MASK_BASENAME`, fallback: the
packaged `lte049...mask.fits`).

### Segment widths of the old tophat masks

`python hispecdrp/data/ccf_masks/plot_mask_widths.py` plots the segment half-width against the line
center for the old `*.tophat.mas` files (writes `mask_width_vs_wavelength.png`).

---

## Relationship to KPF mask-line logic

The **mask-shifted CCF** *algorithm* implemented in HISPEC DRP (velocity loop,
Doppler-shifted segments, pixel overlap, Gaussian fit to the CCF) is **inspired by
public descriptions** of the Keck **KPF** pipeline’s mask-line RV approach, in particular
the structure of mask line tables and barycentric/velocity bookkeeping discussed in:

- **KPF-Pipeline** (Keck Data Reduction Pipelines), radial velocity module — e.g.  
  `alg_rv_mask_line.py` at commit `81609b0ac0ab6d12536fb771bfdd0112001340c3`:  
  <https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/blob/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src/alg_rv_mask_line.py>  
- **Same module tree:**  
  <https://github.com/Keck-DataReductionPipelines/KPF-Pipeline/tree/81609b0ac0ab6d12536fb771bfdd0112001340c3/modules/radial_velocity/src>

HISPEC DRP’s Python/Numba code is an **independent implementation** for HISPEC L2 data;
it is **not** a copy of KPF proprietary source.
