#!/usr/bin/env python3
"""
Regenerate CCF line masks from packaged BT-Settl templates.

For each ``*.h5`` under ``hispecdrp/data/templates/``, writes ``<stem>.mask.fits``, the
**optimal** mask from :func:`hispecdrp.utils.line_mask_utils.build_line_mask_from_template`
using :data:`hispecdrp.utils.line_mask_utils.OPTIMAL_TEMPLATE_MASK_BUILD_KW`
(depth ≥ 10%; deblend + telluric gate + saturated-core floor).

For maximum-line-count **seed** masks (no deblend / telluric / floor), pass
:data:`~hispecdrp.utils.line_mask_utils.RELAXED_TEMPLATE_MASK_BUILD_KW` to
:func:`~hispecdrp.utils.line_mask_utils.build_line_mask_from_template` from a notebook
or one-off script — do **not** overwrite the packaged ``*.mask.fits`` products with
that path (BT-Settl stellar-RV unit tests and Stage-2 defaults expect optimal).

Run from the repository root (after ``pip install -e .`` or with ``PYTHONPATH`` set)::

    python hispecdrp/data/ccf_masks/regenerate_template_masks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def main() -> None:
    from hispecdrp.utils.line_mask_utils import (
        OPTIMAL_TEMPLATE_MASK_BUILD_KW,
        build_line_mask_from_template,
    )

    masks_dir = _HERE.parent
    templates_dir = _REPO_ROOT / "hispecdrp" / "data" / "templates"
    h5_list = sorted(templates_dir.glob("*.h5"))
    if not h5_list:
        raise SystemExit(f"No *.h5 templates under {templates_dir}")

    masks_dir.mkdir(parents=True, exist_ok=True)
    for tpl in h5_list:
        out = masks_dir / f"{tpl.stem}.mask.fits"
        print(f"optimal: {tpl.name} -> {out.name}")
        _path, line_mask = build_line_mask_from_template(
            str(tpl),
            output_path=str(out),
            masks_directory=str(masks_dir),
            **OPTIMAL_TEMPLATE_MASK_BUILD_KW,
        )
        print(f"  wrote {len(line_mask)} lines")


if __name__ == "__main__":
    main()
