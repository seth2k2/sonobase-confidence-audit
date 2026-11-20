"""Re-run the HC18 test correction ablation with Ramanujan's ellipse perimeter for head circumference.

Ramanujan's approximation reproduces the official HC18 values from the expert outlines more closely
(median 0.66 mm) than the previous root-mean-square formula (median 1.34 mm). The model calls,
prompts, seeds and correction loop are unchanged (`run_correction_ablation_split`); only the
perimeter formula differs. Positive control: every overlap (IoU) column must equal the saved run.
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import logging
import math
import pathlib
from typing import Optional

import cv2
import numpy as np
import pandas as pd

import tools.run_experiments as runner
import tools.uncertainty_signals as signals
from tools.model_loader import MODEL_SPECS, load_sam2_predictor


def head_circumference_ramanujan_mm(mask: np.ndarray, pixel_spacing_mm: float) -> Optional[float]:
    """Same ellipse fit as `head_circumference_mm`; perimeter by Ramanujan's first approximation."""
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return None
    contours, _ = cv2.findContours(mask_u8, mode=cv2.RETR_EXTERNAL, method=cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if len(largest) < 5:
        return None
    try:
        (_, _), (ax1, ax2), _ = cv2.fitEllipse(largest)
    except cv2.error:
        return None
    if not (math.isfinite(ax1) and math.isfinite(ax2)) or ax1 <= 0 or ax2 <= 0:
        return None
    a = float(max(ax1, ax2)) * float(pixel_spacing_mm) / 2.0
    b = float(min(ax1, ax2)) * float(pixel_spacing_mm) / 2.0
    return math.pi * (3.0 * (a + b) - math.sqrt((3.0 * a + b) * (a + 3.0 * b)))


def main() -> int:
    base = paths.BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sonobase", choices=sorted(MODEL_SPECS))
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--saved", type=pathlib.Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.out = args.out or base / "work" / "corr_ablation_ramanujan" / f"{args.model}_HC18_test_corr_ablation.csv"
    args.saved = args.saved or base / "work" / "corr_ablation" / f"{args.model}_HC18_test_corr_ablation.csv"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signals.head_circumference_mm = head_circumference_ramanujan_mm
    runner.head_circumference_mm = head_circumference_ramanujan_mm
    predictor, _ = load_sam2_predictor(model_key=args.model, repo_dir=base / "sonobase", ckpt_path=base / "checkpoints" / MODEL_SPECS[args.model]["ckpt_filename"], device=args.device)
    new = runner.run_correction_ablation_split(
        model_key=args.model, predictor=predictor, repo_dir=base / "sonobase", dataset="HC18", split="test",
        saus_dir=base / "work" / "SaUS", ann_dir=base / "work" / "SaUS_Annotation" / "38_pt_8_bm_7_ext_v2", meta_dir=base / "work" / "metadata",
        out_csv=args.out, protocols=runner.DEFAULT_PROTOCOLS, n_corr_clicks=3, device=args.device,
    )
    saved = pd.read_csv(args.saved)
    keys = ["sample_id", "obj_id", "prompt_protocol", "corr_regime"]
    both = saved.merge(new, on=keys, suffixes=("_saved", "_new"))
    worst = max(float((both[f"{c}_saved"] - both[f"{c}_new"]).abs().max()) for c in ("iou", "iou_c1", "iou_c2", "iou_c3"))
    print(f"rows saved={len(saved)} new={len(new)} matched={len(both)} | max IoU difference vs saved run: {worst:.2e}")
    return 0 if len(both) == len(saved) and worst < 1e-9 else 1


if __name__ == "__main__":
    raise SystemExit(main())
