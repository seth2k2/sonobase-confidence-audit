"""Uncertainty, calibration, prompt-perturbation, and clinical biometry signals.

Covers:
- Pillar 2: zero-cost single-pass signals (multimask margin, consensus IoU, logit stability,
  foreground/boundary predictive entropy) and cached-encoder PPU (deterministic structured
  ring/box grid vs. seeded random jitter).
- Pillar 3: exact SonoBase HC18 ellipse fitting (`ellipse_fit.py`) + Hadlock 1984 GA dating
  (`ga_dating.py`), plus task-space biometric dispersion from multimask, logit-thresholding,
  and structured PPU.
"""

from __future__ import annotations

import json
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Basic mask metrics
# ---------------------------------------------------------------------------


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = np.asarray(pred) > 0
    gt_b = np.asarray(gt) > 0
    inter = int(np.logical_and(pred_b, gt_b).sum())
    union = int(np.logical_or(pred_b, gt_b).sum())
    if union == 0:
        return 1.0
    return float(inter / union)


def compute_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_b = np.asarray(pred) > 0
    gt_b = np.asarray(gt) > 0
    inter = int(np.logical_and(pred_b, gt_b).sum())
    denom = int(pred_b.sum() + gt_b.sum())
    if denom == 0:
        return 1.0
    return float(2 * inter / denom)


def mean_pairwise_iou(masks: Sequence[np.ndarray]) -> float:
    n = len(masks)
    if n < 2:
        return 1.0
    vals = []
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(compute_iou(masks[i], masks[j]))
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Exact SonoBase HC18 biometry (matching ellipse_fit.py & ga_dating.py)
# ---------------------------------------------------------------------------


def head_circumference_mm(mask: np.ndarray, pixel_spacing_mm: float) -> Optional[float]:
    """Fit ellipse to largest contour and compute Euler/RMS perimeter in mm.

    Exact match to `nemo_cv.components.analysis.measurements.ellipse_fit.head_circumference_mm`.
    """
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
    major_mm = float(max(ax1, ax2)) * float(pixel_spacing_mm)
    minor_mm = float(min(ax1, ax2)) * float(pixel_spacing_mm)
    return math.pi * math.sqrt((major_mm ** 2 + minor_mm ** 2) / 2.0)


def hc_to_ga_days(hc_mm: float) -> float:
    """Hadlock 1984 GA dating from head circumference (mm -> days).

    Exact match to `nemo_cv.components.analysis.measurements.ga_dating.hc_to_ga_days`.
    """
    hc_cm = float(hc_mm) / 10.0
    ga_weeks = 8.96 + 0.540 * hc_cm + 0.0003 * (hc_cm ** 3)
    return float(ga_weeks * 7.0)


# ---------------------------------------------------------------------------
# Zero-cost single-pass uncertainty signals
# ---------------------------------------------------------------------------


def _sigmoid_stable(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x, dtype=np.float32)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    exp_x = np.exp(x[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _binary_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def compute_single_pass_signals(
    masks: np.ndarray,
    scores: np.ndarray,
    low_res_logits: np.ndarray,
) -> Dict[str, float]:
    """Extract all zero-cost single-pass quality/uncertainty signals from a multimask forward pass.

    Args:
        masks: (C, H, W) binary/float masks (C=3 for multimask_output=True).
        scores: (C,) predicted IoU scores from SAM2 decoder.
        low_res_logits: (C, 256, 256) low-resolution mask logits.

    Returns:
        Dictionary of scalar signals. Higher = better quality for *_iou / *_stability / *_margin /
        *_prob signals; higher = MORE uncertain for *_entropy / *_std signals.
    """
    scores_f = np.asarray(scores, dtype=np.float64).ravel()
    order = np.argsort(scores_f)[::-1]
    best = int(order[0])
    second = int(order[1]) if len(order) > 1 else best

    pred_iou = float(scores_f[best])
    second_iou = float(scores_f[second])
    margin = float(pred_iou - second_iou) if len(order) > 1 else 0.0
    score_std = float(np.std(scores_f)) if len(order) > 1 else 0.0

    # Multimask consensus computed on 256x256 logits (fast, resolution-invariant) and native masks
    lr_masks = [low_res_logits[c] > 0.0 for c in range(len(scores_f))]
    mm_consensus_iou = mean_pairwise_iou(lr_masks)
    mm_top2_iou = compute_iou(lr_masks[best], lr_masks[second]) if len(order) > 1 else 1.0

    # Logit stability at delta = 1.0 and delta = 2.0 on selected 256x256 logits
    sel_logits = np.asarray(low_res_logits[best], dtype=np.float32)
    m_pos1 = sel_logits > 1.0
    m_neg1 = sel_logits > -1.0
    logit_stab_d1 = compute_iou(m_pos1, m_neg1)

    m_pos2 = sel_logits > 2.0
    m_neg2 = sel_logits > -2.0
    logit_stab_d2 = compute_iou(m_pos2, m_neg2)

    # Predictive entropy restricted to foreground + morphological boundary band (avoids background dilution)
    probs = _sigmoid_stable(sel_logits)
    ent = _binary_entropy(probs)
    fg = (sel_logits > 0.0).astype(np.uint8)
    kernel = np.ones((5, 5), dtype=np.uint8)
    dilated = cv2.dilate(fg, kernel, iterations=1) > 0
    eroded = cv2.erode(fg, kernel, iterations=1) > 0
    boundary_band = np.logical_and(dilated, np.logical_not(eroded))

    fg_or_band = np.logical_or(fg > 0, boundary_band)
    if np.any(fg_or_band):
        ent_fg_band = float(np.mean(ent[fg_or_band]))
    else:
        ent_fg_band = float(np.mean(ent))

    if np.any(boundary_band):
        ent_boundary = float(np.mean(ent[boundary_band]))
    else:
        ent_boundary = ent_fg_band

    # Probability-band uncertainty: fraction of uncertain pixels relative to foreground area
    uncertain_px = np.logical_and(probs > 0.1, probs < 0.9)
    fg_area = max(int(fg.sum()), 1)
    uncertain_area_ratio = float(uncertain_px.sum() / fg_area)
    ent_prob_band = float(np.mean(ent[uncertain_px])) if np.any(uncertain_px) else 0.0
    mean_fg_prob = float(np.mean(probs[fg > 0])) if int(fg.sum()) > 0 else 0.0

    return {
        "model_predicted_iou": pred_iou,
        "score_0": float(scores_f[0]) if len(scores_f) > 0 else float("nan"),
        "score_1": float(scores_f[1]) if len(scores_f) > 1 else float("nan"),
        "score_2": float(scores_f[2]) if len(scores_f) > 2 else float("nan"),
        "best_mask_idx": float(best),
        "multimask_margin": margin,
        "multimask_score_std": score_std,
        "multimask_consensus_iou": mm_consensus_iou,
        "multimask_top2_iou": mm_top2_iou,
        "logit_stability_d1": logit_stab_d1,
        "logit_stability_d2": logit_stab_d2,
        "pred_entropy_fg_band": ent_fg_band,
        "pred_entropy_boundary": ent_boundary,
        "pred_entropy_prob_band": ent_prob_band,
        "uncertain_area_ratio": uncertain_area_ratio,
        "mean_fg_prob": mean_fg_prob,
    }


# ---------------------------------------------------------------------------
# GT-free prompt perturbation generators (PPU Comparator: Structured vs Random)
# ---------------------------------------------------------------------------


def point_perturbation_radius(pred_mask: np.ndarray, image_hw: Tuple[int, int]) -> float:
    """GT-free perturbation radius derived only from initial predicted mask & image size."""
    h, w = image_hw
    area = int(np.sum(np.asarray(pred_mask) > 0))
    if area > 0:
        eq_r = math.sqrt(area / math.pi)
        return float(np.clip(0.15 * eq_r, 4.0, 25.0))
    return float(np.clip(0.02 * min(h, w), 4.0, 20.0))


def generate_structured_point_grid(
    point_xy: np.ndarray,
    radius: float,
    image_hw: Tuple[int, int],
    k: int = 8,
) -> List[np.ndarray]:
    """Deterministic ring of K points around the issued prompt (zero seed variance)."""
    h, w = image_hw
    x0, y0 = float(point_xy[0]), float(point_xy[1])
    pts = []
    for i in range(k):
        theta = 2.0 * math.pi * i / k
        x = float(np.clip(x0 + radius * math.cos(theta), 0.0, w - 1.0))
        y = float(np.clip(y0 + radius * math.sin(theta), 0.0, h - 1.0))
        pts.append(np.array([x, y], dtype=np.float32))
    return pts


def generate_random_point_perturbations(
    point_xy: np.ndarray,
    radius: float,
    image_hw: Tuple[int, int],
    rng: np.random.Generator,
    k: int = 8,
) -> List[np.ndarray]:
    """Uniform random disk/square jitter around issued point prompt."""
    h, w = image_hw
    x0, y0 = float(point_xy[0]), float(point_xy[1])
    pts = []
    for _ in range(k):
        dx = float(rng.uniform(-radius, radius))
        dy = float(rng.uniform(-radius, radius))
        x = float(np.clip(x0 + dx, 0.0, w - 1.0))
        y = float(np.clip(y0 + dy, 0.0, h - 1.0))
        pts.append(np.array([x, y], dtype=np.float32))
    return pts


def _clamp_box(box: Sequence[float], image_hw: Tuple[int, int]) -> np.ndarray:
    h, w = image_hw
    x0, y0, x1, y1 = (float(v) for v in box)
    x0, x1 = sorted((float(np.clip(x0, 0.0, w - 1.0)), float(np.clip(x1, 0.0, w - 1.0))))
    y0, y1 = sorted((float(np.clip(y0, 0.0, h - 1.0)), float(np.clip(y1, 0.0, h - 1.0))))
    if x1 - x0 < 1.0:
        x0, x1 = max(0.0, min(x0, w - 2.0)), min(w - 1.0, max(x1, x0 + 1.0))
    if y1 - y0 < 1.0:
        y0, y1 = max(0.0, min(y0, h - 2.0)), min(h - 1.0, max(y1, y0 + 1.0))
    return np.array([x0, y0, x1, y1], dtype=np.float32)


def generate_structured_box_grid(
    box_xyxy: np.ndarray,
    image_hw: Tuple[int, int],
    frac: float = 0.08,
    max_px: float = 15.0,
) -> List[np.ndarray]:
    """Deterministic 8-perturbation box grid: 4 shifts + 2 scales + 2 aspect perturbations."""
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    dx = max(2.0, min((x1 - x0) * frac, max_px))
    dy = max(2.0, min((y1 - y0) * frac, max_px))
    deltas = [
        (+dx, 0.0, +dx, 0.0),    # shift right
        (-dx, 0.0, -dx, 0.0),    # shift left
        (0.0, +dy, 0.0, +dy),    # shift down
        (0.0, -dy, 0.0, -dy),    # shift up
        (-dx, -dy, +dx, +dy),    # expand
        (+dx, +dy, -dx, -dy),    # shrink
        (-dx, +dy, +dx, -dy),    # wider, shorter
        (+dx, -dy, -dx, +dy),    # narrower, taller
    ]
    return [_clamp_box([x0 + a, y0 + b, x1 + c, y1 + d], image_hw) for a, b, c, d in deltas]


def generate_random_box_perturbations(
    box_xyxy: np.ndarray,
    image_hw: Tuple[int, int],
    rng: np.random.Generator,
    k: int = 8,
    frac: float = 0.08,
    max_px: float = 15.0,
) -> List[np.ndarray]:
    """Random corner jitter around issued box prompt."""
    x0, y0, x1, y1 = (float(v) for v in box_xyxy)
    dx = max(2.0, min((x1 - x0) * frac, max_px))
    dy = max(2.0, min((y1 - y0) * frac, max_px))
    boxes = []
    for _ in range(k):
        off = rng.uniform(-1.0, 1.0, size=4) * np.array([dx, dy, dx, dy])
        boxes.append(_clamp_box([x0 + off[0], y0 + off[1], x1 + off[2], y1 + off[3]], image_hw))
    return boxes


def summarize_ppu(
    base_lr_mask: np.ndarray,
    pert_lr_masks: Sequence[np.ndarray],
    pert_scores: Sequence[float],
    prefix: str,
) -> Dict[str, float]:
    """Aggregate PPU stability metrics against base mask and pairwise among perturbations."""
    ious_vs_base = [compute_iou(base_lr_mask, m) for m in pert_lr_masks]
    pw_iou = mean_pairwise_iou(pert_lr_masks)
    sc = np.asarray(pert_scores, dtype=np.float64)
    return {
        f"{prefix}_mean_iou": float(np.mean(ious_vs_base)),
        f"{prefix}_min_iou": float(np.min(ious_vs_base)),
        f"{prefix}_std_iou": float(np.std(ious_vs_base)),
        f"{prefix}_pairwise_iou": float(pw_iou),
        f"{prefix}_score_mean": float(np.mean(sc)),
        f"{prefix}_score_std": float(np.std(sc)),
    }


# ---------------------------------------------------------------------------
# Pillar 3: Task-Space Clinical Biometry Uncertainty (HC18)
# ---------------------------------------------------------------------------


def compute_hc18_biometry_signals(
    orig_hw: Tuple[int, int],
    pixel_spacing_mm: float,
    multimask_native: np.ndarray,
    multimask_scores: np.ndarray,
    sel_low_res_logits: np.ndarray,
    ppu_struct_native_masks: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, float]:
    """Propagate mask hypotheses through exact ellipse-fit + Hadlock GA dating.

    Computes:
    - Base predicted HC (mm) and GA (days).
    - Zero-cost multimask HC/GA dispersion (`mm_hc_std`, `mm_hc_range`, `mm_ga_std`).
    - Zero-cost logit-threshold HC/GA span (`logit_hc_span`, `logit_ga_span`) at L > {-1, 0, +1}.
    - Structured-PPU HC/GA dispersion (`ppu_struct_hc_std`, `ppu_struct_hc_iqr`, `ppu_struct_ga_std`).
    """
    h, w = orig_hw
    scores_f = np.asarray(multimask_scores, dtype=np.float64).ravel()
    best = int(np.argmax(scores_f))

    # 1. Multimask candidates (3 hypotheses, zero extra decoder passes)
    mm_hcs: List[float] = []
    mm_gas: List[float] = []
    pred_hc = float("nan")
    pred_ga = float("nan")
    for idx in range(multimask_native.shape[0]):
        hc = head_circumference_mm(multimask_native[idx], pixel_spacing_mm)
        if hc is not None:
            ga = hc_to_ga_days(hc)
            mm_hcs.append(hc)
            mm_gas.append(ga)
            if idx == best:
                pred_hc = hc
                pred_ga = ga

    mm_hc_std = float(np.std(mm_hcs)) if len(mm_hcs) >= 2 else float("nan")
    mm_hc_range = float(np.max(mm_hcs) - np.min(mm_hcs)) if len(mm_hcs) >= 2 else float("nan")
    mm_ga_std = float(np.std(mm_gas)) if len(mm_gas) >= 2 else float("nan")
    mm_ga_range = float(np.max(mm_gas) - np.min(mm_gas)) if len(mm_gas) >= 2 else float("nan")

    # 2. Zero-cost logit-threshold biometry span: upsample 256x256 logits to native (H, W)
    # and evaluate HC at thresholds {-1.0, 0.0, +1.0}.
    lr_up = cv2.resize(
        np.asarray(sel_low_res_logits, dtype=np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    hc_neg = head_circumference_mm(lr_up > -1.0, pixel_spacing_mm)
    hc_pos = head_circumference_mm(lr_up > 1.0, pixel_spacing_mm)
    if hc_neg is not None and hc_pos is not None:
        logit_hc_span = float(abs(hc_neg - hc_pos))
        logit_ga_span = float(abs(hc_to_ga_days(hc_neg) - hc_to_ga_days(hc_pos)))
    else:
        logit_hc_span = float("nan")
        logit_ga_span = float("nan")

    # 3. Structured PPU biometry dispersion (K=8 perturbations)
    ppu_hc_std = float("nan")
    ppu_hc_iqr = float("nan")
    ppu_hc_range = float("nan")
    ppu_ga_std = float("nan")
    ppu_hc_fail_rate = float("nan")
    if ppu_struct_native_masks:
        ppu_hcs: List[float] = []
        ppu_gas: List[float] = []
        n_fail = 0
        for m in ppu_struct_native_masks:
            hc = head_circumference_mm(m, pixel_spacing_mm)
            if hc is None:
                n_fail += 1
            else:
                ppu_hcs.append(hc)
                ppu_gas.append(hc_to_ga_days(hc))
        ppu_hc_fail_rate = float(n_fail / len(ppu_struct_native_masks))
        if len(ppu_hcs) >= 2:
            ppu_hc_std = float(np.std(ppu_hcs))
            q75, q25 = np.percentile(ppu_hcs, [75, 25])
            ppu_hc_iqr = float(q75 - q25)
            ppu_hc_range = float(np.max(ppu_hcs) - np.min(ppu_hcs))
            ppu_ga_std = float(np.std(ppu_gas))

    return {
        "pred_hc_mm": pred_hc,
        "pred_ga_days": pred_ga,
        "mm_hc_std": mm_hc_std,
        "mm_hc_range": mm_hc_range,
        "mm_ga_std": mm_ga_std,
        "mm_ga_range": mm_ga_range,
        "logit_hc_span": logit_hc_span,
        "logit_ga_span": logit_ga_span,
        "ppu_struct_hc_std": ppu_hc_std,
        "ppu_struct_hc_iqr": ppu_hc_iqr,
        "ppu_struct_hc_range": ppu_hc_range,
        "ppu_struct_ga_std": ppu_ga_std,
        "ppu_struct_hc_fail_rate": ppu_hc_fail_rate,
    }


# ---------------------------------------------------------------------------
# Pillar 3 (Second Biometry Dataset): Exact SonoBase CAMUS Simpson's Biplane
# LV Cavity Volume (mL) & Ejection Fraction (%)
# ---------------------------------------------------------------------------


def _max_true_run(samples: np.ndarray) -> int:
    """Length of the longest contiguous True run in a 1-D boolean array."""
    if samples.size == 0 or not samples.any():
        return 0
    padded = np.empty(samples.size + 2, dtype=bool)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = samples
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    return int(np.max(ends - starts)) if starts.size else 0


def lv_simpsons_from_mask(
    mask: np.ndarray,
    pixel_spacing_mm: float = 0.308,
    num_discs: int = 20,
    base_band_fraction: float = 0.10,
) -> Optional[Dict[str, object]]:
    """Simpson's monoplane LV cavity volume (mL) + per-disc diameters.

    Bit-for-bit identical to `nemo_cv.components.analysis.measurements.simpsons_biplane.lv_volume_simpsons`.
    """
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    if int(mask_u8.sum()) == 0:
        return None
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 5:
        return None

    xs, ys = contour[:, 0], contour[:, 1]
    apex_idx = int(np.argmin(ys))
    apex = np.array([float(xs[apex_idx]), float(ys[apex_idx])], dtype=np.float64)

    y_min, y_max = float(ys.min()), float(ys.max())
    height_px = y_max - y_min
    if height_px < 1.0:
        return None

    band_mask = ys >= (y_max - base_band_fraction * height_px)
    band_xs = xs[band_mask]
    band_ys = ys[band_mask]
    if band_xs.size < 2:
        return None

    i_left = int(np.argmin(band_xs))
    i_right = int(np.argmax(band_xs))
    base = np.array(
        [
            (float(band_xs[i_left]) + float(band_xs[i_right])) / 2.0,
            (float(band_ys[i_left]) + float(band_ys[i_right])) / 2.0,
        ],
        dtype=np.float64,
    )

    axis_vec = apex - base
    length_px = float(np.linalg.norm(axis_vec))
    if length_px < 5.0:
        return None

    h_px = length_px / num_discs
    axis_unit = axis_vec / length_px
    perp = np.array([-axis_unit[1], axis_unit[0]], dtype=np.float64)

    H, W = mask_u8.shape
    max_radius = float(max(H, W))
    n_samples = int(2 * max_radius) + 4
    t = np.linspace(0.0, 1.0, n_samples, dtype=np.float64)
    offset_vec = (2.0 * t - 1.0)[:, None] * (perp * max_radius)[None, :]
    step = float(2.0 * max_radius) / max(n_samples - 1, 1)

    diameters: List[float] = []
    volume_px = 0.0
    for i in range(num_discs):
        disc_center = base + axis_unit * h_px * (i + 0.5)
        pts = np.round(disc_center[None, :] + offset_vec).astype(np.int32)
        valid = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        pts = pts[valid]
        if pts.size == 0:
            d = 0.0
        else:
            best_run = _max_true_run(mask_u8[pts[:, 1], pts[:, 0]] > 0)
            d = float(best_run) if best_run <= 1 else float(best_run) * step
        diameters.append(d)
        volume_px += math.pi * (d / 2.0) ** 2 * h_px

    vol_ml = float(volume_px) * (float(pixel_spacing_mm) ** 3) / 1000.0
    return {
        "volume_ml": vol_ml,
        "volume_px": float(volume_px),
        "length_px": length_px,
        "diameters_px": diameters,
    }


def biplane_ase_volume_ml(
    length_4ch: float,
    diameters_4ch: Sequence[float],
    length_2ch: float,
    diameters_2ch: Sequence[float],
    pixel_spacing_mm: float = 0.308,
) -> Optional[float]:
    """ASE disc-paired biplane LV volume (mL) — Lang RM et al., JASE 2015."""
    if not diameters_4ch or not diameters_2ch or len(diameters_4ch) != len(diameters_2ch):
        return None
    L = max(float(length_4ch), float(length_2ch))
    if L <= 0.0:
        return None
    h_px = L / len(diameters_4ch)
    pair_sum = sum(float(a) * float(b) for a, b in zip(diameters_4ch, diameters_2ch))
    vol_mm3 = (math.pi / 4.0) * (float(pixel_spacing_mm) ** 3) * h_px * pair_sum
    return float(vol_mm3 / 1000.0)


def biplane_ef_pct(edv_ml: float, esv_ml: float) -> float:
    """Left ventricular ejection fraction (%) = (EDV - ESV) / EDV * 100."""
    if not (math.isfinite(edv_ml) and math.isfinite(esv_ml)) or edv_ml <= 0.0:
        return float("nan")
    return float((edv_ml - esv_ml) / edv_ml * 100.0)


def _encode_simpsons_compact(res: Optional[Dict[str, object]]) -> str:
    if res is None:
        return ""
    payload = [round(float(res["length_px"]), 2)] + [round(float(d), 2) for d in res["diameters_px"]]
    return json.dumps(payload, separators=(",", ":"))


def decode_simpsons_compact(text: object) -> Optional[Tuple[float, List[float]]]:
    if text is None or (isinstance(text, float) and not math.isfinite(text)):
        return None
    s = str(text).strip()
    if not s:
        return None
    try:
        arr = json.loads(s)
        if not isinstance(arr, list) or len(arr) < 2:
            return None
        return float(arr[0]), [float(x) for x in arr[1:]]
    except Exception:
        return None


def compute_camus_biometry_signals(
    orig_hw: Tuple[int, int],
    pixel_spacing_mm: float,
    multimask_native: np.ndarray,
    multimask_scores: np.ndarray,
    sel_low_res_logits: np.ndarray,
    ppu_struct_native_masks: Optional[Sequence[np.ndarray]] = None,
) -> Dict[str, object]:
    """Propagate LV-endocardium mask hypotheses through Simpson's volume (mL).

    Computes:
    - Base predicted LV cavity volume (mL) + compact per-disc JSON for ASE biplane EF.
    - Zero-cost multimask volume dispersion (`mm_vol_std`, `mm_vol_range`).
    - Zero-cost logit-threshold volume span (`logit_vol_neg_ml`, `logit_vol_pos_ml`, `logit_vol_span`)
      at L > {-1, +1} + compact disc JSONs for exact patient-level ASE logit-EF span.
    - Structured-PPU volume dispersion (`ppu_struct_vol_std`, `ppu_struct_vol_iqr`, `ppu_struct_vol_range`)
      + compact per-perturbation volume list JSON for patient-level PPU EF dispersion.
    """
    h, w = orig_hw
    scores_f = np.asarray(multimask_scores, dtype=np.float64).ravel()
    best = int(np.argmax(scores_f))

    mm_vols: List[float] = []
    pred_vol = float("nan")
    pred_discs_json = ""
    for idx in range(multimask_native.shape[0]):
        res = lv_simpsons_from_mask(multimask_native[idx], pixel_spacing_mm)
        if res is not None:
            v = float(res["volume_ml"])
            mm_vols.append(v)
            if idx == best:
                pred_vol = v
                pred_discs_json = _encode_simpsons_compact(res)

    mm_vol_std = float(np.std(mm_vols)) if len(mm_vols) >= 2 else float("nan")
    mm_vol_range = float(np.max(mm_vols) - np.min(mm_vols)) if len(mm_vols) >= 2 else float("nan")

    # Zero-cost logit-threshold volume span at L > -1.0 (outer/upper) and L > +1.0 (inner/lower)
    lr_up = cv2.resize(
        np.asarray(sel_low_res_logits, dtype=np.float32),
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )
    res_neg = lv_simpsons_from_mask(lr_up > -1.0, pixel_spacing_mm)
    res_pos = lv_simpsons_from_mask(lr_up > 1.0, pixel_spacing_mm)
    if res_neg is not None and res_pos is not None:
        v_neg = float(res_neg["volume_ml"])
        v_pos = float(res_pos["volume_ml"])
        logit_vol_span = float(abs(v_neg - v_pos))
    else:
        v_neg = float(res_neg["volume_ml"]) if res_neg is not None else float("nan")
        v_pos = float(res_pos["volume_ml"]) if res_pos is not None else float("nan")
        logit_vol_span = float("nan")

    # Structured PPU volume dispersion (K=8)
    ppu_vol_std = float("nan")
    ppu_vol_iqr = float("nan")
    ppu_vol_range = float("nan")
    ppu_vol_fail_rate = float("nan")
    ppu_vols_json = ""
    if ppu_struct_native_masks:
        ppu_vols: List[float] = []
        ppu_vols_raw: List[Optional[float]] = []
        n_fail = 0
        for m in ppu_struct_native_masks:
            res = lv_simpsons_from_mask(m, pixel_spacing_mm)
            if res is None:
                n_fail += 1
                ppu_vols_raw.append(None)
            else:
                v = float(res["volume_ml"])
                ppu_vols.append(v)
                ppu_vols_raw.append(round(v, 3))
        ppu_vol_fail_rate = float(n_fail / len(ppu_struct_native_masks))
        ppu_vols_json = json.dumps(ppu_vols_raw, separators=(",", ":"))
        if len(ppu_vols) >= 2:
            ppu_vol_std = float(np.std(ppu_vols))
            q75, q25 = np.percentile(ppu_vols, [75, 25])
            ppu_vol_iqr = float(q75 - q25)
            ppu_vol_range = float(np.max(ppu_vols) - np.min(ppu_vols))

    return {
        "pred_lv_vol_ml": pred_vol,
        "simpsons_discs_json": pred_discs_json,
        "mm_vol_std": mm_vol_std,
        "mm_vol_range": mm_vol_range,
        "logit_vol_neg_ml": v_neg,
        "logit_vol_pos_ml": v_pos,
        "logit_vol_span": logit_vol_span,
        "logit_vol_neg_discs_json": _encode_simpsons_compact(res_neg),
        "logit_vol_pos_discs_json": _encode_simpsons_compact(res_pos),
        "ppu_struct_vol_std": ppu_vol_std,
        "ppu_struct_vol_iqr": ppu_vol_iqr,
        "ppu_struct_vol_range": ppu_vol_range,
        "ppu_struct_vol_fail_rate": ppu_vol_fail_rate,
        "ppu_struct_vols_json": ppu_vols_json,
    }


# ---------------------------------------------------------------------------
# Pillar 4: Realistic Human-Like Noisy Interactive Correction Clicks
# ---------------------------------------------------------------------------


def noisy_human_correction_point(
    gt_mask: np.ndarray,
    current_pred: np.ndarray,
    rng: np.random.Generator,
    base_next_pt_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, int]],
    sigma_frac: float = 0.015,
    min_sigma_px: float = 4.0,
    max_sigma_px: float = 12.0,
) -> Tuple[np.ndarray, int]:
    """Simulate imperfect clinician click localization around the error-region center.

    Adds isotropic Gaussian jitter `sigma = clip(sigma_frac * min(H, W), min_sigma_px, max_sigma_px)`
    (corresponding to ~1.5-2.5 mm typical sonographer caliper localization variability) while
    preserving the clinician's intended correction label (positive=add FN, negative=remove FP).
    """
    pt, lbl = base_next_pt_fn(gt_mask, current_pred)
    h, w = gt_mask.shape
    sigma = float(np.clip(sigma_frac * min(h, w), min_sigma_px, max_sigma_px))
    dx = float(rng.normal(0.0, sigma))
    dy = float(rng.normal(0.0, sigma))
    nx = float(np.clip(float(pt[0]) + dx, 0.0, w - 1.0))
    ny = float(np.clip(float(pt[1]) + dy, 0.0, h - 1.0))
    return np.array([nx, ny], dtype=np.float32), int(lbl)
