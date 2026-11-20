"""Unified cached-encoder inference, uncertainty extraction, biometry, and correction-click runner.

Key architectural optimization:
For each `(model, image)`, the heavy vision encoder `img_predictor.set_image(image)` runs ONCE.
All 4 prompt protocols (`point_center`, `point_uniform`, `box_exact`, `box_jitter10`),
zero-cost single-pass signals, cached-encoder PPU (deterministic structured K=8 grid +
seeded random K=8 jitter; 3 seeds on HC18 & FUGC to audit seed-to-seed variance),
HC18 clinical biometry propagation, and 3-step interactive correction clicks reuse the cached
image embedding (~1.5 ms per decoder call).

Deterministic prompt seeding:
Noisy prompts (`point_uniform`, `box_jitter10`) are seeded from a deterministic hash of
`(dataset, sample_id, obj_id, protocol)` so all 3 models (`sonobase`, `medsam2`, `sam2_no_ft`)
receive IDENTICAL prompts on every mask, enabling exact paired statistical comparisons.
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import gc
import hashlib
import json
import logging
import pathlib
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pycocotools import mask as coco_mask

from tools.model_loader import MODEL_SPECS, autocast_context, ensure_sonobase_path, load_sam2_predictor
from tools.uncertainty_signals import (
    _encode_simpsons_compact,
    compute_camus_biometry_signals,
    compute_dice,
    compute_hc18_biometry_signals,
    compute_iou,
    compute_single_pass_signals,
    generate_random_box_perturbations,
    generate_random_point_perturbations,
    generate_structured_box_grid,
    generate_structured_point_grid,
    hc_to_ga_days,
    head_circumference_mm,
    lv_simpsons_from_mask,
    noisy_human_correction_point,
    point_perturbation_radius,
    summarize_ppu,
)
from tools.validate_saus_dataset import extract_patient_id, read_split_ids

logger = logging.getLogger(__name__)

DEFAULT_PROTOCOLS = ("point_center", "point_uniform", "box_exact", "box_jitter10")


def deterministic_seed(*parts: object) -> int:
    key = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(key).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def load_gt_objects_sa1b(json_path: pathlib.Path) -> List[Dict[str, object]]:
    with json_path.open("r", encoding="utf-8") as f:
        ann = json.load(f)
    objs = []
    for i, a in enumerate(ann.get("annotations", [])):
        seg = a.get("segmentation")
        if seg is None:
            continue
        m = coco_mask.decode(seg).astype(bool)
        if m.ndim == 3:
            m = m[..., 0]
        if int(m.sum()) == 0:
            continue
        objs.append(
            {
                "obj_id": i,
                "mask": m,
                "category_id": a.get("category_id"),
                "category_name": a.get("category_name"),
            }
        )
    return objs


def load_dataset_metadata(dataset: str, meta_dir: pathlib.Path) -> Dict[str, Dict[str, object]]:
    ds = dataset.upper()
    if ds == "HC18":
        p = meta_dir / "hc18_metadata.csv"
        if p.is_file():
            df = pd.read_csv(p)
            return {str(r["sample_id"]): r.to_dict() for _, r in df.iterrows()}
    elif ds == "BUS-BRA":
        p = meta_dir / "busbra_metadata.csv"
        if p.is_file():
            df = pd.read_csv(p)
            return {str(r["sample_id"]): r.to_dict() for _, r in df.iterrows()}
    elif ds == "CAMUS":
        p = meta_dir / "camus_metadata.csv"
        if p.is_file():
            df = pd.read_csv(p)
            return {str(r["sample_id"]): r.to_dict() for _, r in df.iterrows()}
    return {}


def _predict_ppu_fast(
    predictor,
    *,
    point_coords: Optional[np.ndarray] = None,
    point_labels: Optional[np.ndarray] = None,
    box: Optional[np.ndarray] = None,
    n_native_prefix: int = 0,
) -> Tuple[List[np.ndarray], List[float], Optional[List[np.ndarray]]]:
    """Run batched PPU through SAM2 mask decoder without upsampling unused masks.

    Bit-for-bit identical to `SAM2ImagePredictor.predict(..., multimask_output=True)`
    for `low_res_masks` and `iou_predictions`, while skipping 3x full-resolution
    postprocessing and huge GPU->CPU copies on discarded masks.
    """
    mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
        point_coords, point_labels, box, None, True
    )
    concat_points = (unnorm_coords, labels) if unnorm_coords is not None else None
    if unnorm_box is not None:
        box_coords = unnorm_box.reshape(-1, 2, 2)
        box_labels = torch.tensor([[2, 3]], dtype=torch.int, device=unnorm_box.device)
        box_labels = box_labels.repeat(unnorm_box.size(0), 1)
        if concat_points is not None:
            concat_points = (
                torch.cat([box_coords, concat_points[0]], dim=1),
                torch.cat([box_labels, concat_points[1]], dim=1),
            )
        else:
            concat_points = (box_coords, box_labels)

    sparse_emb, dense_emb = predictor.model.sam_prompt_encoder(
        points=concat_points, boxes=None, masks=mask_input
    )
    batched_mode = concat_points is not None and concat_points[0].shape[0] > 1
    high_res_features = [
        feat_level[-1].unsqueeze(0) for feat_level in predictor._features["high_res_feats"]
    ]
    low_res_masks, iou_preds, _, _ = predictor.model.sam_mask_decoder(
        image_embeddings=predictor._features["image_embed"][-1].unsqueeze(0),
        image_pe=predictor.model.sam_prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_emb,
        dense_prompt_embeddings=dense_emb,
        multimask_output=True,
        repeat_image=batched_mode,
        high_res_features=high_res_features,
    )
    # Select argmax mask per perturbation directly on GPU
    best_idx = torch.argmax(iou_preds, dim=1)  # (K,)
    k_range = torch.arange(low_res_masks.shape[0], device=low_res_masks.device)
    sel_lr = low_res_masks[k_range, best_idx]  # (K, 256, 256)
    sel_sc = iou_preds[k_range, best_idx]      # (K,)

    native_masks: Optional[List[np.ndarray]] = None
    if n_native_prefix > 0:
        sub_lr = sel_lr[:n_native_prefix].unsqueeze(1)  # (P, 1, 256, 256)
        up = predictor._transforms.postprocess_masks(sub_lr, predictor._orig_hw[-1])
        up_bool = (up[:, 0] > predictor.mask_threshold).detach().cpu().numpy()
        native_masks = [up_bool[i] for i in range(n_native_prefix)]

    lr_bool = (sel_lr > 0.0).detach().cpu().numpy()
    sc_np = sel_sc.float().detach().cpu().numpy()
    lr_masks = [lr_bool[i] for i in range(lr_bool.shape[0])]
    sc_list = [float(sc_np[i]) for i in range(sc_np.shape[0])]
    return lr_masks, sc_list, native_masks


def _run_ppu_point(
    predictor,
    pts: Sequence[np.ndarray],
    n_native_prefix: int = 0,
) -> Tuple[List[np.ndarray], List[float], Optional[List[np.ndarray]]]:
    """Batched point PPU: runs all K perturbations in a SINGLE mask-decoder call."""
    pts_arr = np.asarray(pts, dtype=np.float32)[:, None, :]  # (K, 1, 2)
    lbls_arr = np.ones((len(pts), 1), dtype=np.int32)         # (K, 1)
    return _predict_ppu_fast(
        predictor, point_coords=pts_arr, point_labels=lbls_arr, n_native_prefix=n_native_prefix
    )


def _run_ppu_box(
    predictor,
    boxes: Sequence[np.ndarray],
    n_native_prefix: int = 0,
) -> Tuple[List[np.ndarray], List[float], Optional[List[np.ndarray]]]:
    """Batched box PPU: runs all K perturbations in a SINGLE mask-decoder call."""
    boxes_arr = np.asarray(boxes, dtype=np.float32)  # (K, 4)
    return _predict_ppu_fast(
        predictor, box=boxes_arr, n_native_prefix=n_native_prefix
    )


def run_single_dataset_split(
    *,
    model_key: str,
    predictor,
    repo_dir: pathlib.Path,
    dataset: str,
    split: str,
    saus_dir: pathlib.Path,
    ann_dir: pathlib.Path,
    meta_dir: pathlib.Path,
    out_csv: pathlib.Path,
    protocols: Sequence[str] = DEFAULT_PROTOCOLS,
    n_corr_clicks: int = 3,
    n_rand_ppu_seeds: int = 1,
    max_samples: Optional[int] = None,
    device: str = "cuda",
    amp_dtype: str = "bfloat16",
    flush_every: int = 25,
) -> pd.DataFrame:
    """Run cached-encoder evaluation for one (model, dataset, split), resuming cleanly if out_csv exists."""
    ensure_sonobase_path(repo_dir)
    from nemo_cv.components.analysis.prompts import (
        initial_box_from_gt,
        initial_point_from_gt,
        jitter_box,
        next_correction_point,
    )

    split_path = ann_dir / dataset / f"{split}_list.txt"
    sample_ids = read_split_ids(split_path)
    if max_samples is not None:
        sample_ids = sample_ids[:max_samples]

    meta_map = load_dataset_metadata(dataset, meta_dir)
    img_dir = saus_dir / dataset / "images"
    gt_dir = saus_dir / dataset / "gt"

    # Resume support: skip (sample_id, obj_id, protocol) already saved
    existing_df = pd.DataFrame()
    done_keys = set()
    if out_csv.is_file() and out_csv.stat().st_size > 10:
        existing_df = pd.read_csv(out_csv)
        for _, r in existing_df.iterrows():
            done_keys.add((str(r["sample_id"]), int(r["obj_id"]), str(r["prompt_protocol"])))
        logger.info(f"[{model_key}|{dataset}|{split}] Resuming: {len(done_keys)} rows already completed.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_rows: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    n_embedded = 0

    for idx, sid in enumerate(sample_ids):
        img_path = img_dir / f"{sid}.jpg"
        gt_path = gt_dir / f"{sid}.json"
        if not img_path.is_file() or not gt_path.is_file():
            logger.warning(f"Missing image or GT for {dataset}/{sid}; skipping.")
            continue

        gt_objs = load_gt_objects_sa1b(gt_path)
        if not gt_objs:
            continue

        # Check whether any (obj, protocol) still needs work before embedding image
        pending_pairs = [
            (obj, proto)
            for obj in gt_objs
            for proto in protocols
            if (sid, int(obj["obj_id"]), proto) not in done_keys
        ]
        if not pending_pairs:
            continue

        image = np.array(Image.open(img_path).convert("RGB"))
        orig_hw = (int(image.shape[0]), int(image.shape[1]))

        # Embed image ONCE per (model, image)
        with torch.inference_mode(), autocast_context(device=device, dtype=amp_dtype):
            predictor.set_image(image)
        n_embedded += 1

        sample_meta = meta_map.get(sid, {})
        patient_id = str(sample_meta.get("patient_id") or extract_patient_id(dataset, sid))
        pixel_spacing_mm = (
            float(sample_meta["pixel_spacing_mm"])
            if "pixel_spacing_mm" in sample_meta and pd.notna(sample_meta["pixel_spacing_mm"])
            else None
        )
        gt_hc_mm = (
            float(sample_meta["gt_hc_mm"])
            if "gt_hc_mm" in sample_meta and pd.notna(sample_meta["gt_hc_mm"])
            else None
        )
        gt_ga_days = hc_to_ga_days(gt_hc_mm) if gt_hc_mm is not None else None

        # Precompute GT biometry once per object for HC18 / CAMUS
        gt_ellipse_cache: Dict[int, Optional[float]] = {}
        gt_camus_simp_cache: Dict[int, Optional[Dict[str, object]]] = {}
        if dataset.upper() == "HC18" and pixel_spacing_mm is not None:
            for obj in gt_objs:
                gt_ellipse_cache[int(obj["obj_id"])] = head_circumference_mm(
                    obj["mask"], pixel_spacing_mm
                )
        elif dataset.upper() == "CAMUS" and pixel_spacing_mm is not None:
            for obj in gt_objs:
                if str(obj.get("category_name", "")).lower() == "endocardium" or int(obj["obj_id"]) == 0:
                    gt_camus_simp_cache[int(obj["obj_id"])] = lv_simpsons_from_mask(
                        obj["mask"], pixel_spacing_mm
                    )

        with torch.inference_mode(), autocast_context(device=device, dtype=amp_dtype):
            for obj, proto in pending_pairs:
                obj_id = int(obj["obj_id"])
                gt_mask: np.ndarray = obj["mask"]
                gt_area = int(gt_mask.sum())

                # Deterministic per-(dataset, sample, obj, protocol) prompt RNG
                p_rng = np.random.default_rng(deterministic_seed(dataset, sid, obj_id, proto))
                box_used: Optional[np.ndarray] = None
                init_points: List[List[float]] = []
                init_labels: List[int] = []

                if proto == "point_center":
                    pt, lbl = initial_point_from_gt(gt_mask, method="center")
                    init_points.append([float(pt[0]), float(pt[1])])
                    init_labels.append(int(lbl))
                    masks, scores, low_res = predictor.predict(
                        point_coords=np.asarray([pt], dtype=np.float32),
                        point_labels=np.asarray([lbl], dtype=np.int32),
                        multimask_output=True,
                    )
                elif proto == "point_uniform":
                    pt, lbl = initial_point_from_gt(gt_mask, method="uniform", rng=p_rng)
                    init_points.append([float(pt[0]), float(pt[1])])
                    init_labels.append(int(lbl))
                    masks, scores, low_res = predictor.predict(
                        point_coords=np.asarray([pt], dtype=np.float32),
                        point_labels=np.asarray([lbl], dtype=np.int32),
                        multimask_output=True,
                    )
                elif proto == "box_exact":
                    box_used = initial_box_from_gt(gt_mask)
                    masks, scores, low_res = predictor.predict(
                        box=box_used,
                        multimask_output=True,
                    )
                elif proto == "box_jitter10":
                    box_exact = initial_box_from_gt(gt_mask)
                    box_used = jitter_box(box_exact, 0.10, orig_hw, p_rng)
                    masks, scores, low_res = predictor.predict(
                        box=box_used,
                        multimask_output=True,
                    )
                else:
                    raise ValueError(f"Unknown protocol: {proto}")

                best = int(np.argmax(scores))
                pred_mask = (masks[best] > 0)
                sel_low_res = low_res[best]
                base_lr_mask = sel_low_res > 0.0

                iou0 = compute_iou(pred_mask, gt_mask)
                dice0 = compute_dice(pred_mask, gt_mask)

                row: Dict[str, object] = {
                    "model": model_key,
                    "dataset": dataset,
                    "split": split,
                    "sample_id": sid,
                    "patient_id": patient_id,
                    "obj_id": obj_id,
                    "category_id": obj["category_id"],
                    "category_name": obj["category_name"],
                    "prompt_protocol": proto,
                    "img_h": orig_hw[0],
                    "img_w": orig_hw[1],
                    "gt_area_px": gt_area,
                    "pred_area_px": int(pred_mask.sum()),
                    "gt_area_frac": float(gt_area / (orig_hw[0] * orig_hw[1])),
                    "iou": iou0,
                    "dice": dice0,
                }
                if "pathology" in sample_meta:
                    row["pathology"] = sample_meta["pathology"]
                if "device" in sample_meta:
                    row["device"] = sample_meta["device"]
                if "birads" in sample_meta:
                    row["birads"] = sample_meta["birads"]
                for cam_col in ("view", "phase", "image_quality", "gt_ef_clinical", "cfg_phase_reliable"):
                    if cam_col in sample_meta:
                        row[cam_col] = sample_meta[cam_col]

                # Pillar 2a: Zero-cost single-pass signals
                row.update(compute_single_pass_signals(masks, scores, low_res))

                # Pillar 2b: Cached-encoder PPU (Deterministic Structured K=8 vs Random K=8, batched in ONE decoder call)
                is_hc18 = dataset.upper() == "HC18" and pixel_spacing_mm is not None
                is_camus_endo = (
                    dataset.upper() == "CAMUS"
                    and pixel_spacing_mm is not None
                    and (str(obj.get("category_name", "")).lower() == "endocardium" or obj_id == 0)
                )
                need_native_ppu = is_hc18 or is_camus_endo
                if proto.startswith("point"):
                    pt0 = np.asarray(init_points[0], dtype=np.float32)
                    rad = point_perturbation_radius(pred_mask, orig_hw)
                    row["ppu_radius_px"] = rad

                    all_pts = list(generate_structured_point_grid(pt0, rad, orig_hw, k=8))
                    for seed_idx in range(n_rand_ppu_seeds):
                        r_rng = np.random.default_rng(
                            deterministic_seed("ppu_rand", dataset, sid, obj_id, proto, seed_idx)
                        )
                        all_pts.extend(generate_random_point_perturbations(pt0, rad, orig_hw, r_rng, k=8))

                    all_lr, all_sc, s_nat = _run_ppu_point(predictor, all_pts, n_native_prefix=(8 if need_native_ppu else 0))
                    row.update(summarize_ppu(base_lr_mask, all_lr[:8], all_sc[:8], prefix="ppu_struct"))
                    for seed_idx in range(n_rand_ppu_seeds):
                        off = 8 + seed_idx * 8
                        row.update(summarize_ppu(base_lr_mask, all_lr[off:off + 8], all_sc[off:off + 8], prefix=f"ppu_rand_s{seed_idx}"))
                else:
                    assert box_used is not None
                    row["ppu_radius_px"] = float("nan")
                    all_boxes = list(generate_structured_box_grid(box_used, orig_hw))
                    for seed_idx in range(n_rand_ppu_seeds):
                        r_rng = np.random.default_rng(
                            deterministic_seed("ppu_rand", dataset, sid, obj_id, proto, seed_idx)
                        )
                        all_boxes.extend(generate_random_box_perturbations(box_used, orig_hw, r_rng, k=8))

                    all_lr, all_sc, s_nat = _run_ppu_box(predictor, all_boxes, n_native_prefix=(8 if need_native_ppu else 0))
                    row.update(summarize_ppu(base_lr_mask, all_lr[:8], all_sc[:8], prefix="ppu_struct"))
                    for seed_idx in range(n_rand_ppu_seeds):
                        off = 8 + seed_idx * 8
                        row.update(summarize_ppu(base_lr_mask, all_lr[off:off + 8], all_sc[off:off + 8], prefix=f"ppu_rand_s{seed_idx}"))

                # Pillar 3: Clinical biometry propagation on HC18 & CAMUS (LV endocardium)
                gt_lv_vol_ml: Optional[float] = None
                if is_hc18 and pixel_spacing_mm is not None:
                    row["pixel_spacing_mm"] = pixel_spacing_mm
                    row["gt_hc_mm"] = gt_hc_mm
                    row["gt_ga_days"] = gt_ga_days
                    row["gt_ellipse_hc_mm"] = gt_ellipse_cache.get(obj_id)
                    bio = compute_hc18_biometry_signals(
                        orig_hw=orig_hw,
                        pixel_spacing_mm=pixel_spacing_mm,
                        multimask_native=masks,
                        multimask_scores=scores,
                        sel_low_res_logits=sel_low_res,
                        ppu_struct_native_masks=s_nat,
                    )
                    row.update(bio)
                    pred_hc = bio["pred_hc_mm"]
                    pred_ga = bio["pred_ga_days"]
                    if gt_hc_mm is not None and np.isfinite(pred_hc):
                        row["hc_err_mm"] = float(pred_hc - gt_hc_mm)
                        row["hc_abs_err_mm"] = float(abs(pred_hc - gt_hc_mm))
                        row["ga_err_days"] = float(pred_ga - gt_ga_days)
                        row["ga_abs_err_days"] = float(abs(pred_ga - gt_ga_days))
                    else:
                        row["hc_err_mm"] = float("nan")
                        row["hc_abs_err_mm"] = float("nan")
                        row["ga_err_days"] = float("nan")
                        row["ga_abs_err_days"] = float("nan")
                elif is_camus_endo and pixel_spacing_mm is not None:
                    row["pixel_spacing_mm"] = pixel_spacing_mm
                    gt_simp = gt_camus_simp_cache.get(obj_id)
                    gt_lv_vol_ml = float(gt_simp["volume_ml"]) if gt_simp is not None else None
                    row["gt_lv_vol_ml"] = gt_lv_vol_ml if gt_lv_vol_ml is not None else float("nan")
                    row["gt_simpsons_discs_json"] = _encode_simpsons_compact(gt_simp)
                    bio_c = compute_camus_biometry_signals(
                        orig_hw=orig_hw,
                        pixel_spacing_mm=pixel_spacing_mm,
                        multimask_native=masks,
                        multimask_scores=scores,
                        sel_low_res_logits=sel_low_res,
                        ppu_struct_native_masks=s_nat,
                    )
                    row.update(bio_c)
                    pred_vol = float(bio_c["pred_lv_vol_ml"])
                    if gt_lv_vol_ml is not None and np.isfinite(pred_vol):
                        row["lv_vol_err_ml"] = float(pred_vol - gt_lv_vol_ml)
                        row["lv_vol_abs_err_ml"] = float(abs(pred_vol - gt_lv_vol_ml))
                    else:
                        row["lv_vol_err_ml"] = float("nan")
                        row["lv_vol_abs_err_ml"] = float("nan")

                # Pillar 4: Interactive correction click simulation (1..n_corr_clicks)
                curr_mask = pred_mask.copy()
                pts_acc = list(init_points)
                lbls_acc = list(init_labels)
                for c_step in range(1, n_corr_clicks + 1):
                    c_pt, c_lbl = next_correction_point(gt_mask, curr_mask)
                    pts_acc.append([float(c_pt[0]), float(c_pt[1])])
                    lbls_acc.append(int(c_lbl))
                    c_masks, c_scores, _ = predictor.predict(
                        point_coords=np.asarray(pts_acc, dtype=np.float32),
                        point_labels=np.asarray(lbls_acc, dtype=np.int32),
                        box=box_used,
                        multimask_output=False,
                    )
                    curr_mask = (c_masks[0] > 0)
                    row[f"iou_c{c_step}"] = compute_iou(curr_mask, gt_mask)
                    row[f"dice_c{c_step}"] = compute_dice(curr_mask, gt_mask)
                    row[f"pred_iou_c{c_step}"] = float(c_scores[0])
                    if is_hc18 and pixel_spacing_mm is not None:
                        c_hc = head_circumference_mm(curr_mask, pixel_spacing_mm)
                        if c_hc is not None and gt_hc_mm is not None:
                            row[f"hc_mm_c{c_step}"] = float(c_hc)
                            row[f"hc_abs_err_c{c_step}"] = float(abs(c_hc - gt_hc_mm))
                            row[f"ga_abs_err_c{c_step}"] = float(abs(hc_to_ga_days(c_hc) - gt_ga_days))
                        else:
                            row[f"hc_mm_c{c_step}"] = float("nan")
                            row[f"hc_abs_err_c{c_step}"] = float("nan")
                            row[f"ga_abs_err_c{c_step}"] = float("nan")
                    elif is_camus_endo and pixel_spacing_mm is not None:
                        c_simp = lv_simpsons_from_mask(curr_mask, pixel_spacing_mm)
                        if c_simp is not None and gt_lv_vol_ml is not None:
                            c_vol = float(c_simp["volume_ml"])
                            row[f"lv_vol_ml_c{c_step}"] = c_vol
                            row[f"lv_vol_abs_err_c{c_step}"] = float(abs(c_vol - gt_lv_vol_ml))
                        else:
                            row[f"lv_vol_ml_c{c_step}"] = float("nan")
                            row[f"lv_vol_abs_err_c{c_step}"] = float("nan")
                        if c_step in (1, 3):
                            row[f"simpsons_discs_c{c_step}_json"] = _encode_simpsons_compact(c_simp)

                new_rows.append(row)
                done_keys.add((sid, obj_id, proto))

        if n_embedded % flush_every == 0:
            _flush_csv(existing_df, new_rows, out_csv)
            elapsed = time.perf_counter() - t0
            rate = n_embedded / max(elapsed, 1e-6)
            vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
            logger.info(
                f"[{model_key}|{dataset}|{split}] img {idx + 1}/{len(sample_ids)} "
                f"(embedded={n_embedded}, {rate:.2f} img/s, VRAM={vram_mb:.0f} MB)"
            )

    full_df = _flush_csv(existing_df, new_rows, out_csv)
    elapsed = time.perf_counter() - t0
    logger.info(
        f"DONE [{model_key}|{dataset}|{split}]: total_rows={len(full_df)} "
        f"(new={len(new_rows)}, embedded={n_embedded}) in {elapsed:.1f}s -> {out_csv}"
    )
    return full_df


def run_correction_ablation_split(
    *,
    model_key: str,
    predictor,
    repo_dir: pathlib.Path,
    dataset: str,
    split: str,
    saus_dir: pathlib.Path,
    ann_dir: pathlib.Path,
    meta_dir: pathlib.Path,
    out_csv: pathlib.Path,
    protocols: Sequence[str] = ("point_uniform", "box_jitter10"),
    n_corr_clicks: int = 3,
    device: str = "cuda",
    amp_dtype: str = "bfloat16",
    flush_every: int = 50,
) -> pd.DataFrame:
    """Run 2x2 Pillar 4 interactive correction ablation: {ideal, noisy_human} x {upstream_no_mask, mask_input}.

    Evaluates biometric structures (`HC18` fetal head; `CAMUS` LV endocardium) with identical
    initial prompts to `run_single_dataset_split`, isolating both `mask_input` refinement and
    realistic clinician localization jitter (~1.5-2.5 mm Gaussian click noise).
    """
    ensure_sonobase_path(repo_dir)
    from nemo_cv.components.analysis.prompts import (
        initial_box_from_gt,
        initial_point_from_gt,
        jitter_box,
        next_correction_point,
    )

    split_path = ann_dir / dataset / f"{split}_list.txt"
    sample_ids = read_split_ids(split_path)
    meta_map = load_dataset_metadata(dataset, meta_dir)
    img_dir = saus_dir / dataset / "images"
    gt_dir = saus_dir / dataset / "gt"

    regimes = (
        ("ideal_upstream", False, False),
        ("ideal_mask_input", False, True),
        ("noisy_human_upstream", True, False),
        ("noisy_human_mask_input", True, True),
    )

    existing_df = pd.DataFrame()
    done_keys = set()
    if out_csv.is_file() and out_csv.stat().st_size > 10:
        existing_df = pd.read_csv(out_csv)
        for _, r in existing_df.iterrows():
            done_keys.add((str(r["sample_id"]), int(r["obj_id"]), str(r["prompt_protocol"]), str(r["corr_regime"])))
        logger.info(f"[ABLATION|{model_key}|{dataset}|{split}] Resuming: {len(done_keys)} rows done.")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    new_rows: List[Dict[str, object]] = []
    t0 = time.perf_counter()
    n_embedded = 0

    for idx, sid in enumerate(sample_ids):
        img_path = img_dir / f"{sid}.jpg"
        gt_path = gt_dir / f"{sid}.json"
        if not img_path.is_file() or not gt_path.is_file():
            continue
        gt_objs = load_gt_objects_sa1b(gt_path)
        if dataset.upper() == "CAMUS":
            gt_objs = [o for o in gt_objs if str(o.get("category_name", "")).lower() == "endocardium" or int(o["obj_id"]) == 0]
        if not gt_objs:
            continue

        pending = [
            (obj, proto)
            for obj in gt_objs
            for proto in protocols
            if any((sid, int(obj["obj_id"]), proto, reg[0]) not in done_keys for reg in regimes)
        ]
        if not pending:
            continue

        image = np.array(Image.open(img_path).convert("RGB"))
        orig_hw = (int(image.shape[0]), int(image.shape[1]))
        with torch.inference_mode(), autocast_context(device=device, dtype=amp_dtype):
            predictor.set_image(image)
        n_embedded += 1

        sample_meta = meta_map.get(sid, {})
        patient_id = str(sample_meta.get("patient_id") or extract_patient_id(dataset, sid))
        pixel_spacing_mm = (
            float(sample_meta["pixel_spacing_mm"])
            if "pixel_spacing_mm" in sample_meta and pd.notna(sample_meta["pixel_spacing_mm"])
            else None
        )
        gt_hc_mm = (
            float(sample_meta["gt_hc_mm"])
            if "gt_hc_mm" in sample_meta and pd.notna(sample_meta["gt_hc_mm"])
            else None
        )
        gt_ga_days = hc_to_ga_days(gt_hc_mm) if gt_hc_mm is not None else None
        is_hc18 = dataset.upper() == "HC18" and pixel_spacing_mm is not None
        is_camus = dataset.upper() == "CAMUS" and pixel_spacing_mm is not None

        with torch.inference_mode(), autocast_context(device=device, dtype=amp_dtype):
            for obj, proto in pending:
                obj_id = int(obj["obj_id"])
                gt_mask: np.ndarray = obj["mask"]
                gt_simp = lv_simpsons_from_mask(gt_mask, pixel_spacing_mm) if is_camus and pixel_spacing_mm else None
                gt_lv_vol_ml = float(gt_simp["volume_ml"]) if gt_simp is not None else None

                # Exact same initial prompt seed as main runner
                p_rng = np.random.default_rng(deterministic_seed(dataset, sid, obj_id, proto))
                box_used: Optional[np.ndarray] = None
                init_points: List[List[float]] = []
                init_labels: List[int] = []
                if proto == "point_center":
                    pt, lbl = initial_point_from_gt(gt_mask, method="center")
                    init_points.append([float(pt[0]), float(pt[1])])
                    init_labels.append(int(lbl))
                    masks, scores, low_res = predictor.predict(
                        point_coords=np.asarray([pt], dtype=np.float32),
                        point_labels=np.asarray([lbl], dtype=np.int32),
                        multimask_output=True,
                    )
                elif proto == "point_uniform":
                    pt, lbl = initial_point_from_gt(gt_mask, method="uniform", rng=p_rng)
                    init_points.append([float(pt[0]), float(pt[1])])
                    init_labels.append(int(lbl))
                    masks, scores, low_res = predictor.predict(
                        point_coords=np.asarray([pt], dtype=np.float32),
                        point_labels=np.asarray([lbl], dtype=np.int32),
                        multimask_output=True,
                    )
                elif proto == "box_exact":
                    box_used = initial_box_from_gt(gt_mask)
                    masks, scores, low_res = predictor.predict(box=box_used, multimask_output=True)
                elif proto == "box_jitter10":
                    box_used = jitter_box(initial_box_from_gt(gt_mask), 0.10, orig_hw, p_rng)
                    masks, scores, low_res = predictor.predict(box=box_used, multimask_output=True)
                else:
                    raise ValueError(f"Unknown protocol: {proto}")

                best = int(np.argmax(scores))
                pred_mask0 = (masks[best] > 0)
                low_res0 = low_res[best]
                iou0 = compute_iou(pred_mask0, gt_mask)
                pred_iou0 = float(scores[best])

                # Compute zero-cost signals for routing
                sp_sig = compute_single_pass_signals(masks, scores, low_res)
                base_bio: Dict[str, object] = {}
                if is_hc18 and pixel_spacing_mm is not None:
                    b0 = compute_hc18_biometry_signals(
                        orig_hw=orig_hw,
                        pixel_spacing_mm=pixel_spacing_mm,
                        multimask_native=masks,
                        multimask_scores=scores,
                        sel_low_res_logits=low_res0,
                    )
                    base_bio["pred_hc_mm"] = b0["pred_hc_mm"]
                    base_bio["logit_hc_span"] = b0["logit_hc_span"]
                    base_bio["hc_abs_err_mm"] = (
                        float(abs(b0["pred_hc_mm"] - gt_hc_mm))
                        if gt_hc_mm is not None and np.isfinite(b0["pred_hc_mm"])
                        else float("nan")
                    )
                    base_bio["ga_abs_err_days"] = (
                        float(abs(b0["pred_ga_days"] - gt_ga_days))
                        if gt_ga_days is not None and np.isfinite(b0["pred_ga_days"])
                        else float("nan")
                    )
                elif is_camus and pixel_spacing_mm is not None:
                    b0 = compute_camus_biometry_signals(
                        orig_hw=orig_hw,
                        pixel_spacing_mm=pixel_spacing_mm,
                        multimask_native=masks,
                        multimask_scores=scores,
                        sel_low_res_logits=low_res0,
                    )
                    base_bio["gt_lv_vol_ml"] = gt_lv_vol_ml if gt_lv_vol_ml is not None else float("nan")
                    base_bio["pred_lv_vol_ml"] = b0["pred_lv_vol_ml"]
                    base_bio["logit_vol_span"] = b0["logit_vol_span"]
                    base_bio["lv_vol_abs_err_ml"] = (
                        float(abs(float(b0["pred_lv_vol_ml"]) - gt_lv_vol_ml))
                        if gt_lv_vol_ml is not None and np.isfinite(float(b0["pred_lv_vol_ml"]))
                        else float("nan")
                    )

                for reg_name, is_noisy, use_mask_input in regimes:
                    if (sid, obj_id, proto, reg_name) in done_keys:
                        continue
                    curr_mask = pred_mask0.copy()
                    curr_lr = low_res0.copy()
                    pts_acc = list(init_points)
                    lbls_acc = list(init_labels)
                    n_rng = np.random.default_rng(
                        deterministic_seed("human_click_noise", dataset, sid, obj_id, proto, reg_name)
                    )
                    row: Dict[str, object] = {
                        "model": model_key,
                        "dataset": dataset,
                        "split": split,
                        "sample_id": sid,
                        "patient_id": patient_id,
                        "obj_id": obj_id,
                        "prompt_protocol": proto,
                        "corr_regime": reg_name,
                        "is_noisy_click": is_noisy,
                        "use_mask_input": use_mask_input,
                        "iou": iou0,
                        "model_predicted_iou": pred_iou0,
                        "logit_stability_d1": sp_sig["logit_stability_d1"],
                        "multimask_consensus_iou": sp_sig["multimask_consensus_iou"],
                        "pred_entropy_fg_band": sp_sig["pred_entropy_fg_band"],
                    }
                    row.update(base_bio)

                    for c_step in range(1, n_corr_clicks + 1):
                        if is_noisy:
                            c_pt, c_lbl = noisy_human_correction_point(
                                gt_mask, curr_mask, n_rng, next_correction_point
                            )
                        else:
                            c_pt, c_lbl = next_correction_point(gt_mask, curr_mask)
                        pts_acc.append([float(c_pt[0]), float(c_pt[1])])
                        lbls_acc.append(int(c_lbl))
                        mi = curr_lr[None, :, :] if use_mask_input else None
                        c_masks, c_scores, c_lr = predictor.predict(
                            point_coords=np.asarray(pts_acc, dtype=np.float32),
                            point_labels=np.asarray(lbls_acc, dtype=np.int32),
                            box=box_used,
                            mask_input=mi,
                            multimask_output=False,
                        )
                        curr_mask = (c_masks[0] > 0)
                        curr_lr = c_lr[0]
                        row[f"iou_c{c_step}"] = compute_iou(curr_mask, gt_mask)
                        row[f"pred_iou_c{c_step}"] = float(c_scores[0])
                        if is_hc18 and pixel_spacing_mm is not None:
                            c_hc = head_circumference_mm(curr_mask, pixel_spacing_mm)
                            if c_hc is not None and gt_hc_mm is not None:
                                row[f"hc_abs_err_c{c_step}"] = float(abs(c_hc - gt_hc_mm))
                                row[f"ga_abs_err_c{c_step}"] = float(abs(hc_to_ga_days(c_hc) - gt_ga_days))
                            else:
                                row[f"hc_abs_err_c{c_step}"] = float("nan")
                                row[f"ga_abs_err_c{c_step}"] = float("nan")
                        elif is_camus and pixel_spacing_mm is not None:
                            c_simp = lv_simpsons_from_mask(curr_mask, pixel_spacing_mm)
                            if c_simp is not None and gt_lv_vol_ml is not None:
                                row[f"lv_vol_abs_err_c{c_step}"] = float(abs(float(c_simp["volume_ml"]) - gt_lv_vol_ml))
                            else:
                                row[f"lv_vol_abs_err_c{c_step}"] = float("nan")
                    new_rows.append(row)
                    done_keys.add((sid, obj_id, proto, reg_name))

        if n_embedded % flush_every == 0:
            _flush_csv(existing_df, new_rows, out_csv)
            elapsed = time.perf_counter() - t0
            logger.info(f"[ABLATION|{model_key}|{dataset}|{split}] img {idx + 1}/{len(sample_ids)} ({n_embedded / max(elapsed, 1e-6):.2f} img/s)")

    full_df = _flush_csv(existing_df, new_rows, out_csv)
    logger.info(f"DONE ABLATION [{model_key}|{dataset}|{split}]: {len(full_df)} rows in {time.perf_counter()-t0:.1f}s -> {out_csv}")
    return full_df


def _flush_csv(existing_df: pd.DataFrame, new_rows: List[Dict[str, object]], out_csv: pathlib.Path) -> pd.DataFrame:
    if not new_rows:
        return existing_df
    new_df = pd.DataFrame(new_rows)
    if len(existing_df) > 0:
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df
    tmp = out_csv.with_suffix(".csv.tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(out_csv)
    return combined


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s - %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)
    logging.getLogger("tools.model_loader").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description="Run cached-encoder uncertainty & correction experiments.")
    parser.add_argument(
        "--base-dir",
        type=pathlib.Path,
        default=paths.BASE,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["sonobase", "medsam2", "sam2_no_ft"],
        choices=list(MODEL_SPECS.keys()),
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["HC18", "BUS-BRA", "FUGC"],
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["val_or_train", "test"],
        help="Use 'val_or_train' to auto-select val for HC18 and train (10% cal pool) for BUS-BRA/FUGC.",
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=list(DEFAULT_PROTOCOLS),
    )
    parser.add_argument("--n-corr-clicks", type=int, default=3)
    parser.add_argument("--n-rand-ppu-seeds", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-subdir", type=str, default="runs")
    parser.add_argument(
        "--mode",
        type=str,
        default="main",
        choices=["main", "corr_ablation"],
        help="'main' runs Pillars 1-4; 'corr_ablation' runs 2x2 noisy-click x mask_input ablation.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    base = args.base_dir
    repo_dir = base / "sonobase"
    ckpt_dir = base / "checkpoints"
    saus_dir = base / "work" / "SaUS"
    ann_dir = base / "work" / "SaUS_Annotation" / "38_pt_8_bm_7_ext_v2"
    meta_dir = base / "work" / "metadata"
    runs_dir = base / "work" / ("corr_ablation" if args.mode == "corr_ablation" and args.out_subdir == "runs" else args.out_subdir)

    for model_key in args.models:
        ckpt_path = ckpt_dir / MODEL_SPECS[model_key]["ckpt_filename"]
        predictor, load_stats = load_sam2_predictor(
            model_key=model_key,
            repo_dir=repo_dir,
            ckpt_path=ckpt_path,
            device=args.device,
        )
        logger.info(f"Model {model_key} ready: {load_stats}")

        for dataset in args.datasets:
            for sp in args.splits:
                if sp == "val_or_train":
                    actual_split = "val" if dataset.upper() in ("HC18", "CAMUS") else "train"
                else:
                    actual_split = sp
                split_file = ann_dir / dataset / f"{actual_split}_list.txt"
                if not split_file.is_file():
                    logger.warning(f"Split file missing: {split_file}; skipping.")
                    continue
                if args.mode == "corr_ablation":
                    out_csv = runs_dir / f"{model_key}_{dataset}_{actual_split}_corr_ablation.csv"
                    run_correction_ablation_split(
                        model_key=model_key,
                        predictor=predictor,
                        repo_dir=repo_dir,
                        dataset=dataset,
                        split=actual_split,
                        saus_dir=saus_dir,
                        ann_dir=ann_dir,
                        meta_dir=meta_dir,
                        out_csv=out_csv,
                        protocols=args.protocols,
                        n_corr_clicks=args.n_corr_clicks,
                        device=args.device,
                        amp_dtype=args.amp_dtype,
                    )
                else:
                    # Use 3 random PPU seeds on HC18, FUGC, CAMUS (to quantify seed variance) and 1 on large BUS-BRA
                    n_seeds = args.n_rand_ppu_seeds if dataset.upper() in ("HC18", "FUGC", "CAMUS") else min(args.n_rand_ppu_seeds, 1)
                    out_csv = runs_dir / f"{model_key}_{dataset}_{actual_split}.csv"
                    run_single_dataset_split(
                        model_key=model_key,
                        predictor=predictor,
                        repo_dir=repo_dir,
                        dataset=dataset,
                        split=actual_split,
                        saus_dir=saus_dir,
                        ann_dir=ann_dir,
                        meta_dir=meta_dir,
                        out_csv=out_csv,
                        protocols=args.protocols,
                        n_corr_clicks=args.n_corr_clicks,
                        n_rand_ppu_seeds=n_seeds,
                        max_samples=args.max_samples,
                        device=args.device,
                        amp_dtype=args.amp_dtype,
                    )

        # Release VRAM cleanly before loading next model
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("ALL REQUESTED EXPERIMENT RUNS COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
