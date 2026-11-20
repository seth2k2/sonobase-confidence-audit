"""Run SonoBase on EchoNet-Dynamic videos that are absent from SonoCorpus (never seen in pretraining).

Level 1: expert LV outline (polygon built from VolumeTracings chords, as in the EchoNet code).
Level 2: LV volume by the monoplane method of discs, in pixel units (EchoNet gives no pixel size).
Level 3: EF = (EDV - ESV) / EDV, which is scale-free and is compared with the official FileList EF.

Every traced frame (ED and ES) is run with the same prompts, signals, and correction regimes as the
HC18/CAMUS correction ablation. Click noise uses the same sigma rule (1.5% of the shorter image side)
without the 4-pixel floor, because EchoNet frames are only 112 pixels wide (4 px would be about 6 mm).
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import logging
import pathlib
import re
import time
import zipfile
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import skimage.draw
import torch
from scipy import ndimage

from tools.model_loader import MODEL_SPECS, autocast_context, ensure_sonobase_path, load_sam2_predictor
from tools.run_experiments import DEFAULT_PROTOCOLS, deterministic_seed
from tools.uncertainty_signals import (
    compute_camus_biometry_signals,
    compute_iou,
    compute_single_pass_signals,
    lv_simpsons_from_mask,
    noisy_human_correction_point,
)

logger = logging.getLogger(__name__)
REGIMES = (
    ("ideal_upstream", False, False),
    ("ideal_mask_input", False, True),
    ("noisy_human_upstream", True, False),
    ("noisy_human_mask_input", True, True),
)
MIN_SIGMA_PX = 1.0
FILL_RATIO_MIN = 0.8


def seen_videos(manifest_zip: pathlib.Path) -> set:
    """Video IDs of EchoNet-Dynamic that appear anywhere in the SonoCorpus manifest."""
    ids = set()
    with zipfile.ZipFile(manifest_zip) as archive:
        with archive.open("sonocorpus-manifest-v1.0/sonocorpus_manifest.csv") as handle:
            for raw in handle:
                line = raw.decode("utf-8", "replace")
                if line.startswith("EchoNet-Dynamic,"):
                    match = re.search(r"0X[0-9A-F]{16}", line)
                    if match:
                        ids.add(match.group(0))
    return ids


def first_tracing(lines: np.ndarray) -> np.ndarray:
    """A few frames were traced twice; the first complete tracing (21 lines) is used."""
    return lines[:21]


def trace_volume(lines: np.ndarray) -> float:
    t = first_tracing(lines)
    length = np.hypot(t[0, 2] - t[0, 0], t[0, 3] - t[0, 1])
    chords = np.hypot(t[1:, 2] - t[1:, 0], t[1:, 3] - t[1:, 1])
    return float(np.sum(np.pi / 4.0 * chords ** 2) * length / 20.0)


def trace_mask(lines: np.ndarray, shape) -> np.ndarray:
    """Same polygon construction as echonet/dynamic (echonet/datasets/echo.py)."""
    t = first_tracing(lines)
    x = np.concatenate((t[1:, 0], np.flip(t[1:, 2])))
    y = np.concatenate((t[1:, 1], np.flip(t[1:, 3])))
    rr, cc = skimage.draw.polygon(np.rint(y).astype(int), np.rint(x).astype(int), shape)
    mask = np.zeros(shape, bool)
    mask[rr, cc] = True
    return mask


def mask_qc(lines: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Objective check that the polygon fills into one solid region (does not use the official EF)."""
    t = first_tracing(lines)
    x = np.concatenate((t[1:, 0], np.flip(t[1:, 2])))
    y = np.concatenate((t[1:, 1], np.flip(t[1:, 3])))
    area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return {
        "components": int(ndimage.label(mask)[1]),
        "holes": int(ndimage.binary_fill_holes(mask).sum() - mask.sum()),
        "fill_ratio": float(mask.sum() / max(area, 1e-6)),
    }


def mask_volume(mask: np.ndarray) -> float:
    result = lv_simpsons_from_mask(mask, 1.0)
    return float(result["volume_ml"]) * 1000.0 if result is not None else float("nan")


def read_frames(path: pathlib.Path, wanted: List[int]) -> Dict[int, np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames, index, last = {}, 0, max(wanted)
    while index <= last:
        ok, frame = capture.read()
        if not ok:
            break
        if index in wanted:
            frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        index += 1
    capture.release()
    return frames


def build_manifest(data_dir: pathlib.Path, manifest_zip: pathlib.Path) -> pd.DataFrame:
    files = pd.read_csv(data_dir / "FileList.csv")
    tracings = pd.read_csv(data_dir / "VolumeTracings.csv")
    tracings["FileName"] = tracings.FileName.str.replace(".avi", "", regex=False)
    seen = seen_videos(manifest_zip)
    rows = []
    groups = {name: g for name, g in tracings.groupby("FileName")}
    for meta in files.itertuples(index=False):
        row = {"video": meta.FileName, "official_split": meta.Split, "ef_official": meta.EF, "edv_official": meta.EDV, "esv_official": meta.ESV,
               "height": meta.FrameHeight, "width": meta.FrameWidth, "in_sonocorpus": meta.FileName in seen}
        g = groups.get(meta.FileName)
        frames = sorted(g.Frame.unique()) if g is not None else []
        if len(frames) != 2:
            row.update(eligible=False, exclusion="not exactly two traced frames")
            rows.append(row)
            continue
        lines = {k: g[g.Frame == k][["X1", "Y1", "X2", "Y2"]].to_numpy(float) for k in frames}
        volumes = {k: trace_volume(lines[k]) for k in frames}
        ed, es = max(frames, key=volumes.get), min(frames, key=volumes.get)
        shape = (int(meta.FrameHeight), int(meta.FrameWidth))
        masks = {k: trace_mask(lines[k], shape) for k in frames}
        qc = {k: mask_qc(lines[k], masks[k]) for k in frames}
        broken = any(q["components"] > 1 or q["holes"] > 0 or q["fill_ratio"] < FILL_RATIO_MIN for q in qc.values())
        mv = {k: mask_volume(masks[k]) for k in frames}
        row.update(
            ed_frame=int(ed), es_frame=int(es),
            ef_trace=100.0 * (volumes[ed] - volumes[es]) / volumes[ed],
            ef_reference_mask=100.0 * (mv[ed] - mv[es]) / mv[ed] if np.isfinite(mv[ed]) and mv[ed] > 0 else float("nan"),
            reference_broken=broken,
        )
        if row["in_sonocorpus"]:
            row.update(eligible=False, exclusion="in SonoCorpus (seen by SonoBase)")
        elif broken:
            row.update(eligible=False, exclusion="reference outline does not fill into one solid region")
        else:
            row.update(eligible=True, exclusion="")
        rows.append(row)
    return pd.DataFrame(rows)


def run(args: argparse.Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "echonet_manifest.csv"
    if manifest_path.is_file():
        manifest = pd.read_csv(manifest_path)
    else:
        manifest = build_manifest(args.data_dir, args.manifest_zip)
        manifest.to_csv(manifest_path, index=False)
    eligible = manifest[manifest.eligible.astype(bool)]
    if args.max_videos is not None:
        eligible = eligible.head(args.max_videos)
    logger.info("Eligible unseen videos: %d", len(eligible))

    tracings = pd.read_csv(args.data_dir / "VolumeTracings.csv")
    tracings["FileName"] = tracings.FileName.str.replace(".avi", "", regex=False)
    tracings = tracings[tracings.FileName.isin(set(eligible.video))]
    groups = {name: g for name, g in tracings.groupby("FileName")}

    ensure_sonobase_path(args.repo_dir)
    from nemo_cv.components.analysis.prompts import initial_box_from_gt, initial_point_from_gt, jitter_box, next_correction_point

    output = args.out_dir / f"{args.model}_ECHONET_external_corr_ablation.csv"
    existing = pd.read_csv(output) if output.is_file() and output.stat().st_size > 10 else pd.DataFrame()
    done = set(zip(existing.get("sample_id", []), existing.get("prompt_protocol", []), existing.get("corr_regime", [])))
    predictor, _ = load_sam2_predictor(args.model, args.repo_dir, args.ckpt_dir / MODEL_SPECS[args.model]["ckpt_filename"], device=args.device)
    rows: List[Dict[str, object]] = []
    started, embedded = time.perf_counter(), 0
    for meta in eligible.itertuples(index=False):
        g = groups[meta.video]
        phases = {int(meta.ed_frame): "ED", int(meta.es_frame): "ES"}
        frames = read_frames(args.data_dir / "Videos" / f"{meta.video}.avi", sorted(phases))
        for frame_index, phase in phases.items():
            sample_id = f"{meta.video}_{frame_index:04d}"
            pending = [(p, r) for p in DEFAULT_PROTOCOLS for r in REGIMES if (sample_id, p, r[0]) not in done]
            if not pending or frame_index not in frames:
                continue
            image = frames[frame_index]
            shape = image.shape[:2]
            lines = g[g.Frame == frame_index][["X1", "Y1", "X2", "Y2"]].to_numpy(float)
            reference = trace_mask(lines, shape)
            ref_volume = mask_volume(reference)
            with torch.inference_mode(), autocast_context(device=args.device, dtype="bfloat16"):
                predictor.set_image(image)
                for protocol in DEFAULT_PROTOCOLS:
                    protocol_regimes = [r for p, r in pending if p == protocol]
                    if not protocol_regimes:
                        continue
                    prompt_rng = np.random.default_rng(deterministic_seed("ECHONET", sample_id, 0, protocol))
                    points: List[List[float]] = []
                    labels: List[int] = []
                    box = None
                    if protocol.startswith("point"):
                        method = "center" if protocol == "point_center" else "uniform"
                        point, label = initial_point_from_gt(reference, method=method, rng=None if method == "center" else prompt_rng)
                        points, labels = [[float(point[0]), float(point[1])]], [int(label)]
                        masks, scores, low_res = predictor.predict(point_coords=np.asarray(points, np.float32), point_labels=np.asarray(labels, np.int32), multimask_output=True)
                    else:
                        box = initial_box_from_gt(reference)
                        if protocol == "box_jitter10":
                            box = jitter_box(box, 0.10, shape, prompt_rng)
                        masks, scores, low_res = predictor.predict(box=box, multimask_output=True)
                    best = int(np.argmax(scores))
                    initial = masks[best] > 0
                    signals = compute_single_pass_signals(masks, scores, low_res)
                    vols = compute_camus_biometry_signals(orig_hw=shape, pixel_spacing_mm=1.0, multimask_native=masks, multimask_scores=scores, sel_low_res_logits=low_res[best])
                    base = {
                        "model": args.model, "dataset": "ECHONET", "split": "external_unseen", "sample_id": sample_id, "patient_id": meta.video,
                        "video": meta.video, "phase": phase, "frame": frame_index, "official_split": meta.official_split, "obj_id": 0, "prompt_protocol": protocol,
                        "iou": compute_iou(initial, reference), "model_predicted_iou": signals["model_predicted_iou"], "logit_stability_d1": signals["logit_stability_d1"],
                        "multimask_consensus_iou": signals["multimask_consensus_iou"], "pred_entropy_fg_band": signals["pred_entropy_fg_band"],
                        "ref_vol_px": ref_volume, "pred_vol_px": float(vols["pred_lv_vol_ml"]) * 1000.0,
                        "logit_vol_neg_px": float(vols["logit_vol_neg_ml"]) * 1000.0, "logit_vol_pos_px": float(vols["logit_vol_pos_ml"]) * 1000.0,
                        "mm_vol_range_px": float(vols["mm_vol_range"]) * 1000.0,
                        "ef_official": meta.ef_official,
                    }
                    for regime, noisy, use_mask in protocol_regimes:
                        row = dict(base, corr_regime=regime, is_noisy_click=noisy, use_mask_input=use_mask)
                        current_mask, current_logits = initial.copy(), low_res[best].copy()
                        click_points, click_labels = list(points), list(labels)
                        noise_rng = np.random.default_rng(deterministic_seed("human_click_noise", "ECHONET", sample_id, 0, protocol, regime))
                        for step in range(1, 4):
                            if noisy:
                                point, label = noisy_human_correction_point(reference, current_mask, noise_rng, next_correction_point, min_sigma_px=MIN_SIGMA_PX)
                            else:
                                point, label = next_correction_point(reference, current_mask)
                            click_points.append([float(point[0]), float(point[1])])
                            click_labels.append(int(label))
                            corrected, corrected_scores, corrected_logits = predictor.predict(
                                point_coords=np.asarray(click_points, np.float32), point_labels=np.asarray(click_labels, np.int32), box=box,
                                mask_input=current_logits[None, :, :] if use_mask else None, multimask_output=False,
                            )
                            current_mask, current_logits = corrected[0] > 0, corrected_logits[0]
                            row[f"iou_c{step}"] = compute_iou(current_mask, reference)
                            row[f"pred_iou_c{step}"] = float(corrected_scores[0])
                            row[f"vol_px_c{step}"] = mask_volume(current_mask)
                        rows.append(row)
                        done.add((sample_id, protocol, regime))
            embedded += 1
            if embedded % args.flush_every == 0:
                existing = flush(existing, rows, output)
                rows = []
                logger.info("%d frames complete, %.2f frames/s", embedded, embedded / (time.perf_counter() - started))
    flush(existing, rows, output)
    logger.info("Finished: %s", output)
    return 0


def flush(existing: pd.DataFrame, rows: List[Dict[str, object]], path: pathlib.Path) -> pd.DataFrame:
    combined = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True) if rows else existing
    tmp = path.with_suffix(".tmp")
    combined.to_csv(tmp, index=False)
    tmp.replace(path)
    return combined


def main() -> int:
    base = paths.BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=paths.ECHONET)
    parser.add_argument("--manifest-zip", type=pathlib.Path, default=base / "downloads" / "sonocorpus-manifest-v1.0.zip")
    parser.add_argument("--repo-dir", type=pathlib.Path, default=base / "sonobase")
    parser.add_argument("--ckpt-dir", type=pathlib.Path, default=base / "checkpoints")
    parser.add_argument("--out-dir", type=pathlib.Path, default=base / "work" / "echonet_validation")
    parser.add_argument("--model", default="sonobase", choices=sorted(MODEL_SPECS))
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--flush-every", type=int, default=50)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.manifest_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        m = build_manifest(args.data_dir, args.manifest_zip)
        m.to_csv(args.out_dir / "echonet_manifest.csv", index=False)
        print(m.exclusion.fillna("").value_counts().to_string())
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
