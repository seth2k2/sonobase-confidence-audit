"""Prepare SonoCorpus official splits and convert HC18, BUS-BRA, FUGC to SaUS SA-1B layout.

Uses the exact conversion logic from pinned AlfredQin/sonobase (`b6b2ab0920a4c8c0a6ac2146a8f8deada09ac4f4`)
so filenames, masks, categories, and RLE encodings match SonoBase Stage-1 100%.
Also saves clean metadata CSVs (HC18 pixel spacing + GT HC; BUS-BRA pathology + kfold + patient_id).
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import csv
import json
import logging
import pathlib
import shutil
import sys
import zipfile
from collections import defaultdict
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

logger = logging.getLogger(__name__)


def _add_sonobase_to_path(repo_dir: pathlib.Path) -> None:
    src_dir = str(repo_dir / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def unpack_manifest_and_splits(
    manifest_zip: pathlib.Path,
    manifest_dir: pathlib.Path,
    annotation_dir: pathlib.Path,
) -> Dict[str, List[str]]:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    # Extract only if splits folder doesn't already exist
    splits_candidates = list(manifest_dir.rglob("splits"))
    if not splits_candidates:
        logger.info(f"Extracting SonoCorpus manifest {manifest_zip} -> {manifest_dir}")
        with zipfile.ZipFile(manifest_zip, "r") as zf:
            zf.extractall(manifest_dir)
        splits_candidates = list(manifest_dir.rglob("splits"))

    if not splits_candidates:
        raise FileNotFoundError(f"Could not find 'splits/' directory after extracting {manifest_zip}")

    splits_dir = splits_candidates[0]
    copied: Dict[str, List[str]] = defaultdict(list)

    for txt_file in sorted(splits_dir.glob("*.txt")):
        stem = txt_file.stem
        if "_" not in stem:
            continue
        ds, split = stem.split("_", 1)
        if split == "README_PSEUDONYMISED":
            continue
        ds_out = annotation_dir / ds
        ds_out.mkdir(parents=True, exist_ok=True)
        dst = ds_out / f"{split}_list.txt"
        shutil.copy2(txt_file, dst)
        copied[ds].append(split)

    logger.info(f"Installed official splits for {len(copied)} datasets into {annotation_dir}")
    for target in ("HC18", "BUS-BRA", "FUGC", "CAMUS"):
        logger.info(f"  {target}: splits={copied.get(target, [])}")
    return dict(copied)


def convert_hc18(
    repo_dir: pathlib.Path,
    training_zip: pathlib.Path,
    csv_v1_path: pathlib.Path,
    csv_v2_path: pathlib.Path,
    saus_out_dir: pathlib.Path,
    meta_out_csv: pathlib.Path,
    force_reconvert: bool = False,
) -> int:
    _add_sonobase_to_path(repo_dir)
    from data.utils.sam2_annotator import SAM2VideoAnnotator

    marker = saus_out_dir / ".source_zenodo_1322001"
    if not force_reconvert and marker.is_file() and (saus_out_dir / "images").is_dir() and len(list((saus_out_dir / "images").glob("*.jpg"))) >= 990:
        logger.info(f"HC18 (Zenodo 1322001) already converted at {saus_out_dir}; refreshing metadata CSV only.")
    else:
        if saus_out_dir.exists():
            shutil.rmtree(saus_out_dir)
        extract_dir = training_zip.parent / "_extracted_hc18_1322001"
        if not extract_dir.exists():
            logger.info(f"Extracting {training_zip} -> {extract_dir}")
            with zipfile.ZipFile(training_zip, "r") as zf:
                zf.extractall(extract_dir)

        png_files = list(extract_dir.rglob("*.png"))
        mapping = defaultdict(dict)
        for f in png_files:
            stem = f.stem
            # Match upstream HC18.py exact logic: parts = filename.split("_")[:2]
            parts = stem.split("_")[:2]
            idx = "_".join(parts)
            if "Annotation" in stem:
                mapping[idx]["mask"] = f
            else:
                mapping[idx]["img"] = f

        categories = [{"supercategory": "fetal", "id": 1, "name": "fetal_head"}]
        annotator = SAM2VideoAnnotator(
            out_dir=saus_out_dir,
            dataset_name="HC18",
            categories=categories,
            save_visualization=False,
            video_environment="ultrasound",
            video_split="train",
        )

        processed = 0
        for idx in sorted(mapping.keys()):
            entry = mapping[idx]
            if "img" not in entry or "mask" not in entry:
                continue
            img = cv2.imread(str(entry["img"]))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask_raw = cv2.imread(str(entry["mask"]), cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                continue
            mask_filled = ndimage.binary_fill_holes(mask_raw > 0).astype(np.uint8)
            if not np.any(mask_filled > 0):
                continue
            annotator.add_2d(
                img_rgb,
                mask_filled,
                video_name=idx,
                format="sa-1b",
                metadata={"image_id": idx, "dataset": "HC18"},
            )
            processed += 1
        annotator.finalize()
        marker.write_text("zenodo:1322001\n", encoding="utf-8")
        logger.info(f"Converted HC18 (Zenodo 1322001): {processed} samples -> {saus_out_dir}")

    # Export clean HC18 metadata table, reconciling Zenodo 1322001 IDs with Zenodo 1327317 true patient prefixes
    df1 = pd.read_csv(csv_v1_path)
    df1.columns = ["filename", "pixel_spacing_mm", "gt_hc_mm"]
    df1["sample_id"] = df1["filename"].astype(str).str.strip().map(lambda s: pathlib.Path(s).stem)
    df1["join_key"] = df1["pixel_spacing_mm"].round(10).astype(str) + "|" + df1["gt_hc_mm"].round(4).astype(str)

    pt_lookup: Dict[str, str] = {}
    if csv_v2_path.is_file():
        df2 = pd.read_csv(csv_v2_path)
        df2.columns = ["filename", "pixel_spacing_mm", "gt_hc_mm"]
        df2["join_key"] = df2["pixel_spacing_mm"].round(10).astype(str) + "|" + df2["gt_hc_mm"].round(4).astype(str)
        df2["true_pt"] = df2["filename"].astype(str).str.split("_").str[0].astype(int).map(lambda n: f"HC18_pt_{n:03d}")
        pt_lookup = dict(zip(df2["join_key"], df2["true_pt"]))

    rows = []
    for _, r in df1.iterrows():
        sid = r["sample_id"]
        true_pt = pt_lookup.get(r["join_key"], f"HC18_img_{sid}")
        rows.append(
            {
                "sample_id": sid,
                "patient_id": true_pt,
                "pixel_spacing_mm": float(r["pixel_spacing_mm"]),
                "gt_hc_mm": float(r["gt_hc_mm"]),
            }
        )
    meta_out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(meta_out_csv, index=False)
    n_unique = len({r["patient_id"] for r in rows})
    logger.info(f"Saved HC18 metadata CSV ({len(rows)} rows, {n_unique} true unique patients) -> {meta_out_csv}")
    return len(rows)


def convert_busbra(
    repo_dir: pathlib.Path,
    busbra_zip: pathlib.Path,
    saus_out_dir: pathlib.Path,
    meta_out_csv: pathlib.Path,
) -> int:
    _add_sonobase_to_path(repo_dir)
    from data.utils.sam2_annotator import SAM2VideoAnnotator

    extract_dir = busbra_zip.parent / "_extracted_busbra"
    if not extract_dir.exists():
        logger.info(f"Extracting {busbra_zip} -> {extract_dir}")
        with zipfile.ZipFile(busbra_zip, "r") as zf:
            zf.extractall(extract_dir)

    data_dir = extract_dir / "BUSBRA" if (extract_dir / "BUSBRA").is_dir() else extract_dir
    if (data_dir / "bus_data.csv").is_file():
        csv_path = data_dir / "bus_data.csv"
    elif (data_dir / "5-fold-cv.csv").is_file():
        csv_path = data_dir / "5-fold-cv.csv"
    else:
        raise FileNotFoundError(f"Neither bus_data.csv nor 5-fold-cv.csv found in {data_dir}")
    df = pd.read_csv(csv_path)

    if (saus_out_dir / "images").is_dir() and len(list((saus_out_dir / "images").glob("*.jpg"))) >= 1870:
        logger.info(f"BUS-BRA already converted at {saus_out_dir}; refreshing metadata CSV only.")
    else:
        categories = [
            {"supercategory": "nodule", "id": 1, "name": "breast_nodule_benign"},
            {"supercategory": "nodule", "id": 2, "name": "breast_nodule_malignant"},
        ]
        annotator = SAM2VideoAnnotator(
            out_dir=saus_out_dir,
            dataset_name="BUS-BRA",
            categories=categories,
            save_visualization=False,
            video_environment="ultrasound",
            video_split="train",
        )
        images_dir = data_dir / "Images"
        masks_dir = data_dir / "Masks"
        processed = 0
        for _, row in df.iterrows():
            case_id = str(row["ID"]).strip()
            pathology = str(row["Pathology"]).strip().lower()
            kfold = int(row["kFold"]) if "kFold" in row and pd.notna(row["kFold"]) else int(row.get("K5P", -1))
            img_path = None
            for ext in (".png", ".jpg"):
                c = images_dir / f"{case_id}{ext}"
                if c.is_file():
                    img_path = c
                    break
            if img_path is None:
                continue
            idx = case_id.split("_")[-1]
            mask_path = masks_dir / f"mask_{idx}.png"
            if not mask_path.is_file():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            label = 1 if pathology == "benign" else 2
            mask_labeled = np.zeros_like(mask, dtype=np.uint8)
            mask_labeled[mask > 127] = label
            if not np.any(mask_labeled > 0):
                continue
            annotator.add_2d(
                img_rgb,
                mask_labeled,
                video_name=case_id,
                format="sa-1b",
                metadata={
                    "case_id": case_id,
                    "pathology": pathology,
                    "kfold": kfold,
                    "dataset": "BUS-BRA",
                },
            )
            processed += 1
        annotator.finalize()
        logger.info(f"Converted BUS-BRA: {processed} samples -> {saus_out_dir}")

    meta_rows = []
    for _, row in df.iterrows():
        case_id = str(row["ID"]).strip()
        # Use explicit `Case` column if available, else prefix `bus_0001`
        if "Case" in row and pd.notna(row["Case"]):
            pt_id = f"bus_case_{int(row['Case']):04d}"
        else:
            pt_id = case_id.split("-")[0].lower()
        item = {
            "sample_id": case_id,
            "patient_id": pt_id,
            "pathology": str(row["Pathology"]).strip().lower(),
            "kfold": int(row["kFold"]) if "kFold" in row and pd.notna(row["kFold"]) else int(row.get("K5P", -1)),
        }
        for col in ("Device", "BIRADS", "Side", "Histology", "Width", "Height"):
            if col in row and pd.notna(row[col]):
                item[col.lower()] = row[col]
        meta_rows.append(item)

    meta_out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).to_csv(meta_out_csv, index=False)
    logger.info(f"Saved BUS-BRA metadata CSV ({len(meta_rows)} rows) -> {meta_out_csv}")
    return len(meta_rows)


def convert_fugc(
    repo_dir: pathlib.Path,
    fugc_zip: pathlib.Path,
    saus_out_dir: pathlib.Path,
) -> int:
    _add_sonobase_to_path(repo_dir)
    from data.utils.sam2_annotator import SAM2VideoAnnotator

    if (saus_out_dir / "images").is_dir() and len(list((saus_out_dir / "images").glob("*.jpg"))) >= 435:
        logger.info(f"FUGC already converted at {saus_out_dir}.")
        return len(list((saus_out_dir / "images").glob("*.jpg")))

    extract_dir = fugc_zip.parent / "_extracted_fugc"
    if not extract_dir.exists():
        logger.info(f"Extracting {fugc_zip} -> {extract_dir}")
        with zipfile.ZipFile(fugc_zip, "r") as zf:
            zf.extractall(extract_dir)

    data_dir = extract_dir
    if (data_dir / "FUGC (Dataset)").is_dir():
        data_dir = data_dir / "FUGC (Dataset)"
    dataset_dir = data_dir / "dataset" if (data_dir / "dataset").is_dir() else data_dir

    split_paths = [
        ("train", dataset_dir / "train" / "labeled_data"),
        ("val", dataset_dir / "val"),
        ("test", dataset_dir / "test"),
    ]
    samples = []
    for split_name, split_dir in split_paths:
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            continue
        for img_file in sorted(images_dir.glob("*.png")):
            img_id = img_file.stem
            label_file = labels_dir / f"{img_id}.png"
            if label_file.is_file():
                samples.append((split_name, img_id, img_file, label_file))

    categories = [
        {"supercategory": "fetal", "id": 1, "name": "structure_1"},
        {"supercategory": "fetal", "id": 2, "name": "structure_2"},
    ]
    annotator = SAM2VideoAnnotator(
        out_dir=saus_out_dir,
        dataset_name="FUGC",
        categories=categories,
        save_visualization=False,
        video_environment="ultrasound",
        video_split="train",
    )

    processed = 0
    for split_name, img_id, img_file, label_file in samples:
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(label_file), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        mask = mask.astype(np.uint8)
        if not np.any(mask > 0):
            continue
        image_name = f"{split_name}_{img_id}"
        annotator.add_2d(
            img_rgb,
            mask,
            video_name=image_name,
            format="sa-1b",
            metadata={"image_id": img_id, "split": split_name, "dataset": "FUGC"},
        )
        processed += 1

    annotator.finalize()
    logger.info(f"Converted FUGC: {processed} samples -> {saus_out_dir}")
    return processed


def convert_camus(
    repo_dir: pathlib.Path,
    camus_hf_dir: pathlib.Path,
    manifest_dir: pathlib.Path,
    saus_out_dir: pathlib.Path,
    ann_camus_dir: pathlib.Path,
    meta_out_csv: pathlib.Path,
    force_reconvert: bool = False,
) -> int:
    """Convert CAMUS ED/ES frames (MedOtter/CAMUS CREATIS mirror) to SaUS SA-1B layout.

    Important orientation parity:
    MedOtter/CAMUS stores raw nibabel (X, Y) arrays (probe fan sideways, apex left),
    whereas upstream `CAMUS.py` uses `SimpleITK.GetArrayFromImage` which yields the
    transposed (Y, X) canonical apical orientation (apex top, left atrium bottom).
    We transpose `(img.T, mask.T)` and apply `mask[img == 0] = 0` to match upstream
    `CAMUS.py` and `simpsons_biplane.py` exactly.
    """
    import io
    from PIL import Image

    _add_sonobase_to_path(repo_dir)
    from data.utils.sam2_annotator import SAM2VideoAnnotator
    from nemo_cv.components.analysis.measurements.simpsons_biplane import lv_volume_simpsons

    parquet_files = [camus_hf_dir / f"{s}.parquet" for s in ("train", "validation", "test")]
    missing = [str(p) for p in parquet_files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CAMUS parquet files: {missing}")

    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)

    # Expand official SonoCorpus video splits (patientXXXX_YCH) -> 2D ED/ES frame splits
    splits_candidates = list(manifest_dir.rglob("splits"))
    if not splits_candidates:
        raise FileNotFoundError(f"Could not find SonoCorpus splits dir under {manifest_dir}")
    splits_dir = splits_candidates[0]
    ann_camus_dir.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val", "test"):
        src_txt = splits_dir / f"CAMUS_{sp}.txt"
        if not src_txt.is_file():
            raise FileNotFoundError(f"Missing official CAMUS split file: {src_txt}")
        video_ids = [line.strip() for line in src_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        frame_ids = []
        for vid in video_ids:
            frame_ids.append(f"{vid}_ED")
            frame_ids.append(f"{vid}_ES")
        (ann_camus_dir / f"{sp}_list.txt").write_text("\n".join(frame_ids) + "\n", encoding="utf-8")
        logger.info(f"Wrote official CAMUS ED/ES split {sp}: {len(video_ids)} views -> {len(frame_ids)} frames")

    marker = saus_out_dir / ".source_medotter_camus_transposed"
    need_convert = force_reconvert or not (
        marker.is_file()
        and (saus_out_dir / "images").is_dir()
        and len(list((saus_out_dir / "images").glob("*.jpg"))) >= 2000
    )

    annotator = None
    if need_convert:
        if saus_out_dir.exists():
            shutil.rmtree(saus_out_dir)
        categories = [
            {"supercategory": "cardiac", "id": 1, "name": "endocardium"},
            {"supercategory": "cardiac", "id": 2, "name": "epicardium"},
            {"supercategory": "cardiac", "id": 3, "name": "atrium_wall"},
        ]
        annotator = SAM2VideoAnnotator(
            out_dir=saus_out_dir,
            dataset_name="CAMUS",
            categories=categories,
            save_visualization=False,
            video_environment="ultrasound",
            video_split="train",
        )
    else:
        logger.info(f"CAMUS already converted at {saus_out_dir}; refreshing metadata CSV only.")

    meta_rows = []
    processed = 0
    for _, row in df.iterrows():
        pid = str(row["patient_id"]).strip()
        view = str(row["view"]).strip()
        phase = str(row["phase"]).strip()
        sid = f"{pid}_{view}_{phase}"
        spacing_mm = float(row["spacing_x"])

        img_raw = np.array(Image.open(io.BytesIO(row["image"]["bytes"])))
        msk_raw = np.array(Image.open(io.BytesIO(row["mask"]["bytes"])))
        # Canonical SimpleITK apical orientation (apex top, LA bottom)
        img = img_raw.T.astype(np.uint8)
        msk = msk_raw.T.astype(np.uint8).copy()
        msk[img == 0] = 0

        simp = lv_volume_simpsons(msk == 1)
        gt_vol_ml = float(simp.volume_mL(spacing_mm)) if simp is not None else float("nan")

        if annotator is not None:
            img_rgb = np.stack([img, img, img], axis=-1) if img.ndim == 2 else img
            annotator.add_2d(
                img_rgb,
                msk,
                video_name=sid,
                format="sa-1b",
                metadata={
                    "patient_id": pid,
                    "view": view,
                    "phase": phase,
                    "image_quality": str(row["image_quality"]),
                    "dataset": "CAMUS",
                },
            )
            processed += 1

        meta_rows.append(
            {
                "sample_id": sid,
                "patient_id": pid,
                "view": view,
                "phase": phase,
                "image_quality": str(row["image_quality"]).strip(),
                "sex": str(row["sex"]).strip() if pd.notna(row["sex"]) else "",
                "age": float(row["age"]) if pd.notna(row["age"]) else float("nan"),
                "gt_ef_clinical": float(row["ef"]) if pd.notna(row["ef"]) else float("nan"),
                "pixel_spacing_mm": spacing_mm,
                "gt_lv_vol_ml": gt_vol_ml,
                "cfg_phase_reliable": bool(row["cfg_phase_reliable"]),
            }
        )

    if annotator is not None:
        annotator.finalize()
        marker.write_text("medotter_camus_ed_es_transposed\n", encoding="utf-8")
        logger.info(f"Converted CAMUS ED/ES: {processed} frames -> {saus_out_dir}")

    meta_out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(meta_rows).to_csv(meta_out_csv, index=False)
    n_pts = len({r["patient_id"] for r in meta_rows})
    logger.info(f"Saved CAMUS metadata CSV ({len(meta_rows)} rows, {n_pts} patients) -> {meta_out_csv}")
    return len(meta_rows)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Prepare SonoCorpus splits and convert HC18/BUS-BRA/FUGC/CAMUS.")
    parser.add_argument(
        "--base-dir",
        type=pathlib.Path,
        default=paths.BASE,
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional subset of datasets to prepare (e.g. --only CAMUS).",
    )
    args = parser.parse_args()

    base = args.base_dir
    repo_dir = base / "sonobase"
    dl_dir = base / "downloads"
    work_dir = base / "work"
    manifest_dir = work_dir / "sonocorpus_manifest"
    saus_dir = work_dir / "SaUS"
    ann_dir = work_dir / "SaUS_Annotation" / "38_pt_8_bm_7_ext_v2"
    meta_dir = work_dir / "metadata"

    only_set = {x.upper() for x in args.only} if args.only else None

    if only_set is None:
        unpack_manifest_and_splits(
            dl_dir / "sonocorpus-manifest-v1.0.zip",
            manifest_dir,
            ann_dir,
        )
    if only_set is None or "HC18" in only_set:
        convert_hc18(
            repo_dir,
            dl_dir / "hc18_1322001_training_set.zip",
            dl_dir / "hc18_1322001_training_set_pixel_size_and_HC.csv",
            dl_dir / "training_set_pixel_size_and_HC.csv",
            saus_dir / "HC18",
            meta_dir / "hc18_metadata.csv",
        )
    if only_set is None or "BUS-BRA" in only_set:
        convert_busbra(
            repo_dir,
            dl_dir / "BUSBRA.zip",
            saus_dir / "BUS-BRA",
            meta_dir / "busbra_metadata.csv",
        )
    if only_set is None or "FUGC" in only_set:
        convert_fugc(
            repo_dir,
            dl_dir / "FUGC.zip",
            saus_dir / "FUGC",
        )
    if (only_set is None or "CAMUS" in only_set) and (dl_dir / "camus_hf").is_dir():
        convert_camus(
            repo_dir,
            dl_dir / "camus_hf",
            manifest_dir,
            saus_dir / "CAMUS",
            ann_dir / "CAMUS",
            meta_dir / "camus_metadata.csv",
        )
    logger.info("ALL DATASETS PREPARED SUCCESSFULLY.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
