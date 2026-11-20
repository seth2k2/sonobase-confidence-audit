"""Validate SaUS dataset layout, COCO-RLE masks, and cross-split patient overlap.

Implements Section 6.3 of README.md plus patient-ID leakage audits for HC18 and BUS-BRA.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as coco_mask


def load_patient_map(metadata_csv: Optional[pathlib.Path]) -> Dict[str, str]:
    """Load `sample_id -> patient_id` lookup from a reconciled metadata CSV."""
    if metadata_csv is None or not metadata_csv.is_file():
        return {}
    lookup: Dict[str, str] = {}
    with metadata_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "sample_id" not in reader.fieldnames or "patient_id" not in reader.fieldnames:
            raise ValueError(f"Metadata CSV {metadata_csv} must contain 'sample_id' and 'patient_id' columns.")
        for row in reader:
            sid = str(row["sample_id"]).strip()
            pid = str(row["patient_id"]).strip()
            if sid and pid:
                lookup[sid] = pid
    return lookup


def resolve_patient_id(dataset: str, sample_id: str, patient_map: Optional[Dict[str, str]] = None) -> str:
    if patient_map and sample_id in patient_map:
        return patient_map[sample_id]
    return extract_patient_id(dataset, sample_id)


def extract_patient_id(dataset: str, sample_id: str) -> str:
    """Derive patient/subject group ID from sample_id when identifiers permit."""
    ds = dataset.upper()
    if ds == "HC18":
        # HC18 sample IDs follow `<numeric_patient_prefix>_HC` or `<numeric_patient_prefix>_2HC`
        m = re.match(r"^(\d+)_", sample_id)
        if m:
            return f"HC18_pt_{m.group(1)}"
        return sample_id
    if ds in ("BUS-BRA", "BUSBRA"):
        # BUS-BRA IDs look like `bus_0001-l`, `bus_0001-r`, `bus_0001-s`, etc.
        m = re.match(r"^(bus_\d+)", sample_id, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return sample_id
    if ds == "CAMUS":
        # CAMUS IDs look like `patient0004_2CH_ED` or `patient0004_4CH`
        m = re.match(r"^(patient\d+)", sample_id, flags=re.IGNORECASE)
        if m:
            return m.group(1).lower()
        return sample_id
    # FUGC and datasets without patient prefixes fall back to image-level clustering
    return f"{ds}_{sample_id}"


def read_split_ids(split_path: pathlib.Path) -> List[str]:
    if not split_path.is_file():
        raise FileNotFoundError(f"Split list not found: {split_path}")
    with split_path.open("r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def validate_dataset(
    dataset_dir: pathlib.Path,
    annotation_dir: pathlib.Path,
    dataset: str,
    split: str = "test",
    max_samples: Optional[int] = None,
    image_ext: str = ".jpg",
    gt_ext: str = ".json",
    metadata_csv: Optional[pathlib.Path] = None,
) -> Dict[str, object]:
    split_file = annotation_dir / dataset / f"{split}_list.txt"
    sample_ids = read_split_ids(split_file)
    if max_samples is not None:
        sample_ids = sample_ids[:max_samples]

    # Auto-detect reconciled metadata CSV alongside SaUS work dir if not explicitly provided
    if metadata_csv is None:
        meta_dir = dataset_dir.parent / "metadata"
        auto_candidates = {
            "HC18": meta_dir / "hc18_metadata.csv",
            "BUS-BRA": meta_dir / "busbra_metadata.csv",
            "CAMUS": meta_dir / "camus_metadata.csv",
        }
        cand = auto_candidates.get(dataset.upper())
        if cand is not None and cand.is_file():
            metadata_csv = cand

    patient_map = load_patient_map(metadata_csv)

    ds_root = dataset_dir / dataset
    img_dir = ds_root / "images"
    gt_dir = ds_root / "gt"

    missing_images: List[str] = []
    missing_gt: List[str] = []
    undecodable_masks: List[str] = []
    shape_mismatches: List[str] = []
    empty_masks: List[str] = []
    total_objects = 0
    category_counts: Counter = Counter()

    for sid in sample_ids:
        img_path = img_dir / f"{sid}{image_ext}"
        gt_path = gt_dir / f"{sid}{gt_ext}"

        if not img_path.is_file():
            missing_images.append(sid)
            continue
        if not gt_path.is_file():
            missing_gt.append(sid)
            continue

        with Image.open(img_path) as im:
            w, h = im.size

        try:
            with gt_path.open("r", encoding="utf-8") as f:
                ann = json.load(f)
            anns = ann.get("annotations", [])
            if not anns:
                empty_masks.append(sid)
                continue
            for idx, a in enumerate(anns):
                seg = a.get("segmentation")
                if seg is None:
                    undecodable_masks.append(f"{sid}#obj{idx}:missing_seg")
                    continue
                m = coco_mask.decode(seg)
                if m.ndim == 3:
                    m = m[..., 0]
                if m.shape != (h, w):
                    shape_mismatches.append(f"{sid}#obj{idx}:mask={m.shape},img={(h, w)}")
                if int(np.sum(m > 0)) == 0:
                    empty_masks.append(f"{sid}#obj{idx}")
                total_objects += 1
                cat = a.get("category_name") or str(a.get("category_id"))
                category_counts[cat] += 1
        except Exception as exc:
            undecodable_masks.append(f"{sid}:{exc}")

    # Audit cross-split sample and patient overlap across all available split files
    split_audit = audit_split_overlap(annotation_dir / dataset, dataset, patient_map=patient_map)
    if metadata_csv is not None:
        split_audit["patient_id_source"] = str(metadata_csv)
    else:
        split_audit["patient_id_source"] = "sample_id_prefix"

    report = {
        "dataset": dataset,
        "split": split,
        "n_checked": len(sample_ids),
        "n_total_objects": total_objects,
        "category_counts": dict(category_counts),
        "n_missing_images": len(missing_images),
        "n_missing_gt": len(missing_gt),
        "n_undecodable_masks": len(undecodable_masks),
        "n_shape_mismatches": len(shape_mismatches),
        "n_empty_masks": len(empty_masks),
        "missing_images_sample": missing_images[:10],
        "missing_gt_sample": missing_gt[:10],
        "undecodable_sample": undecodable_masks[:10],
        "shape_mismatch_sample": shape_mismatches[:10],
        "split_overlap_audit": split_audit,
        "ok": (
            len(missing_images) == 0
            and len(missing_gt) == 0
            and len(undecodable_masks) == 0
            and len(shape_mismatches) == 0
            and len(empty_masks) == 0
            and len(sample_ids) > 0
        ),
    }
    return report


def audit_split_overlap(
    ann_ds_dir: pathlib.Path,
    dataset: str,
    patient_map: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    canonical_order = ("train", "val", "test")
    splits: Dict[str, List[str]] = {}
    for name in canonical_order:
        p = ann_ds_dir / f"{name}_list.txt"
        if p.is_file():
            splits[name] = read_split_ids(p)

    patient_sets: Dict[str, Set[str]] = {
        k: {resolve_patient_id(dataset, sid, patient_map) for sid in v} for k, v in splits.items()
    }
    id_sets: Dict[str, Set[str]] = {k: set(v) for k, v in splits.items()}

    # Count multi-image patient groups overall
    all_ids = [sid for v in splits.values() for sid in v]
    pt_counts = Counter(resolve_patient_id(dataset, sid, patient_map) for sid in all_ids)
    multi_pt = {pt: c for pt, c in pt_counts.items() if c > 1}

    pairwise: Dict[str, Dict[str, int]] = {}
    names = [n for n in canonical_order if n in splits]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pt_ov = patient_sets[a] & patient_sets[b]
            img_ov_in_a = sum(1 for sid in splits[a] if resolve_patient_id(dataset, sid, patient_map) in pt_ov)
            img_ov_in_b = sum(1 for sid in splits[b] if resolve_patient_id(dataset, sid, patient_map) in pt_ov)
            pairwise[f"{a}_vs_{b}"] = {
                "sample_id_overlap": len(id_sets[a] & id_sets[b]),
                "patient_group_overlap": len(pt_ov),
                f"images_in_{a}_with_overlapping_patient": img_ov_in_a,
                f"images_in_{b}_with_overlapping_patient": img_ov_in_b,
            }

    if "train" in splits and "val" in splits and "test" in splits:
        tv_pts = patient_sets["train"] | patient_sets["val"]
        ov_tv_test = tv_pts & patient_sets["test"]
        pairwise["train_union_val_vs_test"] = {
            "sample_id_overlap": len((id_sets["train"] | id_sets["val"]) & id_sets["test"]),
            "patient_group_overlap": len(ov_tv_test),
            "images_in_test_with_overlapping_patient": sum(
                1 for sid in splits["test"] if resolve_patient_id(dataset, sid, patient_map) in ov_tv_test
            ),
        }

    return {
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "unique_patients_per_split": {k: len(v) for k, v in patient_sets.items()},
        "total_unique_patients_all_splits": len(pt_counts),
        "n_multi_image_patient_groups": len(multi_pt),
        "n_images_in_multi_image_groups": sum(multi_pt.values()),
        "pairwise_overlap": pairwise,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate SaUS dataset layout and patient-split isolation.")
    parser.add_argument("--dataset-dir", type=pathlib.Path, required=True)
    parser.add_argument("--annotation-dir", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--metadata-csv", type=pathlib.Path, default=None)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    report = validate_dataset(
        dataset_dir=args.dataset_dir,
        annotation_dir=args.annotation_dir,
        dataset=args.dataset,
        split=args.split,
        max_samples=args.max_samples,
        metadata_csv=args.metadata_csv,
    )
    print(json.dumps(report, indent=2))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
