"""Fragment-checked patcher for upstream SonoBase Stage-1 score export.

Implements Section 7 of README.md:
- Verifies every expected source fragment appears exactly once in
  `prediction_io.py` and `save_predictions.py` before modifying anything.
- Creates `.before_iou_export.bak` backups on first patch.
- Exports `model_predicted_iou` into `PerSampleRecord` and `per_sample_metrics.csv`,
  preserving the latest selected score after any correction clicks.
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
from typing import List, Tuple

PREDICTION_IO_REL = pathlib.Path("src/nemo_cv/components/analysis/prediction_io.py")
SAVE_PREDICTIONS_REL = pathlib.Path("src/nemo_cv/recipes/analysis/save_predictions.py")


PREDICTION_IO_REPLACEMENTS: List[Tuple[str, str]] = [
    (
        '    "iou_sq1024",             # nullable\n'
        '    "dice_sq1024",            # nullable\n'
        "]",
        '    "iou_sq1024",             # nullable\n'
        '    "dice_sq1024",            # nullable\n'
        '    "model_predicted_iou",    # nullable; SAM2 decoder predicted IoU for selected mask\n'
        "]",
    ),
    (
        "    iou_sq1024: Optional[float] = None\n"
        "    dice_sq1024: Optional[float] = None\n",
        "    iou_sq1024: Optional[float] = None\n"
        "    dice_sq1024: Optional[float] = None\n"
        "    model_predicted_iou: Optional[float] = None\n",
    ),
    (
        '        "gt_clinical_value", "pred_clinical_value",\n'
        "    }",
        '        "gt_clinical_value", "pred_clinical_value",\n'
        '        "iou_sq1024", "dice_sq1024", "model_predicted_iou",\n'
        "    }",
    ),
]


SAVE_PREDICTIONS_REPLACEMENTS: List[Tuple[str, str]] = [
    (
        "    best = int(np.argmax(scores))\n"
        "    current_pred = masks[best].astype(np.uint8)\n"
        "    low_res_sel = low_res[best]\n",
        "    best = int(np.argmax(scores))\n"
        "    current_pred = masks[best].astype(np.uint8)\n"
        "    low_res_sel = low_res[best]\n"
        "    selected_score = float(scores[best])\n",
    ),
    (
        "        current_pred = masks[0].astype(np.uint8)\n"
        "        low_res_sel = low_res[0]\n"
        "\n"
        "    if return_low_res:\n"
        "        return current_pred, record, low_res_sel\n"
        "    return current_pred, record",
        "        current_pred = masks[0].astype(np.uint8)\n"
        "        low_res_sel = low_res[0]\n"
        "        selected_score = float(scores[0])\n"
        "\n"
        "    if return_low_res:\n"
        "        return current_pred, record, low_res_sel, selected_score\n"
        "    return current_pred, record, selected_score",
    ),
    (
        "                        if self._score_square_grid:\n"
        "                            pred_mask, prompt_rec, low_res_sel = out\n"
        "                            sq = score_on_square_grid(low_res_sel, obj.mask)\n"
        "                        else:\n"
        "                            pred_mask, prompt_rec = out\n"
        "                            sq = None\n"
        "                        sample_records.extend(self._save_image_record(\n"
        "                            sample_dir, sample, image, obj, pred_mask, prompt_rec,\n"
        "                            iteration=None, save_overlays=save_overlays, square=sq,\n"
        "                        ))",
        "                        if self._score_square_grid:\n"
        "                            pred_mask, prompt_rec, low_res_sel, pred_score = out\n"
        "                            sq = score_on_square_grid(low_res_sel, obj.mask)\n"
        "                        else:\n"
        "                            pred_mask, prompt_rec, pred_score = out\n"
        "                            sq = None\n"
        "                        sample_records.extend(self._save_image_record(\n"
        "                            sample_dir, sample, image, obj, pred_mask, prompt_rec,\n"
        "                            iteration=None, save_overlays=save_overlays, square=sq,\n"
        "                            model_predicted_iou=pred_score,\n"
        "                        ))",
    ),
    (
        "        save_overlays: bool,\n"
        "        square: Optional[Tuple[float, float]] = None,\n"
        "    ) -> List[pio.PerSampleRecord]:",
        "        save_overlays: bool,\n"
        "        square: Optional[Tuple[float, float]] = None,\n"
        "        model_predicted_iou: Optional[float] = None,\n"
        "    ) -> List[pio.PerSampleRecord]:",
    ),
    (
        "            iou_sq1024=(square[0] if square else None),\n"
        "            dice_sq1024=(square[1] if square else None),\n"
        "        )]",
        "            iou_sq1024=(square[0] if square else None),\n"
        "            dice_sq1024=(square[1] if square else None),\n"
        "            model_predicted_iou=model_predicted_iou,\n"
        "        )]",
    ),
    (
        "        best = int(np.argmax(scores))\n"
        "        current_pred = masks[best].astype(np.uint8)\n"
        "\n"
        "        if 0 in iter_snapshots:\n"
        "            records.extend(self._save_image_record(\n"
        "                sample_dir, sample, image, obj, current_pred,\n"
        "                _clone_prompt(prompt_rec), iteration=0,\n"
        "                save_overlays=save_overlays,\n"
        "            ))",
        "        best = int(np.argmax(scores))\n"
        "        current_pred = masks[best].astype(np.uint8)\n"
        "        selected_score = float(scores[best])\n"
        "\n"
        "        if 0 in iter_snapshots:\n"
        "            records.extend(self._save_image_record(\n"
        "                sample_dir, sample, image, obj, current_pred,\n"
        "                _clone_prompt(prompt_rec), iteration=0,\n"
        "                save_overlays=save_overlays,\n"
        "                model_predicted_iou=selected_score,\n"
        "            ))",
    ),
    (
        "            current_pred = masks[0].astype(np.uint8)\n"
        "\n"
        "            if n_iter in iter_snapshots:\n"
        "                records.extend(self._save_image_record(\n"
        "                    sample_dir, sample, image, obj, current_pred,\n"
        "                    _clone_prompt(prompt_rec), iteration=n_iter,\n"
        "                    save_overlays=save_overlays,\n"
        "                ))",
        "            current_pred = masks[0].astype(np.uint8)\n"
        "            selected_score = float(scores[0])\n"
        "\n"
        "            if n_iter in iter_snapshots:\n"
        "                records.extend(self._save_image_record(\n"
        "                    sample_dir, sample, image, obj, current_pred,\n"
        "                    _clone_prompt(prompt_rec), iteration=n_iter,\n"
        "                    save_overlays=save_overlays,\n"
        "                    model_predicted_iou=selected_score,\n"
        "                ))",
    ),
]


def _normalize_newlines(text: str) -> Tuple[str, str]:
    eol = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n"), eol


def apply_patch(repo: pathlib.Path, dry_run: bool = False) -> None:
    targets = [
        (repo / PREDICTION_IO_REL, PREDICTION_IO_REPLACEMENTS),
        (repo / SAVE_PREDICTIONS_REL, SAVE_PREDICTIONS_REPLACEMENTS),
    ]

    staged = []
    for path, replacements in targets:
        if not path.is_file():
            raise FileNotFoundError(f"Expected upstream file not found: {path}")
        with path.open("r", encoding="utf-8", newline="") as f:
            raw = f.read()
        text, eol = _normalize_newlines(raw)
        if "model_predicted_iou" in text:
            raise RuntimeError(f"File already appears patched (contains 'model_predicted_iou'): {path}")
        for idx, (old, new) in enumerate(replacements):
            count = text.count(old)
            if count != 1:
                raise RuntimeError(
                    f"Patch check failed for {path} fragment #{idx}: expected 1 match, found {count}."
                )
            text = text.replace(old, new, 1)
        staged.append((path, text.replace("\n", eol)))

    if dry_run:
        print("DRY RUN OK: all fragments matched exactly once.")
        return

    for path, updated in staged:
        bak = path.with_name(path.name + ".before_iou_export.bak")
        if not bak.exists():
            shutil.copy2(path, bak)
        with path.open("w", encoding="utf-8", newline="") as f:
            f.write(updated)
        print(f"Patched: {path} (backup: {bak})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Patch SonoBase Stage-1 to export model_predicted_iou.")
    parser.add_argument("--repo", type=pathlib.Path, required=True, help="Path to cloned AlfredQin/sonobase repo.")
    parser.add_argument("--dry-run", action="store_true", help="Verify fragments without modifying files.")
    args = parser.parse_args()
    try:
        apply_patch(args.repo, dry_run=args.dry_run)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
