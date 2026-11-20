"""Standalone score-calibration & failure-detection analyzer (README.md Section 11).

Supports:
1. Within-dataset group-held-out 70/30 calibration/evaluation split.
2. Separate disjoint `--calibration-csv` and `--csv` evaluation mode (including cross-domain transfer).
3. Explicit `--group-map` CSV (`sample_id,group_id` or `dataset,sample_id,group_id`) for patient-level grouping.

Writes:
- `summary.csv`
- `<dataset>_heldout_predictions.csv`
- `<dataset>_reliability_bins.csv`
- `<dataset>_risk_coverage.csv`
"""

from __future__ import annotations

import argparse
import pathlib
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


def _attach_groups(df: pd.DataFrame, group_map_path: Optional[pathlib.Path]) -> pd.Series:
    if group_map_path is None:
        if "patient_id" in df.columns and df["patient_id"].notna().all():
            return df["patient_id"].astype(str)
        return df["sample_id"].astype(str)

    gm = pd.read_csv(group_map_path)
    if "dataset" in gm.columns and "dataset" in df.columns:
        key_df = df["dataset"].astype(str) + "::" + df["sample_id"].astype(str)
        key_gm = gm["dataset"].astype(str) + "::" + gm["sample_id"].astype(str)
        lookup = dict(zip(key_gm, gm["group_id"].astype(str)))
        mapped = key_df.map(lookup)
    else:
        lookup = dict(zip(gm["sample_id"].astype(str), gm["group_id"].astype(str)))
        mapped = df["sample_id"].astype(str).map(lookup)

    if mapped.isna().any():
        missing = df.loc[mapped.isna(), "sample_id"].unique()[:10].tolist()
        raise ValueError(f"Group map missing IDs (first 10): {missing}")
    return mapped


def compute_reliability_bins(scores: np.ndarray, ious: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(scores, quantiles))
    if len(edges) < 2:
        return pd.DataFrame(
            [{"bin": 0, "n": len(scores), "mean_score": float(np.mean(scores)), "mean_iou": float(np.mean(ious))}]
        )
    bin_idx = np.clip(np.digitize(scores, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        rows.append(
            {
                "bin": b,
                "score_lo": float(edges[b]),
                "score_hi": float(edges[b + 1]),
                "n": int(mask.sum()),
                "mean_score": float(np.mean(scores[mask])),
                "mean_iou": float(np.mean(ious[mask])),
                "abs_gap": float(abs(np.mean(scores[mask]) - np.mean(ious[mask]))),
            }
        )
    return pd.DataFrame(rows)


def compute_risk_coverage(scores: np.ndarray, ious: np.ndarray, failure_iou: float) -> pd.DataFrame:
    order = np.argsort(-scores, kind="mergesort")  # deterministic descending sort
    sorted_iou = ious[order]
    sorted_fail = (sorted_iou < failure_iou).astype(float)
    n = len(sorted_iou)
    covs = np.linspace(0.1, 1.0, 19)
    rows = []
    for cov in covs:
        k = max(1, int(round(cov * n)))
        rows.append(
            {
                "coverage": float(k / n),
                "n_retained": k,
                "mean_iou_retained": float(np.mean(sorted_iou[:k])),
                "mean_risk_1_minus_iou": float(1.0 - np.mean(sorted_iou[:k])),
                "failure_rate_retained": float(np.mean(sorted_fail[:k])),
            }
        )
    return pd.DataFrame(rows)


def analyze_csv(
    eval_csv: pathlib.Path,
    outdir: pathlib.Path,
    calibration_csv: Optional[pathlib.Path] = None,
    group_map: Optional[pathlib.Path] = None,
    failure_iou: float = 0.70,
    test_size: float = 0.30,
    seed: int = 42,
    protocol: Optional[str] = None,
    allow_group_overlap: bool = False,
) -> Dict[str, object]:
    df = pd.read_csv(eval_csv)
    if protocol is not None and "prompt_protocol" in df.columns:
        df = df[df["prompt_protocol"] == protocol].copy()
    elif "prompt_protocol" in df.columns and df["prompt_protocol"].nunique() > 1:
        protos = sorted(df["prompt_protocol"].dropna().unique().tolist())
        raise ValueError(
            f"Multiple prompt protocols found in {eval_csv}: {protos}. "
            "Pass --protocol to keep point and box protocols strictly separate (README.md Section 9)."
        )
    df = df.dropna(subset=["iou", "model_predicted_iou"]).copy()
    df["group_id"] = _attach_groups(df, group_map)

    dataset_name = str(df["dataset"].iloc[0]) if "dataset" in df.columns and len(df) else "dataset"
    n_overlapping_groups = 0
    n_excluded_rows = 0

    if calibration_csv is not None:
        cal_df = pd.read_csv(calibration_csv)
        if protocol is not None and "prompt_protocol" in cal_df.columns:
            cal_df = cal_df[cal_df["prompt_protocol"] == protocol].copy()
        cal_df = cal_df.dropna(subset=["iou", "model_predicted_iou"]).copy()
        cal_df["group_id"] = _attach_groups(cal_df, group_map)
        overlap = set(cal_df["group_id"]) & set(df["group_id"])
        n_overlapping_groups = len(overlap)
        if overlap:
            if allow_group_overlap:
                print(f"WARNING: {len(overlap)} group_ids overlap between calibration and eval CSVs (kept via --allow-group-overlap).")
                test_df = df.copy()
                mode = "separate_calibration_with_overlap"
            else:
                before = len(df)
                test_df = df[~df["group_id"].isin(overlap)].copy()
                n_excluded_rows = before - len(test_df)
                print(
                    f"INFO: Excluded {n_excluded_rows} eval rows from {len(overlap)} overlapping group_ids "
                    f"to enforce strict patient/group disjointness ({len(test_df)} eval rows retained)."
                )
                if len(test_df) < 5:
                    raise ValueError(
                        f"Too few disjoint evaluation rows ({len(test_df)}) after excluding {len(overlap)} overlapping groups."
                    )
                mode = "disjoint_calibration"
        else:
            test_df = df.copy()
            mode = "disjoint_calibration"
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        cal_idx, test_idx = next(gss.split(df, groups=df["group_id"]))
        cal_df = df.iloc[cal_idx].copy()
        test_df = df.iloc[test_idx].copy()
        mode = "within_dataset_group_split"

    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(cal_df["model_predicted_iou"].to_numpy(), cal_df["iou"].to_numpy())
    test_df["calibrated_iou"] = iso.predict(test_df["model_predicted_iou"].to_numpy())
    test_df["is_failure"] = (test_df["iou"] < failure_iou).astype(int)

    scores = test_df["model_predicted_iou"].to_numpy(dtype=float)
    ious = test_df["iou"].to_numpy(dtype=float)
    cal_ious = test_df["calibrated_iou"].to_numpy(dtype=float)
    fails = test_df["is_failure"].to_numpy(dtype=int)

    rho, pval = spearmanr(scores, ious)
    raw_mae = float(np.mean(np.abs(scores - ious)))
    raw_rmse = float(np.sqrt(np.mean((scores - ious) ** 2)))
    iso_mae = float(np.mean(np.abs(cal_ious - ious)))
    iso_rmse = float(np.sqrt(np.mean((cal_ious - ious) ** 2)))

    if 0 < fails.sum() < len(fails):
        auroc = float(roc_auc_score(fails, -scores))
        auprc = float(average_precision_score(fails, -scores))
    else:
        auroc = float("nan")
        auprc = float("nan")

    rc_df = compute_risk_coverage(scores, ious, failure_iou)
    rel_df = compute_reliability_bins(scores, ious, n_bins=10)
    cal_rel_df = compute_reliability_bins(cal_ious, ious, n_bins=10)
    ece = float(np.sum(rel_df["n"] * rel_df["abs_gap"]) / max(rel_df["n"].sum(), 1))
    iso_ece = float(np.sum(cal_rel_df["n"] * cal_rel_df["abs_gap"]) / max(cal_rel_df["n"].sum(), 1))

    row_80 = rc_df.iloc[(rc_df["coverage"] - 0.80).abs().argsort()[:1]].iloc[0]

    summary = {
        "dataset": dataset_name,
        "protocol": protocol if protocol is not None else (str(df["prompt_protocol"].iloc[0]) if "prompt_protocol" in df.columns and len(df) else "all"),
        "mode": mode,
        "n_cal": int(len(cal_df)),
        "n_eval": int(len(test_df)),
        "n_eval_groups": int(test_df["group_id"].nunique()),
        "n_overlapping_groups_detected": int(n_overlapping_groups),
        "n_eval_rows_excluded_for_overlap": int(n_excluded_rows),
        "n_failures": int(fails.sum()),
        "failure_rate": float(fails.mean()),
        "failure_iou_threshold": failure_iou,
        "mean_observed_iou": float(np.mean(ious)),
        "mean_predicted_iou": float(np.mean(scores)),
        "spearman_rho": float(rho),
        "spearman_p": float(pval),
        "raw_mae": raw_mae,
        "raw_rmse": raw_rmse,
        "raw_ece": ece,
        "isotonic_mae": iso_mae,
        "isotonic_rmse": iso_rmse,
        "isotonic_ece": iso_ece,
        "failure_auroc": auroc,
        "failure_auprc": auprc,
        "risk_at_80pct_coverage": float(row_80["mean_risk_1_minus_iou"]),
        "failure_rate_at_80pct_coverage": float(row_80["failure_rate_retained"]),
    }

    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(outdir / "summary.csv", index=False)
    test_df.to_csv(outdir / f"{dataset_name}_heldout_predictions.csv", index=False)
    rel_df.to_csv(outdir / f"{dataset_name}_reliability_bins.csv", index=False)
    rc_df.to_csv(outdir / f"{dataset_name}_risk_coverage.csv", index=False)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate native predicted-IoU calibration and failure detection.")
    parser.add_argument("--csv", type=pathlib.Path, required=True)
    parser.add_argument("--calibration-csv", type=pathlib.Path, default=None)
    parser.add_argument("--group-map", type=pathlib.Path, default=None)
    parser.add_argument("--outdir", type=pathlib.Path, required=True)
    parser.add_argument("--failure-iou", type=float, default=0.70)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--protocol", type=str, default=None, help="Filter to a single prompt_protocol if CSV contains multiple.")
    parser.add_argument("--allow-group-overlap", action="store_true", help="Do not exclude overlapping group_ids in calibration-csv mode.")
    args = parser.parse_args()

    res = analyze_csv(
        eval_csv=args.csv,
        outdir=args.outdir,
        calibration_csv=args.calibration_csv,
        group_map=args.group_map,
        failure_iou=args.failure_iou,
        test_size=args.test_size,
        seed=args.seed,
        protocol=args.protocol,
        allow_group_overlap=args.allow_group_overlap,
    )
    print(pd.Series(res).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
