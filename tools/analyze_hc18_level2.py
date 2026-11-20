"""Level-2 analysis on HC18 test: head circumference (Ramanujan) against the official values.

Same metrics as the EchoNet analysis: error next to the reference floor, risk-coverage curves for each
signal against random ordering, gross-failure AUROC, and review rules at a 20% budget. Uncertainty
uses a patient-cluster bootstrap (several HC18 images come from the same pregnancy).
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.analyze_echonet_external import aurc, review  # noqa: E402
from tools.run_experiments import load_gt_objects_sa1b  # noqa: E402
from tools.run_hc18_ramanujan import head_circumference_ramanujan_mm  # noqa: E402

BASE = paths.BASE / "work"
SIGNALS = {
    "native_pred_iou": ("model_predicted_iou", -1.0),
    "multimask_consensus": ("multimask_consensus_iou", -1.0),
    "logit_stability": ("logit_stability_d1", -1.0),
    "boundary_entropy": ("pred_entropy_fg_band", 1.0),
    "logit_hc_range": ("logit_hc_span", 1.0),
}
PROTOCOLS = ("point_center", "point_uniform", "box_exact", "box_jitter10")


def floors(meta: pd.DataFrame) -> pd.Series:
    out = {}
    for row in meta.itertuples(index=False):
        objs = load_gt_objects_sa1b(BASE / "SaUS" / "HC18" / "gt" / f"{row.sample_id}.json")
        mask = next(o for o in objs if int(o["obj_id"]) == 0)["mask"] > 0
        hc = head_circumference_ramanujan_mm(mask, row.pixel_spacing_mm)
        out[row.sample_id] = abs(hc - row.gt_hc_mm) if hc is not None else np.nan
    return pd.Series(out, name="floor")


def cluster_boot(df: pd.DataFrame, stat, n_boot: int, rng) -> np.ndarray:
    groups = [g.index.to_numpy() for _, g in df.groupby("patient_id")]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        vals[b] = stat(df.loc[idx].reset_index(drop=True))
    return np.percentile(vals, [2.5, 97.5])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=pathlib.Path, default=BASE / "corr_ablation_ramanujan" / "sonobase_HC18_test_corr_ablation.csv")
    parser.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "results" / "tables")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    meta = pd.read_csv(BASE / "metadata" / "hc18_metadata.csv")
    d = pd.read_csv(args.frames)
    d = d[d.corr_regime == "noisy_human_mask_input"].merge(meta[["sample_id", "pixel_spacing_mm", "gt_hc_mm"]], on="sample_id")
    d = d.merge(floors(meta[meta.sample_id.isin(d.sample_id)]), left_on="sample_id", right_index=True)
    d = d.rename(columns={"hc_abs_err_mm": "error", "hc_abs_err_c3": "error_c3"})
    summary, signal_rows, review_rows = [], [], []
    for protocol in PROTOCOLS:
        g = d[d.prompt_protocol == protocol].dropna(subset=["error", "error_c3"]).reset_index(drop=True)
        err = g.error.to_numpy()
        lo, hi = cluster_boot(g, lambda x: x.error.mean(), args.n_boot, rng)
        summary.append({"prompt_protocol": protocol, "n_images": len(g), "n_patients": g.patient_id.nunique(), "hc_mae_mm": err.mean(),
                        "ci_lo": lo, "ci_hi": hi, "hc_median_abs_mm": float(np.median(err)),
                        "floor_median_abs_mm": float(g.floor.median()), "floor_mae_mm": float(g.floor.mean()), "gross_failures": int((g.iou < 0.5).sum())})
        gross = (g.iou < 0.5).to_numpy()
        for name, (col, sign) in SIGNALS.items():
            risk = sign * g[col].to_numpy()
            ok = np.isfinite(risk)
            sub = g.loc[ok].reset_index(drop=True)
            r = risk[ok]
            sub["_risk"] = r
            glo, ghi = cluster_boot(sub, lambda x: x.error.mean() - aurc(x._risk.to_numpy(), x.error.to_numpy()), args.n_boot, rng)
            signal_rows.append({"prompt_protocol": protocol, "signal": name, "n": int(ok.sum()),
                                "spearman_risk_vs_hc_error": float(spearmanr(r, sub.error).correlation),
                                "aurc": aurc(r, sub.error.to_numpy()), "aurc_random": float(sub.error.mean()), "aurc_oracle": aurc(sub.error.to_numpy(), sub.error.to_numpy()),
                                "aurc_gain_vs_random": float(sub.error.mean() - aurc(r, sub.error.to_numpy())), "gain_ci_lo": glo, "gain_ci_hi": ghi,
                                "gross_auroc": float(roc_auc_score(gross[ok], r)) if 0 < gross[ok].sum() < ok.sum() else float("nan")})
            review_rows.append({"prompt_protocol": protocol, "policy": name, "hc_mae_after_review_mm": review(sub.rename(columns={"error": "ef_error", "error_c3": "ef_error_c3"}), r, 0.20)})
        review_rows.append({"prompt_protocol": protocol, "policy": "random_expected", "hc_mae_after_review_mm": float(0.2 * g.error_c3.mean() + 0.8 * err.mean())})
        review_rows.append({"prompt_protocol": protocol, "policy": "oracle_gain", "hc_mae_after_review_mm": review(g.rename(columns={"error": "ef_error", "error_c3": "ef_error_c3"}), (g.error - g.error_c3).to_numpy(), 0.20)})
        review_rows.append({"prompt_protocol": protocol, "policy": "no_review", "hc_mae_after_review_mm": float(err.mean())})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(args.out_dir / "hc18_level2_per_image.csv", index=False)
    pd.DataFrame(summary).to_csv(args.out_dir / "hc18_level2_summary.csv", index=False)
    pd.DataFrame(signal_rows).to_csv(args.out_dir / "hc18_level2_signal_risk_coverage.csv", index=False)
    pd.DataFrame(review_rows).to_csv(args.out_dir / "hc18_level2_review_rules.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(pd.DataFrame(summary).round(3).to_string(index=False))
        print(pd.DataFrame(signal_rows).round(3).to_string(index=False))
        print(pd.DataFrame(review_rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
