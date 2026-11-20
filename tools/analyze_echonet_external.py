"""Analyse the EchoNet-Dynamic external test exactly as locked in results/validation/echonet_external_plan.md."""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import argparse
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

SIGNALS = {
    # name: (column, sign) - risk = sign * value, so higher risk means "review first"
    "native_pred_iou": ("model_predicted_iou", -1.0),
    "multimask_consensus": ("multimask_consensus_iou", -1.0),
    "logit_stability": ("logit_stability_d1", -1.0),
    "boundary_entropy": ("pred_entropy_fg_band", 1.0),
    "logit_ef_range": ("logit_ef_range", 1.0),
}
PROTOCOLS = ("point_center", "point_uniform", "box_exact", "box_jitter10")


def ef(ed: pd.Series, es: pd.Series) -> pd.Series:
    return 100.0 * (ed - es) / ed


def per_video(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per video and prompt, built from the initial (pre-correction) outlines."""
    first = frames[frames.corr_regime == "noisy_human_mask_input"]
    ed = first[first.phase == "ED"].set_index(["video", "prompt_protocol"])
    es = first[first.phase == "ES"].set_index(["video", "prompt_protocol"])
    both = ed.join(es, lsuffix="_ed", rsuffix="_es", how="inner")
    out = pd.DataFrame(index=both.index)
    out["ef_official"] = both.ef_official_ed
    out["ef_ai"] = ef(both.pred_vol_px_ed, both.pred_vol_px_es)
    out["ef_ref_mask"] = ef(both.ref_vol_px_ed, both.ref_vol_px_es)
    out["ef_error"] = (out.ef_ai - out.ef_official).abs()
    out["floor"] = (out.ef_ref_mask - out.ef_official).abs()
    out["ef_c3"] = ef(both.vol_px_c3_ed, both.vol_px_c3_es)
    out["ef_error_c3"] = (out.ef_c3 - out.ef_official).abs()
    out["min_iou"] = np.minimum(both.iou_ed, both.iou_es)
    for col in ("model_predicted_iou", "multimask_consensus_iou", "logit_stability_d1", "pred_entropy_fg_band"):
        out[col] = (both[f"{col}_ed"] + both[f"{col}_es"]) / 2.0
    hi = ef(both.logit_vol_neg_px_ed, both.logit_vol_pos_px_es)
    lo = ef(both.logit_vol_pos_px_ed, both.logit_vol_neg_px_es)
    out["logit_ef_range"] = (hi - lo).abs()
    out["official_split"] = both.official_split_ed
    return out.reset_index()


def aurc(risk: np.ndarray, error: np.ndarray) -> float:
    """Area under the risk-coverage curve: mean error of the kept (least risky) videos, averaged over coverage."""
    order = np.argsort(risk, kind="mergesort")
    kept = np.cumsum(error[order]) / np.arange(1, len(error) + 1)
    return float(kept.mean())


def bootstrap(values, stat, n_boot, rng):
    n = len(values[0])
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        out[b] = stat(*(v[idx] for v in values))
    return np.percentile(out, [2.5, 97.5])


def review(g: pd.DataFrame, risk: np.ndarray, budget: float) -> float:
    k = int(round(budget * len(g)))
    chosen = np.zeros(len(g), bool)
    chosen[np.argsort(-risk, kind="mergesort")[:k]] = True
    return float(np.where(chosen, g.ef_error_c3, g.ef_error).mean())


def analyse(videos: pd.DataFrame, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    summary, signal_rows, review_rows = [], [], []
    for protocol in PROTOCOLS:
        g = videos[videos.prompt_protocol == protocol].dropna(subset=["ef_error", "ef_error_c3"]).reset_index(drop=True)
        err = g.ef_error.to_numpy()
        lo, hi = bootstrap([err], np.mean, n_boot, rng)
        summary.append({"prompt_protocol": protocol, "n_videos": len(g), "ef_mae": err.mean(), "ef_mae_ci_lo": lo, "ef_mae_ci_hi": hi,
                        "ef_median_abs": float(np.median(err)), "floor_median_abs": float(g.floor.median()), "floor_mae": float(g.floor.mean()),
                        "gross_failures": int((g.min_iou < 0.5).sum()),
                        "hfref_misclassified_pct": float(100 * ((g.ef_ai <= 40) != (g.ef_official <= 40)).mean())})
        gross = (g.min_iou < 0.5).to_numpy()
        random_aurc = float(err.mean())
        oracle_aurc = aurc(err, err)
        for name, (col, sign) in SIGNALS.items():
            risk = sign * g[col].to_numpy()
            ok = np.isfinite(risk)
            r, e = risk[ok], err[ok]
            a = aurc(r, e)
            d_lo, d_hi = bootstrap([r, e], lambda rr, ee: ee.mean() - aurc(rr, ee), n_boot, rng)
            signal_rows.append({
                "prompt_protocol": protocol, "signal": name, "n": int(ok.sum()),
                "spearman_risk_vs_ef_error": float(spearmanr(r, e).correlation),
                "aurc": a, "aurc_random": float(e.mean()), "aurc_oracle": float(aurc(e, e)),
                "aurc_gain_vs_random": float(e.mean() - a), "gain_ci_lo": d_lo, "gain_ci_hi": d_hi,
                "gross_auroc": float(roc_auc_score(gross[ok], r)) if 0 < gross[ok].sum() < ok.sum() else float("nan"),
            })
            review_rows.append({"prompt_protocol": protocol, "policy": name, "ef_mae_after_review": review(g.loc[ok].reset_index(drop=True), r, 0.20)})
        review_rows.append({"prompt_protocol": protocol, "policy": "random_expected", "ef_mae_after_review": float(0.2 * g.ef_error_c3.mean() + 0.8 * err.mean())})
        review_rows.append({"prompt_protocol": protocol, "policy": "oracle_gain", "ef_mae_after_review": review(g, (g.ef_error - g.ef_error_c3).to_numpy(), 0.20)})
        review_rows.append({"prompt_protocol": protocol, "policy": "no_review", "ef_mae_after_review": float(err.mean())})
        _ = (random_aurc, oracle_aurc)
    return pd.DataFrame(summary), pd.DataFrame(signal_rows), pd.DataFrame(review_rows)


def main() -> int:
    base = paths.BASE / "work" / "echonet_validation"
    root = pathlib.Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=pathlib.Path, default=base / "sonobase_ECHONET_external_corr_ablation.csv")
    parser.add_argument("--out-dir", type=pathlib.Path, default=root / "results" / "tables")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261119)
    args = parser.parse_args()
    frames = pd.read_csv(args.frames)
    videos = per_video(frames)
    summary, signal_table, review_table = analyse(videos, args.n_boot, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    videos.to_csv(args.out_dir / "echonet_per_video.csv", index=False)
    summary.to_csv(args.out_dir / "echonet_ef_summary.csv", index=False)
    signal_table.to_csv(args.out_dir / "echonet_signal_risk_coverage.csv", index=False)
    review_table.to_csv(args.out_dir / "echonet_review_rules.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary.round(3).to_string(index=False))
        print(signal_table.round(3).to_string(index=False))
        print(review_table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
