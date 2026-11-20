"""Produce every table and data figure of the paper from saved per-case results.

Inputs (all saved runs, no model calls):
  HC18 test, Ramanujan head circumference:  work/corr_ablation_ramanujan/sonobase_HC18_test_corr_ablation.csv
  EchoNet-Dynamic, 1,177 never-seen videos:  work/echonet_validation/sonobase_ECHONET_external_corr_ablation.csv
Outputs: results/paper/tables/*.csv and results/paper/figures/*.png
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.run_experiments import load_gt_objects_sa1b  # noqa: E402
from tools.run_hc18_ramanujan import head_circumference_ramanujan_mm  # noqa: E402

WORK = paths.WORK
OUT = ROOT / "results" / "paper"
B = 10000
SEED = 20261120
MAIN_PROMPTS = ("point_uniform", "box_exact")
ALL_PROMPTS = ("point_center", "point_uniform", "box_exact", "box_jitter10")
PROMPT_NAME = {"point_center": "Centre click", "point_uniform": "Random click", "box_exact": "Exact box", "box_jitter10": "Shifted box"}
SIGNALS = [  # key, label, origin
    ("native", "Model confidence (predicted IoU)", "SonoBase output"),
    ("stability", "Logit stability", "SAM stability score"),
    ("entropy", "Boundary entropy", "Standard pixel uncertainty"),
    ("agreement", "Three-candidate agreement", "This study"),
    ("range", "Measurement range", "This study"),
    ("value", "Measurement value alone", "Size baseline"),
    ("scale", "(1 - confidence) x measurement", "Size baseline"),
]
REGIMES = [("ideal_upstream", "Ideal click, no memory"), ("ideal_mask_input", "Ideal click, with memory"),
           ("noisy_human_upstream", "Noisy click, no memory"), ("noisy_human_mask_input", "Noisy click, with memory")]


# ---------------------------------------------------------------- unit tables
def hc18_units(model: str = "sonobase") -> tuple[pd.DataFrame, pd.DataFrame]:
    meta = pd.read_csv(WORK / "metadata" / "hc18_metadata.csv")
    raw = pd.read_csv(WORK / "corr_ablation_ramanujan" / f"{model}_HC18_test_corr_ablation.csv").merge(meta[["sample_id", "pixel_spacing_mm", "gt_hc_mm"]], on="sample_id")
    floors = {}
    for sid in raw.sample_id.unique():
        m = next(o for o in load_gt_objects_sa1b(WORK / "SaUS" / "HC18" / "gt" / f"{sid}.json") if int(o["obj_id"]) == 0)["mask"] > 0
        r = meta.set_index("sample_id").loc[sid]
        floors[sid] = abs(head_circumference_ramanujan_mm(m, r.pixel_spacing_mm) - r.gt_hc_mm)
    raw["floor"] = raw.sample_id.map(floors)
    raw["cluster"] = raw.patient_id
    raw["error"] = raw.hc_abs_err_mm
    for k in (1, 2, 3):
        raw[f"error_c{k}"] = raw[f"hc_abs_err_c{k}"]
    u = raw[raw.corr_regime == "noisy_human_mask_input"].copy()
    u["native"] = -u.model_predicted_iou
    u["stability"] = -u.logit_stability_d1
    u["entropy"] = u.pred_entropy_fg_band
    u["agreement"] = -u.multimask_consensus_iou
    u["range"] = u.logit_hc_span
    u["value"] = u.pred_hc_mm
    u["scale"] = (1 - u.model_predicted_iou).clip(lower=0) * u.pred_hc_mm
    u["ai"] = u.pred_hc_mm
    u["reference"] = u.gt_hc_mm
    u["min_iou"] = u.iou
    return u.reset_index(drop=True), raw


def ef(ed, es):
    """Ejection fraction in %, limited to the physically possible range 0-100.

    A collapsed outline (near-zero end-diastolic volume) or swapped phases can give values far outside
    0-100%; those are failed measurements, so they are clipped to the nearest bound rather than allowed to
    produce errors of thousands of EF points.
    """
    return (100.0 * (ed - es) / ed).clip(0.0, 100.0)


def echonet_units(model: str = "sonobase") -> tuple[pd.DataFrame, pd.DataFrame]:
    f = pd.read_csv(WORK / "echonet_validation" / f"{model}_ECHONET_external_corr_ablation.csv")
    ed = f[f.phase == "ED"].set_index(["video", "prompt_protocol", "corr_regime"])
    es = f[f.phase == "ES"].set_index(["video", "prompt_protocol", "corr_regime"])
    j = ed.join(es, lsuffix="_ed", rsuffix="_es", how="inner")
    v = pd.DataFrame(index=j.index)
    v["reference"] = j.ef_official_ed
    v["ai"] = ef(j.pred_vol_px_ed, j.pred_vol_px_es)
    v["error"] = (v.ai - v.reference).abs()
    v["floor"] = (ef(j.ref_vol_px_ed, j.ref_vol_px_es) - v.reference).abs()
    for k in (1, 2, 3):
        v[f"error_c{k}"] = (ef(j[f"vol_px_c{k}_ed"], j[f"vol_px_c{k}_es"]) - v.reference).abs()
        v[f"iou_c{k}"] = (j[f"iou_c{k}_ed"] + j[f"iou_c{k}_es"]) / 2
    v["iou"] = (j.iou_ed + j.iou_es) / 2
    v["min_iou"] = np.minimum(j.iou_ed, j.iou_es)
    v["model_predicted_iou"] = (j.model_predicted_iou_ed + j.model_predicted_iou_es) / 2
    v["native"] = -v.model_predicted_iou
    v["stability"] = -(j.logit_stability_d1_ed + j.logit_stability_d1_es) / 2
    v["entropy"] = (j.pred_entropy_fg_band_ed + j.pred_entropy_fg_band_es) / 2
    v["agreement"] = -(j.multimask_consensus_iou_ed + j.multimask_consensus_iou_es) / 2
    v["range"] = (ef(j.logit_vol_neg_px_ed, j.logit_vol_pos_px_es) - ef(j.logit_vol_pos_px_ed, j.logit_vol_neg_px_es)).abs()
    v["value"] = -v.ai
    v["scale"] = 100.0 * (j.pred_vol_px_es / j.pred_vol_px_ed) * ((1 - j.model_predicted_iou_ed).clip(lower=0) + (1 - j.model_predicted_iou_es).clip(lower=0))
    v = v.reset_index()
    v["cluster"] = v.video
    v["official_split"] = v.video.map(f.drop_duplicates("video").set_index("video").official_split)
    units = v[v.corr_regime == "noisy_human_mask_input"].reset_index(drop=True)
    return units, v


# ---------------------------------------------------------------- statistics
def expected_cumsum(risk, err):
    """Cumulative error when scans are accepted from lowest to highest risk, averaged over every ordering of tied scans.

    Model confidence is computed in bfloat16, so it takes few distinct values (15 on HC18); without this, results for
    that signal would depend on the arbitrary row order inside tied groups.
    """
    order = np.argsort(risk, kind="mergesort")
    r, e = np.asarray(risk)[order], np.asarray(err, float)[order]
    block = np.concatenate([[0], np.cumsum(r[1:] != r[:-1])])
    sums = np.bincount(block, weights=e)
    sizes = np.bincount(block)
    before = np.concatenate([[0.0], np.cumsum(sums)[:-1]])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    position = np.arange(len(e)) - starts[block] + 1
    return before[block] + (sums / sizes)[block] * position


def aurc(risk, err):
    return float((expected_cumsum(risk, err) / np.arange(1, len(err) + 1)).mean())


def rc_curve(risk, err):
    return np.arange(1, len(err) + 1) / len(err), expected_cumsum(risk, err) / np.arange(1, len(err) + 1)


class Boot:
    """Cluster bootstrap with fixed resamples, shared by all statistics on one table (paired comparisons)."""

    def __init__(self, clusters: np.ndarray, n: int, seed: int):
        codes, idx = np.unique(clusters, return_inverse=True)
        members = [np.flatnonzero(idx == c) for c in range(len(codes))]
        rng = np.random.default_rng(seed)
        self.samples = [np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]) for _ in range(n)]

    def ci(self, fn):
        vals = np.array([fn(s) for s in self.samples])
        return np.percentile(vals, [2.5, 97.5])


def review_error(risk, err, err_c3, budget=0.20):
    """Mean error after correcting the highest-risk share of scans; ties at the cut are shared out in expectation."""
    gain = np.asarray(err, float) - np.asarray(err_c3, float)
    k = int(round(budget * len(err)))
    saved = expected_cumsum(-np.asarray(risk), gain)[k - 1] if k > 0 else 0.0
    return float((np.sum(err) - saved) / len(err))


# ---------------------------------------------------------------- tables
def table_errors(datasets):
    rows = []
    for name, u, unit in datasets:
        for p in ALL_PROMPTS:
            g = u[u.prompt_protocol == p].dropna(subset=["error"]).reset_index(drop=True)
            bt = Boot(g.cluster.to_numpy(), B, SEED)
            e, fl = g.error.to_numpy(), g.floor.to_numpy()
            lo, hi = bt.ci(lambda s: e[s].mean())
            rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "n": len(g), "unit": unit, "mae": e.mean(), "mae_lo": lo, "mae_hi": hi,
                         "median": float(np.median(e)), "signed_bias": float((g.ai - g.reference).mean()),
                         "floor_mae": float(np.nanmean(fl)), "floor_median": float(np.nanmedian(fl)),
                         "pct_overlap_below_0_5": float(100 * (g.min_iou < 0.5).mean())})
    return pd.DataFrame(rows)


EF_CUTOFFS = [  # reduced EF as defined by each guideline
    ("ESC 2021: reduced if EF <= 40%", lambda x: x <= 40.0),
    ("ESC 2026: reduced if EF < 50%", lambda x: x < 50.0),
]


def table_ef_category(units):
    """Share of videos where AI and official EF fall on different sides of a guideline cut-off (secondary)."""
    rows = []
    for p in ALL_PROMPTS:
        g = units[units.prompt_protocol == p].dropna(subset=["ai", "reference"])
        for label, reduced in EF_CUTOFFS:
            rows.append({"prompt": PROMPT_NAME[p], "cutoff": label, "n": len(g),
                         "pct_disagree": float(100 * (reduced(g.ai) != reduced(g.reference)).mean()),
                         "pct_official_reduced": float(100 * reduced(g.reference).mean())})
    return pd.DataFrame(rows)


def table_overlap_only():
    """Table 8: confidence vs actual overlap on the saved test-set runs (no official measurements on CAMUS, BUS-BRA, FUGC)."""
    rows = []
    for m in ("sonobase", "medsam2", "sam2_no_ft"):
        for ds in ("CAMUS", "BUS-BRA", "FUGC", "HC18"):
            d = pd.read_csv(WORK / "runs" / f"{m}_{ds}_test.csv",
                            usecols=lambda c: c in ("prompt_protocol", "iou", "model_predicted_iou", "patient_id"))
            for p in ("point_uniform", "box_exact"):
                g = d[d.prompt_protocol == p].dropna(subset=["iou", "model_predicted_iou"])
                rows.append((m, ds, p, len(g), g.patient_id.nunique(), round(g.iou.mean(), 3), round(g.model_predicted_iou.mean(), 3),
                             round(spearmanr(g.model_predicted_iou, g.iou).correlation, 3)))
    return pd.DataFrame(rows, columns=["model", "dataset", "prompt", "n", "patients", "mean_iou", "mean_conf", "rho_conf_iou"])


def table_signals(datasets, prompts):
    rows = []
    for name, u, _ in datasets:
        for p in prompts:
            g = u[u.prompt_protocol == p].dropna(subset=["error", "error_c3"] + [k for k, _, _ in SIGNALS]).reset_index(drop=True)
            e = g.error.to_numpy()
            bt = Boot(g.cluster.to_numpy(), B, SEED + 1)
            risks = {k: g[k].to_numpy() for k, _, _ in SIGNALS}
            oracle = aurc(e, e)
            for k, label, origin in SIGNALS:
                r = risks[k]
                gain = e.mean() - aurc(r, e)
                lo, hi = bt.ci(lambda s, r=r: e[s].mean() - aurc(r[s], e[s]))
                row = {"dataset": name, "prompt": PROMPT_NAME[p], "signal": label, "origin": origin, "n": len(g),
                       "spearman": float(spearmanr(r, e).correlation), "gain_vs_random": gain, "gain_lo": lo, "gain_hi": hi,
                       "share_of_oracle_gain_pct": float(100 * gain / (e.mean() - oracle))}
                for ref in ("native", "scale"):
                    if k == ref:
                        row[f"vs_{ref}"] = "-"
                        continue
                    rr = risks[ref]
                    d_lo, d_hi = bt.ci(lambda s, r=r, rr=rr: aurc(rr[s], e[s]) - aurc(r[s], e[s]))
                    row[f"vs_{ref}"] = "better" if d_lo > 0 else ("worse" if d_hi < 0 else "no clear difference")
                    row[f"vs_{ref}_diff"] = aurc(rr, e) - aurc(r, e)
                    row[f"vs_{ref}_lo"], row[f"vs_{ref}_hi"] = d_lo, d_hi
                rows.append(row)
    return pd.DataFrame(rows)


def table_review(datasets):
    rows = []
    for name, u, _ in datasets:
        for p in MAIN_PROMPTS:
            g = u[u.prompt_protocol == p].dropna(subset=["error", "error_c3"] + [k for k, _, _ in SIGNALS]).reset_index(drop=True)
            e, c3 = g.error.to_numpy(), g.error_c3.to_numpy()
            bt = Boot(g.cluster.to_numpy(), B, SEED + 2)
            rand = lambda s: float(0.2 * c3[s].mean() + 0.8 * e[s].mean())  # noqa: E731
            rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "policy": "No review", "remaining_error": float(e.mean())})
            rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "policy": "Random 20%", "remaining_error": rand(np.arange(len(e)))})
            for k, label, _ in SIGNALS:
                r = g[k].to_numpy()
                val = review_error(r, e, c3)
                lo, hi = bt.ci(lambda s, r=r: rand(s) - review_error(r[s], e[s], c3[s]))
                rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "policy": label, "remaining_error": val,
                             "better_than_random_by": rand(np.arange(len(e))) - val, "ci_lo": lo, "ci_hi": hi})
            rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "policy": "Perfect selection", "remaining_error": review_error(e - c3, e, c3)})
    return pd.DataFrame(rows)


def table_correction(datasets_raw):
    rows = []
    for name, raw in datasets_raw:
        for p in MAIN_PROMPTS:
            for reg, label in REGIMES:
                g = raw[(raw.prompt_protocol == p) & (raw.corr_regime == reg)].dropna(subset=["iou", "iou_c1", "error", "error_c3"]).reset_index(drop=True)
                d1 = (g.iou_c1 - g.iou).to_numpy()
                bt = Boot(g.cluster.to_numpy(), 2000, SEED + 3)
                lo, hi = bt.ci(lambda s: d1[s].mean())
                rows.append({"dataset": name, "prompt": PROMPT_NAME[p], "correction": label, "n": len(g),
                             "mean_overlap_change_after_1_click": float(d1.mean()), "ci_lo": lo, "ci_hi": hi,
                             "pct_worse_after_1_click": float(100 * (d1 < 0).mean()),
                             "error_before": float(g.error.mean()), "error_after_3_clicks": float(g.error_c3.mean())})
    return pd.DataFrame(rows)


def table_mechanism(datasets):
    rows = []
    for name, u, _ in datasets:
        for p in MAIN_PROMPTS:
            g = u[u.prompt_protocol == p].dropna(subset=["error", "iou", "model_predicted_iou"])
            rows.append({"dataset": name, "prompt": PROMPT_NAME[p],
                         "rho_confidence_vs_overlap": float(spearmanr(g.model_predicted_iou, g.iou).correlation),
                         "rho_overlap_vs_measurement_error": float(spearmanr(-g.iou, g.error).correlation),
                         "rho_confidence_vs_measurement_error": float(spearmanr(-g.model_predicted_iou, g.error).correlation)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
COLORS = {"native": "#D55E00", "agreement": "#0072B2", "range": "#009E73", "scale": "#E69F00"}  # Okabe-Ito, colour-blind safe
STYLES = {"native": "-", "agreement": (0, (5, 2)), "range": (0, (6, 2, 1.5, 2)), "scale": (0, (1.5, 1.5))}


def fig_risk_coverage(datasets, path):
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 6.4))
    letters = iter("abcd")
    for row, (name, u, unit) in enumerate(datasets):
        for col, p in enumerate(MAIN_PROMPTS):
            ax = axes[row, col]
            g = u[u.prompt_protocol == p].dropna(subset=["error"] + [k for k, _, _ in SIGNALS]).reset_index(drop=True)
            e = g.error.to_numpy()
            for k, label in [("native", "Model confidence"), ("agreement", "Three-candidate agreement"), ("range", "Measurement range"), ("scale", "(1 - confidence) x measurement")]:
                x, y = rc_curve(g[k].to_numpy(), e)
                ax.plot(x * 100, y, color=COLORS[k], ls=STYLES[k], lw=1.4, label=label)
            x, y = rc_curve(e, e)
            ax.plot(x * 100, y, color="#000000", lw=0.9, ls=(0, (8, 3)), label="Perfect ordering")
            ax.axhline(e.mean(), color="#777777", lw=1.0, ls=(0, (1, 2.5)), label="Random ordering")
            ax.set_xlim(5, 100)
            ax.set_ylim(0, e.mean() * 1.45)
            ax.set_xlabel("Scans accepted without review (%)", fontsize=8)
            ax.set_ylabel(f"Mean error of accepted scans ({unit})", fontsize=8)
            ax.tick_params(labelsize=7.5)
            ax.set_title(f"({next(letters)}) {name}, {PROMPT_NAME[p].lower()}", fontweight="bold", fontsize=8.5)
            ax.grid(alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=3.2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_mechanism(datasets, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    letters = iter("abcd")
    for row, (name, u, unit) in enumerate(datasets):
        g = u[u.prompt_protocol == "box_exact"].dropna(subset=["error", "iou"])
        ax = axes[row, 0]
        ax.scatter(g.model_predicted_iou, g.iou, s=8, alpha=0.4, color="#2166ac")
        rho = spearmanr(g.model_predicted_iou, g.iou).correlation
        ax.set_xlabel("Model confidence (predicted IoU)")
        ax.set_ylabel("Actual overlap with reference (IoU)")
        ax.set_title(f"({next(letters)}) {name}: confidence vs overlap (rho = {rho:.2f})", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax = axes[row, 1]
        ax.scatter(g.iou, g.error, s=8, alpha=0.4, color="#b2182b")
        rho = spearmanr(-g.iou, g.error).correlation
        ax.set_xlabel("Actual overlap with reference (IoU)")
        ax.set_ylabel(f"Measurement error ({unit})")
        ax.set_title(f"({next(letters)}) {name}: lower overlap vs larger error (rho = {rho:.2f})", fontweight="bold", fontsize=10.5)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_design(path):
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#333333", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.2)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333333"))

    box(0.1, 2.6, 1.7, 1.2, "Ultrasound image\n+ prompt\n(click or box)", "#f0f0f0")
    box(2.3, 2.6, 1.8, 1.2, "SonoBase\n(frozen)", "#dceaf7")
    box(4.6, 2.6, 2.0, 1.2, "Level 1\nOutline\n(on/off pixel map)", "#e5f5e0")
    box(7.1, 2.6, 2.1, 1.2, "Level 2\nMeasurement\nHC (mm) / LV volume", "#e5f5e0")
    box(9.7, 2.6, 2.1, 1.2, "Level 3\nDerived value\nEF = (EDV - ESV) / EDV", "#e5f5e0")
    for a, b in [(1.8, 2.3), (4.1, 4.6), (6.6, 7.1), (9.2, 9.7)]:
        arrow(a, 3.2, b, 3.2)
    box(2.0, 0.4, 2.9, 1.4, "Zero-cost warning signals\nconfidence, stability, entropy,\nthree-candidate agreement,\nmeasurement range, size baselines", "#fde0dd")
    arrow(3.2, 2.6, 3.2, 1.8)
    box(7.6, 0.4, 4.2, 1.4, "Official reference values\nHC18: head circumference per image\nEchoNet-Dynamic: EF per video\nFloor = official vs expert outline", "#fff7bc")
    arrow(8.15, 1.8, 8.15, 2.6)
    arrow(10.75, 1.8, 10.75, 2.6)
    ax.annotate("", xy=(4.95, 1.35), xytext=(7.55, 1.35), arrowprops=dict(arrowstyle="<->", lw=1.4, color="#333333"))
    ax.text(6.25, 0.85, "Do the signals rank\nthe largest errors first?", ha="center", va="center", fontsize=9.2, style="italic")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


MODELS = {"sonobase": "SonoBase", "medsam2": "MedSAM2", "sam2_no_ft": "SAM 2.1"}


def other_model(model: str) -> None:
    hc, _ = hc18_units(model)
    en, _ = echonet_units(model)
    datasets = [("HC18", hc, "mm"), ("EchoNet-Dynamic", en, "EF points")]
    for name, df in {"errors": table_errors(datasets), "signals_all_prompts": table_signals(datasets, ALL_PROMPTS),
                     "review": table_review(datasets), "mechanism": table_mechanism(datasets)}.items():
        df.to_csv(OUT / "tables" / f"{name}_{model}.csv", index=False)
        print(f"== {name} ({model})")
        print(df.round(3).to_string(index=False))


def cross_model() -> pd.DataFrame:
    rows = []
    outline = ["Model confidence (predicted IoU)", "Logit stability", "Boundary entropy", "Three-candidate agreement"]
    for model, label in MODELS.items():
        sfx = "" if model == "sonobase" else f"_{model}"
        err = pd.read_csv(OUT / "tables" / f"errors{sfx}.csv")
        sig = pd.read_csv(OUT / "tables" / f"signals_all_prompts{sfx}.csv")
        mech = pd.read_csv(OUT / "tables" / f"mechanism{sfx}.csv")
        for ds in ("HC18", "EchoNet-Dynamic"):
            for pr in ("Random click", "Exact box"):
                e = err[(err.dataset == ds) & (err.prompt == pr)].iloc[0]
                s = sig[(sig.dataset == ds) & (sig.prompt == pr)].set_index("signal")
                m = mech[(mech.dataset == ds) & (mech.prompt == pr)].iloc[0]
                conf = s.loc["Model confidence (predicted IoU)"]
                rng = s.loc["Measurement range"]
                rows.append({"model": label, "dataset": ds, "prompt": pr, "mean_error": e.mae, "error_lo": e.mae_lo, "error_hi": e.mae_hi,
                             "floor_mae": e.floor_mae, "pct_overlap_below_0_5": e.pct_overlap_below_0_5,
                             "confidence_gain": conf.gain_vs_random, "confidence_gain_lo": conf.gain_lo, "confidence_gain_hi": conf.gain_hi,
                             "best_outline_share": s.loc[outline].share_of_oracle_gain_pct.max(),
                             "range_share": rng.share_of_oracle_gain_pct, "range_vs_size_baseline": rng.vs_scale,
                             "scale_share": s.loc["(1 - confidence) x measurement"].share_of_oracle_gain_pct,
                             "rho_conf_overlap": m.rho_confidence_vs_overlap, "rho_overlap_error": m.rho_overlap_vs_measurement_error})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "tables" / "cross_model.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


def main() -> int:
    if "--model" in sys.argv:
        other_model(sys.argv[sys.argv.index("--model") + 1])
        return 0
    if "--cross-model" in sys.argv:
        cross_model()
        return 0
    figures_only = "--figures-only" in sys.argv
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    if "--overlap-only" in sys.argv:  # Table 8 (saved test-set runs of all three models)
        df = table_overlap_only()
        df.to_csv(OUT / "tables" / "overlap_only_datasets.csv", index=False)
        print(df.to_string(index=False))
        return 0
    if "--ef-category" in sys.argv:  # fast path: no bootstrap
        df = table_ef_category(echonet_units()[0])
        df.to_csv(OUT / "tables" / "ef_category.csv", index=False)
        print(df.round(2).to_string(index=False))
        return 0
    hc, hc_raw = hc18_units()
    en, en_raw = echonet_units()
    datasets = [("HC18", hc, "mm"), ("EchoNet-Dynamic", en, "EF points")]
    if figures_only:
        fig_design(OUT / "figures" / "fig1_study_design.png")
        fig_risk_coverage(datasets, OUT / "figures" / "fig4_risk_coverage.png")
        fig_mechanism(datasets, OUT / "figures" / "fig5_mechanism.png")
        return 0
    t = {
        "errors": table_errors(datasets),
        "signals_main": table_signals(datasets, MAIN_PROMPTS),
        "signals_all_prompts": table_signals(datasets, ALL_PROMPTS),
        "review": table_review(datasets),
        "correction": table_correction([("HC18", hc_raw), ("EchoNet-Dynamic", en_raw)]),
        "mechanism": table_mechanism(datasets),
        "ef_category": table_ef_category(en),
    }
    for k, df in t.items():
        df.to_csv(OUT / "tables" / f"{k}.csv", index=False)
    counts = {"hc18_images": int(hc.sample_id.nunique()), "hc18_patient_groups": int(hc.cluster.nunique()),
              "echonet_videos": int(en.video.nunique()), "echonet_official_split": en.drop_duplicates("video").official_split.value_counts().to_dict()}
    (OUT / "tables" / "counts.json").write_text(json.dumps(counts, indent=1))
    fig_design(OUT / "figures" / "fig1_study_design.png")
    fig_risk_coverage(datasets, OUT / "figures" / "fig4_risk_coverage.png")
    fig_mechanism(datasets, OUT / "figures" / "fig5_mechanism.png")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        for k, df in t.items():
            print(f"== {k}")
            print(df.round(3).to_string(index=False))
    print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
