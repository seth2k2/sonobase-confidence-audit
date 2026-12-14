"""Paper Figures 2 and 3: how the signals are computed, and HC18 example cases (regenerated, checked against saved runs).

Run from the project root:  python -m tools.make_paper_examples
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import pathlib

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tools.figure_helpers import CYAN, GREEN, YELLOW, Runner, contour, crop_box, draw_prompt, saus_case
from tools.run_hc18_ramanujan import head_circumference_ramanujan_mm
from tools.uncertainty_signals import compute_iou

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = paths.WORK
OUT = ROOT / "results" / "paper" / "figures"


def check(name, fresh, saved, tol=1e-3):
    if abs(float(fresh) - float(saved)) > tol:
        raise RuntimeError(f"{name}: regenerated {fresh:.5f} vs saved {saved:.5f}")
    print(f"ok  {name}: {fresh:.4f} (saved {saved:.4f})")


def fig_signals(run, hc):
    d = hc[(hc.prompt_protocol == "point_uniform") & (hc.corr_regime == "noisy_human_mask_input") & (hc.iou > 0.9)].dropna(subset=["logit_hc_span"])
    row = d.iloc[(d.logit_hc_span - d.logit_hc_span.quantile(0.75)).abs().argsort().iloc[0]]
    sid, spacing = str(row.sample_id), float(row.pixel_spacing_mm)
    image, ref = saus_case("HC18", sid, 0)
    pred, conf, low, prompt = run.initial(image, ref, "point_uniform", ("HC18", sid, 0))
    masks, scores, _ = run.last
    check(f"Fig 2 overlap {sid}", compute_iou(pred, ref), row.iou)
    h, w = ref.shape
    score = cv2.resize(np.asarray(low, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    hcs = {c: head_circumference_ramanujan_mm(score > c, spacing) for c in (-1.0, 0.0, 1.0)}
    check(f"Fig 2 measurement range {sid}", abs(hcs[-1.0] - hcs[1.0]), row.logit_hc_span, tol=0.05)
    y0, y1, x0, x1 = crop_box([ref, pred], ref.shape, margin=0.12)
    fig, axes = plt.subplots(2, 2, figsize=(7.7, 6.3))
    axes = axes.ravel()
    gray = image[..., 0]

    def base(ax, title):
        ax.imshow(gray, cmap="gray"); ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
        ax.set_title(title, fontsize=8.5, fontweight="bold")

    ax = axes[0]
    im = ax.imshow(np.clip(score, -12, 12), cmap="RdBu_r", vmin=-12, vmax=12)
    draw_prompt(ax, prompt)
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
    ax.set_title("(a) Pixel score (logit) after one click\nred = inside, blue = outside", fontsize=8.5, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=7.5)
    ax = axes[1]; base(ax, "(b) Three candidate outlines\nand their confidence scores")
    order = np.argsort(-scores)
    for k, (i, col, ls) in enumerate(zip(order, ["#00e5ff", "#ff9100", "#e040fb"], ["-", "--", ":"])):
        cs, _ = cv2.findContours((masks[i] > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for j, c in enumerate(c for c in cs if len(c) >= 3):
            p = c.reshape(-1, 2)
            ax.plot(np.append(p[:, 0], p[0, 0]), np.append(p[:, 1], p[0, 1]), color=col, ls=ls, lw=1.5 - 0.3 * k,
                    label=f"candidate {k + 1}: {scores[i]:.2f}" + (" (used)" if k == 0 else "") if j == 0 else None)
    ax.legend(loc="lower center", fontsize=7.5, framealpha=0.85)
    ax = axes[2]; base(ax, "(c) Outline used (score > 0)\nvs reference")
    contour(ax, score > 0, CYAN, "--", 1.4)
    contour(ax, ref, GREEN, "-", 1.1)
    ax.text(0.02, 0.03, f"AI HC {hcs[0.0]:.1f} mm\nofficial HC {row.gt_hc_mm:.1f} mm\nconfidence {conf:.2f}", transform=ax.transAxes, color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.6))
    ax = axes[3]; base(ax, "(d) Measurement range: outlines at\nscore > -1 and > +1")
    for c, col, ls in [(-1.0, YELLOW, "-"), (1.0, "#ff5252", "--")]:
        contour(ax, score > c, col, ls, 1.2)
    ax.text(0.02, 0.03, f"HC at > -1: {hcs[-1.0]:.1f} mm\nHC at > +1: {hcs[1.0]:.1f} mm\nrange = {abs(hcs[-1.0] - hcs[1.0]):.1f} mm", transform=ax.transAxes, color="white", fontsize=7.5, bbox=dict(facecolor="black", alpha=0.6))
    fig.tight_layout()
    fig.savefig(OUT / "fig2_signals.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return sid


def fig_examples(run, hc):
    """HC18 exact-box cases chosen by rule: smallest, median and largest head-circumference error."""
    hb = hc[(hc.prompt_protocol == "box_exact") & (hc.corr_regime == "noisy_human_mask_input")].dropna(subset=["hc_abs_err_mm"])
    hb = hb.sort_values(["hc_abs_err_mm", "sample_id"]).reset_index(drop=True)
    cases = [("Smallest error", hb.iloc[0]), ("Median error", hb.iloc[len(hb) // 2]), ("Largest error", hb.iloc[-1])]
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 2.7))
    used = []
    for ax, letter, (label, r) in zip(axes, "abc", cases):
        sid = str(r.sample_id)
        image, ref = saus_case("HC18", sid, 0)
        pred, conf, _, prompt = run.initial(image, ref, "box_exact", ("HC18", sid, 0))
        check(f"Fig 3 overlap {sid}", compute_iou(pred, ref), r.iou)
        check(f"Fig 3 confidence {sid}", conf, r.model_predicted_iou)
        check(f"Fig 3 AI HC {sid}", head_circumference_ramanujan_mm(pred, float(r.pixel_spacing_mm)), r.pred_hc_mm, tol=0.05)
        ax.imshow(image[..., 0], cmap="gray")
        contour(ax, ref, GREEN, "-", 1.0)
        contour(ax, pred, CYAN, "--", 1.0)
        draw_prompt(ax, prompt)
        ax.axis("off")
        ax.set_title(f"({letter}) {label}: {r.hc_abs_err_mm:.1f} mm\nofficial {r.gt_hc_mm:.1f}, AI {r.pred_hc_mm:.1f} mm\nconfidence {conf:.3f}",
                     fontsize=8, fontweight="bold")
        used.append((sid, round(float(r.hc_abs_err_mm), 2), round(conf, 4)))
    fig.tight_layout()
    fig.savefig(OUT / "fig3_examples.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return used


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(WORK / "metadata" / "hc18_metadata.csv")
    hc = pd.read_csv(WORK / "corr_ablation_ramanujan" / "sonobase_HC18_test_corr_ablation.csv").merge(meta[["sample_id", "pixel_spacing_mm", "gt_hc_mm"]], on="sample_id")
    run = Runner("cuda")
    print("Fig 2 case:", fig_signals(run, hc))
    print("Fig 3 cases:", fig_examples(run, hc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
