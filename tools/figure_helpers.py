"""Shared helpers for regenerating paper figures from the frozen SonoBase checkpoint.

`Runner.initial` reproduces the first prediction of the saved runs (same prompts and seeds), so
figures can be checked against saved overlap values before they are drawn.
"""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import pathlib

import cv2
import numpy as np
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from tools.model_loader import MODEL_SPECS, autocast_context, ensure_sonobase_path, load_sam2_predictor
from tools.run_experiments import deterministic_seed, load_gt_objects_sa1b

BASE = paths.BASE
WORK = BASE / "work"
GREEN, CYAN, YELLOW = "#00e676", "#00e5ff", "#ffd54f"


class Runner:
    def __init__(self, device: str = "cuda"):
        ensure_sonobase_path(BASE / "sonobase")
        from nemo_cv.components.analysis.prompts import initial_box_from_gt, initial_point_from_gt
        self.box_fn, self.point_fn = initial_box_from_gt, initial_point_from_gt
        self.device = device
        self.pred, _ = load_sam2_predictor("sonobase", BASE / "sonobase", BASE / "checkpoints" / MODEL_SPECS["sonobase"]["ckpt_filename"], device=device)
        self.last = None

    def initial(self, image, reference, protocol, seed_key):
        rng = np.random.default_rng(deterministic_seed(*seed_key, protocol))
        with torch.inference_mode(), autocast_context(device=self.device, dtype="bfloat16"):
            self.pred.set_image(image)
            if protocol == "box_exact":
                box = self.box_fn(reference)
                masks, scores, low = self.pred.predict(box=box, multimask_output=True)
                prompt = ("box", box)
            else:
                pt, lbl = self.point_fn(reference, method="uniform", rng=rng)
                masks, scores, low = self.pred.predict(point_coords=np.asarray([pt], np.float32), point_labels=np.asarray([lbl], np.int32), multimask_output=True)
                prompt = ("point", (pt, lbl))
        best = int(np.argmax(scores))
        self.last = (masks, scores, low)
        return masks[best] > 0, float(scores[best]), low[best], prompt


def saus_case(dataset: str, sample_id: str, obj_id: int):
    image = np.array(Image.open(WORK / "SaUS" / dataset / "images" / f"{sample_id}.jpg").convert("RGB"))
    objs = load_gt_objects_sa1b(WORK / "SaUS" / dataset / "gt" / f"{sample_id}.json")
    return image, next(o for o in objs if int(o["obj_id"]) == int(obj_id))["mask"] > 0


def contour(ax, mask, color, ls="-", lw=1.8):
    cs, _ = cv2.findContours(np.asarray(mask).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cs:
        if len(c) >= 3:
            p = c.reshape(-1, 2)
            ax.plot(np.append(p[:, 0], p[0, 0]), np.append(p[:, 1], p[0, 1]), color=color, ls=ls, lw=lw)


def crop_box(masks, shape, margin=0.35, min_size=120):
    ys, xs = np.nonzero(np.logical_or.reduce(masks))
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = max(y1 - y0, min_size), max(x1 - x0, min_size)
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    hh, hw = h * (0.5 + margin), w * (0.5 + margin)
    return max(0, int(cy - hh)), min(shape[0], int(cy + hh)), max(0, int(cx - hw)), min(shape[1], int(cx + hw))


def draw_prompt(ax, prompt):
    if prompt[0] == "box":
        x0, y0, x1, y1 = prompt[1]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=YELLOW, lw=1.2))
    else:
        pt = prompt[1][0]
        ax.scatter([pt[0]], [pt[1]], marker="*", s=140, c=YELLOW, edgecolors="black", linewidths=0.6, zorder=5)
