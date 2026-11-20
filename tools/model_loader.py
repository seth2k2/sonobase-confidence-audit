"""Windows-native model loader for SonoBase, MedSAM2, and SAM2.1 checkpoints.

Builds each model from pinned AlfredQin/sonobase Hydra configs without requiring
`nemo_automodel` or the compiled `sam2._C` extension (max_hole_area=0, max_sprinkle_area=0).
"""

from __future__ import annotations

import logging
import os
import pathlib
import sys
from contextlib import nullcontext
from typing import Dict, Tuple

import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate as hydra_instantiate

logger = logging.getLogger(__name__)

MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "sonobase": {
        "experiment": "sonobase",
        "ckpt_filename": "sonobase_hiera_b_conv_s_conv_t.pt",
        "display_name": "SonoBase (TriBranch)",
    },
    "medsam2": {
        "experiment": "medsam2",
        "ckpt_filename": "MedSAM2_latest.pt",
        "display_name": "MedSAM2 (Hiera-T)",
    },
    "sam2_no_ft": {
        "experiment": "sam2_no_ft",
        "ckpt_filename": "sam2.1_hiera_base_plus.pt",
        "display_name": "SAM2.1 (Hiera-B+)",
    },
}


def ensure_sonobase_path(repo_dir: pathlib.Path) -> None:
    src_dir = str(repo_dir / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def load_sam2_predictor(
    model_key: str,
    repo_dir: pathlib.Path,
    ckpt_path: pathlib.Path,
    device: str = "cuda",
) -> Tuple[object, Dict[str, int]]:
    """Instantiate model from Hydra config, load checkpoint, and wrap in SAM2ImagePredictor.

    Returns:
        (predictor, load_stats) where load_stats reports n_params, n_missing, n_unexpected.
    """
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {list(MODEL_SPECS)}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ensure_sonobase_path(repo_dir)
    from nemo_cv.components.models.sam2.sam2_image_predictor import SAM2ImagePredictor

    # Provide dummy env vars required by scratch/default.yaml interpolations
    os.environ.setdefault("DATASET_DIR", str(repo_dir.parent / "work" / "SaUS"))
    os.environ.setdefault(
        "ANNOTATION_DIR", str(repo_dir.parent / "work" / "SaUS_Annotation" / "38_pt_8_bm_7_ext_v2")
    )

    config_dir = str((repo_dir / "src" / "configs" / "analysis").resolve())
    exp_name = MODEL_SPECS[model_key]["experiment"]

    overrides = [
        f"experiment={exp_name}",
        f"ckpt_path={ckpt_path.as_posix()}",
        "output_dir=unused",
        "run_name=unused",
    ]
    if model_key == "sonobase":
        # Avoid redundant DINOv3 downloads; checkpoint overwrites all weights
        overrides.extend([
            "model.image_encoder.trunk.branch1.pretrained=false",
            "model.image_encoder.trunk.branch2.pretrained=false",
        ])

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(config_dir=config_dir, version_base=None):
        cfg = compose(config_name="save_predictions", overrides=overrides)

    model = hydra_instantiate(cfg.model, _recursive_=True, _convert_="all")

    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        f"Loaded {model_key} from {ckpt_path.name} | params={n_params/1e6:.1f}M | "
        f"missing={len(missing)} unexpected={len(unexpected)}"
    )
    if missing:
        logger.warning(f"[{model_key}] Missing keys (first 10): {missing[:10]}")
    if unexpected:
        logger.warning(f"[{model_key}] Unexpected keys (first 10): {unexpected[:10]}")

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.eval()
    model.to(dev)

    predictor = SAM2ImagePredictor(
        model,
        mask_threshold=0.0,
        max_hole_area=0.0,
        max_sprinkle_area=0.0,
    )
    stats = {
        "n_params": int(n_params),
        "n_missing": len(missing),
        "n_unexpected": len(unexpected),
    }
    return predictor, stats


def autocast_context(device: str = "cuda", dtype: str = "bfloat16"):
    if device == "cuda" and torch.cuda.is_available():
        dt = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        return torch.amp.autocast(device_type="cuda", dtype=dt)
    return nullcontext()
