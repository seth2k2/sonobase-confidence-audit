"""Automated unit & integration tests for the SonoBase uncertainty & clinical biometry toolkit."""

from __future__ import annotations

from tools import paths  # noqa: E402  (data locations; see tools/paths.py)
import math
import pathlib
import py_compile
import shutil
import sys
import tempfile
import unittest

_PROJECT_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import cv2
import numpy as np
import pandas as pd

from tools.analyze_scores import analyze_csv
from tools.patch_export_iou import apply_patch
from tools.uncertainty_signals import (
    biplane_ase_volume_ml,
    biplane_ef_pct,
    compute_camus_biometry_signals,
    compute_dice,
    compute_hc18_biometry_signals,
    compute_iou,
    compute_single_pass_signals,
    generate_structured_box_grid,
    generate_structured_point_grid,
    hc_to_ga_days,
    head_circumference_mm,
    lv_simpsons_from_mask,
    noisy_human_correction_point,
)
from tools.validate_saus_dataset import audit_split_overlap, extract_patient_id, load_patient_map


class TestUncertaintySignals(unittest.TestCase):
    def test_iou_and_dice_edge_cases(self):
        empty = np.zeros((32, 32), dtype=bool)
        full = np.ones((32, 32), dtype=bool)
        self.assertEqual(compute_iou(empty, empty), 1.0)
        self.assertEqual(compute_dice(empty, empty), 1.0)
        self.assertEqual(compute_iou(empty, full), 0.0)
        self.assertEqual(compute_dice(empty, full), 0.0)
        self.assertEqual(compute_iou(full, full), 1.0)

    def test_ellipse_hc_and_hadlock_ga(self):
        mask = np.zeros((400, 400), dtype=np.uint8)
        # Draw exact ellipse with semi-axes (80, 60) => full axes (160, 120) px
        cv2.ellipse(mask, (200, 200), (80, 60), 0, 0, 360, 1, -1)
        px_mm = 0.25  # full axes = 40 mm, 30 mm
        hc = head_circumference_mm(mask, px_mm)
        expected = math.pi * math.sqrt((40.0 ** 2 + 30.0 ** 2) / 2.0)
        self.assertIsNotNone(hc)
        self.assertAlmostEqual(hc, expected, delta=0.8)

        # Hadlock 1984 exact formula check at HC = 200 mm (20 cm)
        ga_days = hc_to_ga_days(200.0)
        expected_days = (8.96 + 0.540 * 20.0 + 0.0003 * (20.0 ** 3)) * 7.0
        self.assertAlmostEqual(ga_days, expected_days, places=6)

        # Degenerate tiny/empty masks return None gracefully
        self.assertIsNone(head_circumference_mm(np.zeros((32, 32), dtype=np.uint8), 0.25))
        tiny = np.zeros((32, 32), dtype=np.uint8)
        tiny[5, 5] = 1
        self.assertIsNone(head_circumference_mm(tiny, 0.25))

    def test_single_pass_signals_sharp_vs_uncertain(self):
        # Sharp confident logits vs blurry ambiguous logits
        yy, xx = np.ogrid[:256, :256]
        dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
        sharp = (50.0 - dist) * 0.5  # high magnitude logits
        blurry = (50.0 - dist) * 0.03  # near-zero logits

        m_sharp = np.stack([(sharp > 0)] * 3)
        lr_sharp = np.stack([sharp, sharp, sharp])
        s_sharp = compute_single_pass_signals(m_sharp, np.array([0.95, 0.70, 0.50]), lr_sharp)

        m_blur = np.stack([(blurry > 0)] * 3)
        lr_blur = np.stack([blurry, blurry - 2.0, blurry + 2.0])
        s_blur = compute_single_pass_signals(m_blur, np.array([0.55, 0.54, 0.52]), lr_blur)

        self.assertGreater(s_sharp["logit_stability_d1"], s_blur["logit_stability_d1"])
        self.assertLess(s_sharp["pred_entropy_fg_band"], s_blur["pred_entropy_fg_band"])
        self.assertGreater(s_sharp["multimask_margin"], s_blur["multimask_margin"])
        self.assertAlmostEqual(s_sharp["multimask_consensus_iou"], 1.0, places=5)

    def test_structured_grids_deterministic_and_in_bounds(self):
        hw = (100, 120)
        g1 = generate_structured_point_grid(np.array([0.0, 0.0]), radius=15.0, image_hw=hw, k=8)
        g2 = generate_structured_point_grid(np.array([0.0, 0.0]), radius=15.0, image_hw=hw, k=8)
        self.assertEqual(len(g1), 8)
        for p1, p2 in zip(g1, g2):
            np.testing.assert_allclose(p1, p2)
            self.assertGreaterEqual(p1[0], 0.0)
            self.assertLessEqual(p1[0], 119.0)
            self.assertGreaterEqual(p1[1], 0.0)
            self.assertLessEqual(p1[1], 99.0)

        boxes = generate_structured_box_grid(np.array([1.0, 1.0, 2.0, 2.0]), image_hw=hw)
        self.assertEqual(len(boxes), 8)
        for bx in boxes:
            self.assertGreaterEqual(bx[2] - bx[0], 1.0)
            self.assertGreaterEqual(bx[3] - bx[1], 1.0)

    def test_hc18_biometry_signals(self):
        h, w = 256, 256
        yy, xx = np.ogrid[:h, :w]
        dist = np.sqrt((xx - 128) ** 2 + (yy - 128) ** 2)
        lr = (50.0 - dist) * 0.2
        m0 = (dist <= 50)
        m1 = (dist <= 45)
        m2 = (dist <= 55)
        res = compute_hc18_biometry_signals(
            orig_hw=(h, w),
            pixel_spacing_mm=0.2,
            multimask_native=np.stack([m0, m1, m2]),
            multimask_scores=np.array([0.9, 0.7, 0.6]),
            sel_low_res_logits=lr,
            ppu_struct_native_masks=[m0, m1, m2, m0],
        )
        self.assertTrue(np.isfinite(res["pred_hc_mm"]))
        self.assertGreater(res["mm_hc_std"], 0.0)
        self.assertGreater(res["logit_hc_span"], 0.0)
        self.assertGreater(res["ppu_struct_hc_std"], 0.0)


class TestStatsAndTools(unittest.TestCase):


    def test_patient_id_extraction(self):
        self.assertEqual(extract_patient_id("HC18", "103_HC"), "HC18_pt_103")
        self.assertEqual(extract_patient_id("HC18", "103_2HC"), "HC18_pt_103")
        self.assertEqual(extract_patient_id("BUS-BRA", "bus_0001-l"), "bus_0001")
        self.assertEqual(extract_patient_id("BUS-BRA", "bus_0001-r"), "bus_0001")
        self.assertEqual(extract_patient_id("CAMUS", "patient0004_2CH_ED"), "patient0004")
        self.assertEqual(extract_patient_id("FUGC", "test_0012"), "FUGC_test_0012")

    def test_analyze_scores_cli_function(self):
        rng = np.random.default_rng(42)
        n = 80
        scores = rng.uniform(0.4, 0.98, size=n)
        ious = np.clip(scores + rng.normal(0, 0.08, size=n), 0.0, 1.0)
        df = pd.DataFrame(
            {
                "dataset": ["HC18"] * n,
                "sample_id": [f"{i}_HC" for i in range(n)],
                "patient_id": [f"HC18_pt_{i // 2}" for i in range(n)],
                "iou": ious,
                "model_predicted_iou": scores,
            }
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            csv_p = td_p / "metrics.csv"
            df.to_csv(csv_p, index=False)
            summary = analyze_csv(csv_p, td_p / "out", failure_iou=0.70)
            self.assertGreater(summary["spearman_rho"], 0.6)
            self.assertTrue((td_p / "out" / "summary.csv").is_file())
            self.assertTrue((td_p / "out" / "HC18_reliability_bins.csv").is_file())
            self.assertTrue((td_p / "out" / "HC18_risk_coverage.csv").is_file())

    def test_patcher_on_temp_repo_copy(self):
        upstream = paths.BASE / "sonobase"
        if not upstream.is_dir():
            self.skipTest("Upstream repo not present")
        with tempfile.TemporaryDirectory() as td:
            tmp_repo = pathlib.Path(td) / "repo"
            for rel in (
                pathlib.Path("src/nemo_cv/components/analysis/prediction_io.py"),
                pathlib.Path("src/nemo_cv/recipes/analysis/save_predictions.py"),
            ):
                dst = tmp_repo / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(upstream / rel, dst)

            apply_patch(tmp_repo, dry_run=False)
            # Verify syntax compiles cleanly
            for rel in (
                pathlib.Path("src/nemo_cv/components/analysis/prediction_io.py"),
                pathlib.Path("src/nemo_cv/recipes/analysis/save_predictions.py"),
            ):
                py_compile.compile(str(tmp_repo / rel), doraise=True)
                self.assertTrue((tmp_repo / rel).with_name(rel.name + ".before_iou_export.bak").is_file())

            # Refuses double-patch
            with self.assertRaises(RuntimeError):
                apply_patch(tmp_repo, dry_run=False)

    def test_patcher_preserves_crlf_without_double_cr(self):
        upstream = paths.BASE / "sonobase"
        if not upstream.is_dir():
            self.skipTest("Upstream repo not present")
        with tempfile.TemporaryDirectory() as td:
            tmp_repo = pathlib.Path(td) / "repo"
            for rel in (
                pathlib.Path("src/nemo_cv/components/analysis/prediction_io.py"),
                pathlib.Path("src/nemo_cv/recipes/analysis/save_predictions.py"),
            ):
                dst = tmp_repo / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                raw = (upstream / rel).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
                dst.write_bytes(raw)
            apply_patch(tmp_repo, dry_run=False)
            for rel in (
                pathlib.Path("src/nemo_cv/components/analysis/prediction_io.py"),
                pathlib.Path("src/nemo_cv/recipes/analysis/save_predictions.py"),
            ):
                out_bytes = (tmp_repo / rel).read_bytes()
                self.assertNotIn(b"\r\r\n", out_bytes)
                self.assertIn(b"\r\n", out_bytes)


    def test_analyze_scores_strict_overlap_and_group_map_and_protocol_guard(self):
        rng = np.random.default_rng(7)
        cal_df = pd.DataFrame(
            {
                "dataset": ["BUS-BRA"] * 20,
                "prompt_protocol": ["point_uniform"] * 20,
                "sample_id": [f"tr_{i}" for i in range(20)],
                "patient_id": [f"pt_{i}" for i in range(20)],
                "iou": rng.uniform(0.6, 0.95, size=20),
                "model_predicted_iou": rng.uniform(0.6, 0.95, size=20),
            }
        )
        # 5 overlapping patients + 25 disjoint patients
        eval_df = pd.DataFrame(
            {
                "dataset": ["BUS-BRA"] * 30,
                "prompt_protocol": ["point_uniform"] * 30,
                "sample_id": [f"te_{i}" for i in range(30)],
                "patient_id": [f"pt_{i}" if i < 5 else f"pt_new_{i}" for i in range(30)],
                "iou": rng.uniform(0.6, 0.95, size=30),
                "model_predicted_iou": rng.uniform(0.6, 0.95, size=30),
            }
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            cal_p, eval_p = td_p / "cal.csv", td_p / "eval.csv"
            cal_df.to_csv(cal_p, index=False)
            eval_df.to_csv(eval_p, index=False)

            summary = analyze_csv(eval_p, td_p / "out", calibration_csv=cal_p)
            self.assertEqual(summary["n_overlapping_groups_detected"], 5)
            self.assertEqual(summary["n_eval_rows_excluded_for_overlap"], 5)
            self.assertEqual(summary["n_eval"], 25)
            self.assertEqual(summary["mode"], "disjoint_calibration")

            # Missing group-map ID raises ValueError
            gm_p = td_p / "gm.csv"
            pd.DataFrame({"sample_id": ["te_0"], "group_id": ["g0"]}).to_csv(gm_p, index=False)
            with self.assertRaises(ValueError):
                analyze_csv(eval_p, td_p / "out2", group_map=gm_p)

            # Mixed prompt protocols without --protocol raises ValueError
            mixed = eval_df.copy()
            mixed.loc[0, "prompt_protocol"] = "box_exact"
            mixed_p = td_p / "mixed.csv"
            mixed.to_csv(mixed_p, index=False)
            with self.assertRaises(ValueError):
                analyze_csv(mixed_p, td_p / "out3")

    def test_validate_metadata_backed_overlap_audit(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = pathlib.Path(td)
            (td_p / "train_list.txt").write_text("1_HC\n2_HC\n", encoding="utf-8")
            (td_p / "val_list.txt").write_text("3_HC\n", encoding="utf-8")
            (td_p / "test_list.txt").write_text("4_HC\n5_HC\n", encoding="utf-8")
            meta_p = td_p / "hc18_meta.csv"
            pd.DataFrame(
                {
                    "sample_id": ["1_HC", "2_HC", "3_HC", "4_HC", "5_HC"],
                    "patient_id": ["pt_A", "pt_B", "pt_C", "pt_A", "pt_D"],
                }
            ).to_csv(meta_p, index=False)
            pmap = load_patient_map(meta_p)
            audit = audit_split_overlap(td_p, "HC18", patient_map=pmap)
            self.assertEqual(audit["total_unique_patients_all_splits"], 4)
            self.assertEqual(audit["pairwise_overlap"]["train_vs_test"]["patient_group_overlap"], 1)
            self.assertEqual(audit["pairwise_overlap"]["train_vs_test"]["images_in_test_with_overlapping_patient"], 1)
            self.assertEqual(audit["pairwise_overlap"]["train_union_val_vs_test"]["patient_group_overlap"], 1)


    def test_camus_simpsons_biometry_and_noisy_click(self):
        # Synthetic apical LV cavity ellipse (vertical major axis 140 px, minor axis 70 px)
        h, w = 300, 300
        ed_mask = np.zeros((h, w), dtype=np.uint8)
        es_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(ed_mask, (150, 150), (35, 70), 0, 0, 360, 1, -1)
        cv2.ellipse(es_mask, (150, 150), (24, 55), 0, 0, 360, 1, -1)

        res_ed = lv_simpsons_from_mask(ed_mask, pixel_spacing_mm=0.308)
        res_es = lv_simpsons_from_mask(es_mask, pixel_spacing_mm=0.308)
        self.assertIsNotNone(res_ed)
        self.assertIsNotNone(res_es)
        self.assertGreater(res_ed["volume_ml"], res_es["volume_ml"])

        # Exact ellipsoid volume check: V = (4/3)*pi*a*b^2 * s^3 / 1000
        # For a=70, b=35, s=0.308 -> ~10.48 mL (within ~10% due to bottom-10% base midpoint)
        edv_ase = biplane_ase_volume_ml(
            res_ed["length_px"], res_ed["diameters_px"],
            res_ed["length_px"], res_ed["diameters_px"],
            pixel_spacing_mm=0.308,
        )
        esv_ase = biplane_ase_volume_ml(
            res_es["length_px"], res_es["diameters_px"],
            res_es["length_px"], res_es["diameters_px"],
            pixel_spacing_mm=0.308,
        )
        self.assertIsNotNone(edv_ase)
        self.assertAlmostEqual(edv_ase, res_ed["volume_ml"], delta=0.05)
        ef = biplane_ef_pct(edv_ase, esv_ase)
        self.assertGreater(ef, 40.0)
        self.assertLess(ef, 80.0)

        # Degenerate empty mask returns None
        self.assertIsNone(lv_simpsons_from_mask(np.zeros((32, 32), dtype=np.uint8), 0.308))
        self.assertTrue(math.isnan(biplane_ef_pct(0.0, 10.0)))

        # CAMUS biometry signal propagation
        yy, xx = np.ogrid[:256, :256]
        dist = np.sqrt(((xx - 128) / 30.0) ** 2 + ((yy - 128) / 60.0) ** 2)
        lr = (1.0 - dist) * 4.0
        sig = compute_camus_biometry_signals(
            orig_hw=(h, w),
            pixel_spacing_mm=0.308,
            multimask_native=np.stack([ed_mask > 0, es_mask > 0, ed_mask > 0]),
            multimask_scores=np.array([0.92, 0.70, 0.65]),
            sel_low_res_logits=lr,
            ppu_struct_native_masks=[ed_mask > 0, es_mask > 0, ed_mask > 0, es_mask > 0],
        )
        self.assertTrue(np.isfinite(sig["pred_lv_vol_ml"]))
        self.assertGreater(sig["logit_vol_span"], 0.0)
        self.assertGreater(sig["mm_vol_std"], 0.0)
        self.assertGreater(sig["ppu_struct_vol_std"], 0.0)

        # Noisy human correction click stays in bounds and preserves intended label
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        base_fn = lambda gt, pr: (np.array([2.0, 2.0], dtype=np.float32), 1)
        p1, l1 = noisy_human_correction_point(ed_mask > 0, es_mask > 0, rng1, base_fn)
        p2, l2 = noisy_human_correction_point(ed_mask > 0, es_mask > 0, rng2, base_fn)
        np.testing.assert_allclose(p1, p2)
        self.assertEqual(l1, 1)
        self.assertEqual(l2, 1)
        self.assertGreaterEqual(p1[0], 0.0)
        self.assertLessEqual(p1[0], w - 1.0)
        self.assertGreaterEqual(p1[1], 0.0)
        self.assertLessEqual(p1[1], h - 1.0)




if __name__ == "__main__":
    unittest.main()
