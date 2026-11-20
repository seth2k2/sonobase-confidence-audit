import math
import unittest

import numpy as np

from tools.analyze_echonet_external import aurc, ef
from tools.run_echonet_external import mask_qc, trace_mask, trace_volume
from tools.run_hc18_ramanujan import head_circumference_ramanujan_mm


def straight_tracing(length=40.0, width=10.0, top=20.0, centre=50.0):
    """Long axis from (centre, top) to (centre, top + length); 20 equal horizontal chords of given width."""
    lines = [[centre, top, centre, top + length]]
    for i in range(20):
        y = top + (i + 0.5) * length / 20
        lines.append([centre - width / 2, y, centre + width / 2, y])
    return np.asarray(lines, float)


class EchoNetTests(unittest.TestCase):
    def test_trace_volume_is_cylinder_for_equal_chords(self):
        t = straight_tracing(length=40.0, width=10.0)
        self.assertAlmostEqual(trace_volume(t), math.pi / 4 * 10.0 ** 2 * 40.0, places=6)

    def test_duplicated_tracing_uses_first_block(self):
        t = straight_tracing(width=10.0)
        doubled = np.vstack([t, straight_tracing(width=20.0)])
        self.assertAlmostEqual(trace_volume(doubled), trace_volume(t), places=9)

    def test_trace_mask_is_one_solid_region(self):
        t = straight_tracing(length=40.0, width=10.0)
        m = trace_mask(t, (112, 112))
        q = mask_qc(t, m)
        self.assertEqual(q["components"], 1)
        self.assertEqual(q["holes"], 0)
        self.assertGreater(q["fill_ratio"], 0.8)

    def test_ef_is_scale_free(self):
        self.assertAlmostEqual(float(ef(np.array([100.0]), np.array([40.0]))[0]), 60.0)
        self.assertAlmostEqual(float(ef(np.array([100.0 * 8]), np.array([40.0 * 8]))[0]), 60.0)

    def test_aurc_perfect_and_reversed_order(self):
        err = np.array([1.0, 2.0, 3.0, 4.0])
        self.assertLess(aurc(err, err), err.mean())
        self.assertGreater(aurc(-err, err), err.mean())


class TieHandlingTests(unittest.TestCase):
    def test_tied_scans_are_averaged_over_orderings(self):
        from tools.make_paper_results import aurc, expected_cumsum, review_error
        risk = np.array([0.0, 1.0, 1.0, 2.0])
        err = np.array([1.0, 2.0, 4.0, 8.0])
        np.testing.assert_allclose(expected_cumsum(risk, err), [1.0, 4.0, 7.0, 15.0])
        swapped = np.array([1.0, 4.0, 2.0, 8.0])
        self.assertAlmostEqual(aurc(risk, err), aurc(risk, swapped))
        # Budget of 1 out of 4 picks the single highest-risk scan; gain there is 8 - 0.
        self.assertAlmostEqual(review_error(risk, err, np.array([1.0, 2.0, 4.0, 0.0]), budget=0.25), (15.0 - 8.0) / 4)


class EfClippingTests(unittest.TestCase):
    def test_ef_limited_to_physical_range(self):
        from tools.make_paper_results import ef
        np.testing.assert_allclose(ef(np.array([100.0]), np.array([40.0])), [60.0])
        np.testing.assert_allclose(ef(np.array([40.0]), np.array([100.0])), [0.0])      # swapped phases
        np.testing.assert_allclose(ef(np.array([1e-6]), np.array([-5.0])), [100.0])    # collapsed outline


class RamanujanTests(unittest.TestCase):
    def test_circle_perimeter(self):
        yy, xx = np.mgrid[:401, :401]
        circle = (xx - 200) ** 2 + (yy - 200) ** 2 <= 150 ** 2
        hc = head_circumference_ramanujan_mm(circle, 0.1)
        # Fitting an ellipse to pixel-centre contours shortens the diameter by about one pixel per side.
        self.assertAlmostEqual(hc, 2 * math.pi * 15.0, delta=0.005 * 2 * math.pi * 15.0)
        # For a circle, Ramanujan and the root-mean-square perimeter are identical.
        from tools.uncertainty_signals import head_circumference_mm
        self.assertAlmostEqual(hc, head_circumference_mm(circle, 0.1), places=9)

    def test_ramanujan_below_rms_for_ellipse(self):
        yy, xx = np.mgrid[:401, :401]
        ellipse = ((xx - 200) / 160.0) ** 2 + ((yy - 200) / 120.0) ** 2 <= 1
        from tools.uncertainty_signals import head_circumference_mm
        self.assertLess(head_circumference_ramanujan_mm(ellipse, 0.1), head_circumference_mm(ellipse, 0.1))

    def test_empty_mask(self):
        self.assertIsNone(head_circumference_ramanujan_mm(np.zeros((20, 20), bool), 0.1))


if __name__ == "__main__":
    unittest.main()
